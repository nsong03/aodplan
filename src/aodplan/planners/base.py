"""The planner interface and the registry of built-in planners.

A planner looks at a :class:`~aodplan.core.grid.Grid` and a
:class:`~aodplan.core.target.Target` and returns a list of moves. There are two
ways to write one.

Subclass :class:`Planner`:

>>> from aodplan import Planner, RectMove
>>> class DoNothing(Planner):
...     name = "do_nothing"
...     def plan(self, grid, target):
...         return []

Or decorate a function, which also registers it by name:

>>> from aodplan import register_planner
>>> @register_planner("also_nothing")
... def also_nothing(grid, target):
...     return []

A planner may return :class:`~aodplan.core.moves.RectMove` objects (hardware
moves) or :class:`~aodplan.core.moves.LineMove` objects (idealized moves, set
``kind = "line"``). :meth:`Planner.solve` always returns hardware moves.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from ..core.grid import Grid
from ..core.moves import AnyMove, RectMove, legalize
from ..core.target import Target

__all__ = ["Planner", "FunctionPlanner", "register_planner", "get_planner",
           "available_planners", "planner_info", "parse_spec"]


class Planner(ABC):
    """Base class for all planners.

    Attributes
    ----------
    name : str
        Short identifier (used in benchmark tables).
    kind : {"rect", "line"}
        ``"rect"`` if :meth:`plan` returns hardware moves, ``"line"`` if it returns
        idealized line moves that :meth:`solve` must legalize.
    """

    name: str = "planner"
    kind: str = "rect"

    @abstractmethod
    def plan(self, grid: Grid, target: Target) -> list[AnyMove]:
        """Return the planner's moves, in the form the planner thinks in."""

    def solve(self, grid: Grid, target: Target, legalize_mode: str = "split") -> list[RectMove]:
        """Return hardware moves: :meth:`plan`, with line moves legalized."""
        moves = self.plan(grid, target)
        if self.kind == "line":
            return legalize(moves, mode=legalize_mode)
        return list(moves)

    def __call__(self, grid: Grid, target: Target) -> list[RectMove]:
        return self.solve(grid, target)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name!r} ({self.kind})>"


class FunctionPlanner(Planner):
    """A planner built from a function ``fn(grid, target, **params) -> moves``."""

    def __init__(self, name: str, fn: Callable, kind: str = "rect",
                 description: str = "", **params):
        if kind not in ("rect", "line"):
            raise ValueError(f"kind must be 'rect' or 'line', got {kind!r}")
        self.name = name
        self.fn = fn
        self.kind = kind
        self.description = description
        self.params = params

    def plan(self, grid: Grid, target: Target) -> list[AnyMove]:
        return list(self.fn(grid, target, **self.params))


# -- registry -------------------------------------------------------------------

_REGISTRY: dict[str, tuple[Callable[..., Planner], str]] = {}


def register_planner(name: str, kind: str = "rect", description: str = ""):
    """Decorator that registers a planner function or :class:`Planner` subclass.

    After registration, ``get_planner(name)`` builds it.
    """
    def deco(obj):
        desc = description or _first_line(obj.__doc__)
        if isinstance(obj, type) and issubclass(obj, Planner):
            factory = obj
        else:
            def factory(**params):
                return FunctionPlanner(name, obj, kind, desc, **params)
            try:
                obj.planner_kind = kind
            except AttributeError:
                pass
        _REGISTRY[name] = (factory, desc)
        return obj
    return deco


def _first_line(doc: str | None) -> str:
    return ((doc or "").strip().splitlines() or [""])[0]


def get_planner(name: str, **params) -> Planner:
    """Build a planner from a name or a spec string. Keyword arguments are passed to it.

    Specs, all usable wherever a planner name is (benchmarks, worker processes,
    command-line scripts):

    * ``"net_fly"``: a registered planner;
    * ``"net_fly(c_kill=10, top_k=8)"``: with parameters (Python literals);
    * ``"my_planners.py:my_planner"`` or ``"my_pkg.module:my_planner"``: a function,
      `Planner` subclass or `Planner` instance in a file or module, imported on
      demand, so it also works in worker processes. Parameters may follow, as above.

    A planner built from a spec with parameters or a module is named by the spec,
    so benchmark tables tell the variants apart.
    """
    head, spec_params = parse_spec(name)
    params = {**spec_params, **params}
    if ":" in head:
        planner = _from_module(head, params)
    else:
        if head not in _REGISTRY:
            raise KeyError(f"unknown planner {head!r}; available: "
                           f"{', '.join(available_planners())}")
        factory, _ = _REGISTRY[head]
        planner = factory(**params)
    if head != name or ":" in head:
        try:
            planner.name = name
        except AttributeError:
            pass
    return planner


def parse_spec(spec: str) -> tuple[str, dict]:
    """Split ``"name(k=v, ...)"`` into ``("name", {k: v, ...})``."""
    import ast

    spec = spec.strip()
    if not spec.endswith(")") or "(" not in spec:
        return spec, {}
    i = spec.index("(")
    head = spec[:i].strip()
    try:
        call = ast.parse("f" + spec[i:], mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"cannot parse planner spec {spec!r}") from exc
    if not isinstance(call, ast.Call) or call.args:
        raise ValueError(f"planner spec {spec!r}: use keyword arguments, name(k=v, ...)")
    try:
        return head, {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
    except ValueError as exc:
        raise ValueError(f"planner spec {spec!r}: values must be Python literals") from exc


def load_object(head: str):
    """The object `attr` of ``"module:attr"`` or ``"path/file.py:attr"``, imported
    on demand (a file is imported once per process)."""
    import hashlib
    import importlib
    import importlib.util
    import os
    import sys

    where, attr = head.rsplit(":", 1)
    if where.endswith(".py") or os.sep in where or "/" in where:
        path = os.path.abspath(where)
        mod_name = "aodplan_user_" + hashlib.sha1(path.encode()).hexdigest()[:12]
        module = sys.modules.get(mod_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(mod_name, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"cannot import planner file {path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
    else:
        module = importlib.import_module(where)
    return getattr(module, attr)


def _from_module(head: str, params: dict) -> Planner:
    """The planner `attr` of ``"module:attr"`` or ``"path/file.py:attr"``."""
    attr = head.rsplit(":", 1)[1]
    obj = load_object(head)
    if isinstance(obj, Planner):
        if params:
            raise TypeError(f"{head} is a planner instance; it takes no parameters")
        return obj
    if isinstance(obj, type) and issubclass(obj, Planner):
        return obj(**params)
    if callable(obj):
        kind = getattr(obj, "planner_kind", "rect")
        return FunctionPlanner(attr, obj, kind, _first_line(obj.__doc__), **params)
    raise TypeError(f"{head} is not a planner, a Planner subclass or a function")


def available_planners() -> list[str]:
    """Names of all registered planners."""
    return list(_REGISTRY)


def planner_info() -> dict[str, str]:
    """``{name: one-line description}`` for every registered planner."""
    return {k: v[1] for k, v in _REGISTRY.items()}
