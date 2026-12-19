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
           "available_planners", "planner_info"]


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
        _REGISTRY[name] = (factory, desc)
        return obj
    return deco


def _first_line(doc: str | None) -> str:
    return ((doc or "").strip().splitlines() or [""])[0]


def get_planner(name: str, **params) -> Planner:
    """Build a registered planner. Keyword arguments are passed to it."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown planner {name!r}; available: {', '.join(available_planners())}")
    factory, _ = _REGISTRY[name]
    return factory(**params)


def available_planners() -> list[str]:
    """Names of all registered planners."""
    return list(_REGISTRY)


def planner_info() -> dict[str, str]:
    """``{name: one-line description}`` for every registered planner."""
    return {k: v[1] for k, v in _REGISTRY.items()}
