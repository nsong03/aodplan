"""Pictures of arrays, moves and plans (needs matplotlib).

* :func:`draw_grid`: atoms as dots, target sites shaded.
* :func:`draw_move`: one move: the aperture, where it lands, the L-path, and any
  atoms it would lose.
* :func:`plot_progress`: target sites filled as a plan runs.
* :func:`animate_plan`: a plan as an animation (use ``anim.to_jshtml()`` in Jupyter).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .core.grid import Grid
from .core.moves import RectMove
from .core.physics import _masks, apply_move, move_outcome
from .core.target import Target

__all__ = ["draw_grid", "draw_move", "plot_progress", "animate_plan", "COLORS"]

#: Colours used throughout.
COLORS = {
    "atom": "#1f3b73",
    "target": "#d6e6f5",
    "aperture": "#e07b00",
    "collision": "#c0392b",
    "eviction": "#7b3294",
    "offgrid": "#7f7f7f",
}


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _new_ax(shape, ax, width=None):
    plt = _plt()
    if ax is not None:
        return ax
    n_rows, n_cols = shape
    width = width or min(10.0, max(3.0, 0.35 * n_cols))
    height = max(1.5, width * n_rows / n_cols)
    _, ax = plt.subplots(figsize=(width, height))
    return ax


def _marker_size(ax, shape) -> float:
    """Dot area (points^2) that fills about 60% of a site at the current figure size."""
    fig = ax.figure
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    site_pts = 72 * min(bbox.width / shape[1], bbox.height / shape[0])
    return max(1.0, (0.62 * site_pts) ** 2)


def _frame(ax, shape, title=None):
    n_rows, n_cols = shape
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)          # row 0 at the top, like an image
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#999999")
        sp.set_linewidth(0.6)
    if title:
        ax.set_title(title, loc="left", fontsize=10)


def draw_grid(grid: Grid, target: Target | None = None, ax=None, title: str | None = None,
              s: float | None = None):
    """Draw atoms as dots and target sites as shaded squares. Returns the axes."""
    ax = _new_ax(grid.shape, ax)
    if target is not None:
        ax.imshow(np.where(target.mask, 1.0, np.nan), cmap=_cmap(COLORS["target"]),
                  vmin=0, vmax=1, interpolation="nearest", zorder=0)
    _frame(ax, grid.shape, title)
    rr, cc = np.nonzero(grid.occ)
    ax.scatter(cc, rr, s=s or _marker_size(ax, grid.shape), color=COLORS["atom"],
               linewidths=0, zorder=2)
    return ax


def _cmap(color):
    from matplotlib.colors import ListedColormap
    return ListedColormap([color])


def _rect(ax, r0, c0, M, N, **kw):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), N, M, fill=False, **kw))


def draw_move(grid: Grid, move: RectMove, target: Target | None = None, ax=None,
              title: str | None = None):
    """Draw ``grid`` before ``move``, with the move's aperture, landing window and path.

    Solid outline: the aperture (every site gets a tweezer). Dashed outline: where
    the tweezers land. Arrows: the L-path. Red crosses: collisions (2 atoms lost
    each). Purple crosses: evictions. Grey crosses: atoms carried off the array.
    """
    ax = draw_grid(grid, target, ax=ax)
    r0, c0, M, N, dr, dc = move.r0, move.c0, move.M, move.N, move.dr, move.dc
    col = COLORS["aperture"]
    _rect(ax, r0, c0, M, N, edgecolor=col, linewidth=2.0, zorder=3)
    _rect(ax, r0 + dr, c0 + dc, M, N, edgecolor=col, linewidth=1.6, linestyle="--", zorder=3)
    # L-path of the aperture's centre: column leg first, then row leg
    yc, xc = r0 + (M - 1) / 2, c0 + (N - 1) / 2
    pts = [(xc, yc), (xc + dc, yc), (xc + dc, yc + dr)]
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:], strict=True):
        if (x0, y0) != (x1, y1):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=4,
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=1.5))
    carried, _, resident, on_grid = _masks(grid, move)
    s = _marker_size(ax, grid.shape) * 1.4
    for mask, key in ((carried & resident, "collision"), (resident & ~carried, "eviction")):
        ii, jj = np.nonzero(mask)
        ax.scatter(c0 + jj + dc, r0 + ii + dr, marker="x", s=s, color=COLORS[key],
                   linewidths=2, zorder=5)
    ii, jj = np.nonzero(carried & ~on_grid)
    ax.scatter(c0 + jj, r0 + ii, marker="x", s=s, color=COLORS["offgrid"], linewidths=2,
               zorder=5)
    if title is None:
        out = move_outcome(grid, move)
        title = (f"{M}x{N} aperture, shift ({dr:+d}, {dc:+d}): {out.placed} placed, "
                 f"{out.lost} lost")
    ax.set_title(title, loc="left", fontsize=10)
    return ax


def plot_progress(result, ax=None, x: str = "time", label: str | None = None, **kw):
    """Fraction of target sites filled after each move, against time or move number.

    Parameters
    ----------
    result : Result
    x : {"time", "moves"}
    """
    plt = _plt()
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3))
    n_req = result.target.n_required
    fill = [result.target.n_filled(result.initial) / n_req]
    fill += [r.n_filled_after / n_req for r in result.records]
    if x == "time":
        xs = np.concatenate([[0.0], np.cumsum([r.time_s for r in result.records])]) * 1e3
        ax.set_xlabel("Time (ms)")
    else:
        xs = np.arange(len(fill))
        ax.set_xlabel("Moves")
    ax.plot(xs, fill, label=label, **kw)
    ax.set_ylabel("Target filled")
    ax.set_ylim(min(fill) - 0.02, 1.01)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ax


def animate_plan(grid: Grid, target: Target | None, moves: Sequence[RectMove],
                 every: int | None = None, max_frames: int = 120, interval: int = 120,
                 width: float | None = None):
    """Animate a plan. Each frame shows the array and the next move's aperture.

    For long plans only every ``every``-th move is drawn (chosen so that there are
    at most ``max_frames`` frames). In Jupyter, show it with
    ``IPython.display.HTML(anim.to_jshtml())``.
    """
    plt = _plt()
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Rectangle

    moves = list(moves)
    every = every or max(1, int(np.ceil(len(moves) / max_frames)))
    # a snapshot of the array before every shown move, then the final state
    shown, snaps, work = [], [], grid.copy()
    for k, mv in enumerate(moves):
        if k % every == 0:
            shown.append((k, mv))
            snaps.append(work.occ.copy())
        apply_move(work, mv)
    shown.append((len(moves), None))
    snaps.append(work.occ.copy())

    ax = _new_ax(grid.shape, None, width)
    fig = ax.figure
    if target is not None:
        ax.imshow(np.where(target.mask, 1.0, np.nan), cmap=_cmap(COLORS["target"]),
                  vmin=0, vmax=1, interpolation="nearest", zorder=0)
    _frame(ax, grid.shape)
    dots = ax.scatter([], [], s=_marker_size(ax, grid.shape), color=COLORS["atom"],
                      linewidths=0, zorder=2)
    src = Rectangle((0, 0), 0, 0, fill=False, edgecolor=COLORS["aperture"], lw=2, zorder=3)
    dst = Rectangle((0, 0), 0, 0, fill=False, edgecolor=COLORS["aperture"], lw=1.6,
                    ls="--", zorder=3)
    ax.add_patch(src)
    ax.add_patch(dst)
    title = ax.set_title("", loc="left", fontsize=10)
    n_req = target.n_required if target is not None else None

    def update(i):
        occ = snaps[i]
        rr, cc = np.nonzero(occ)
        dots.set_offsets(np.column_stack([cc, rr]))
        k, mv = shown[i]
        if mv is None:
            src.set_visible(False)
            dst.set_visible(False)
        else:
            src.set_visible(True)
            dst.set_visible(True)
            src.set_bounds(mv.c0 - 0.5, mv.r0 - 0.5, mv.N, mv.M)
            dst.set_bounds(mv.c0 + mv.dc - 0.5, mv.r0 + mv.dr - 0.5, mv.N, mv.M)
        fill = f", target {int((occ & target.mask).sum()) / n_req:.0%} filled" if n_req else ""
        title.set_text(f"move {k} of {len(moves)}{fill}")
        return dots, src, dst, title

    anim = FuncAnimation(fig, update, frames=len(snaps), interval=interval, blit=False)
    plt.close(fig)
    return anim
