"""Finding rectangles in boolean masks."""

from __future__ import annotations

import numpy as np

__all__ = ["largest_true_rectangle", "solid_source_of_shape"]


def largest_true_rectangle(mask: np.ndarray) -> tuple[int, int, int, int, int]:
    """Largest all-True axis-aligned rectangle in ``mask``.

    Uses the row-by-row histogram method. Returns ``(area, r0, c0, M, N)``, all
    zero when the mask is empty.
    """
    H, W = mask.shape
    heights = np.zeros(W, dtype=int)
    best = (0, 0, 0, 0, 0)
    for r in range(H):
        heights = np.where(mask[r], heights + 1, 0)
        stack: list[tuple[int, int]] = []
        for c in range(W + 1):
            h = heights[c] if c < W else 0
            start = c
            while stack and stack[-1][1] > h:
                s, sh = stack.pop()
                area = sh * (c - s)
                if area > best[0]:
                    best = (area, r - sh + 1, s, sh, c - s)
                start = s
            stack.append((start, h))
    return best


def solid_source_of_shape(occ: np.ndarray, M: int, N: int,
                          forbidden: np.ndarray) -> tuple[int, int] | None:
    """Top-left corner of a fully occupied ``M x N`` rectangle avoiding ``forbidden``.

    Scans row by row from the top-left; returns ``None`` if there is none.
    """
    H, W = occ.shape
    valid = occ & ~forbidden
    for r0 in range(H - M + 1):
        for c0 in range(W - N + 1):
            if valid[r0:r0 + M, c0:c0 + N].all():
                return (r0, c0)
    return None
