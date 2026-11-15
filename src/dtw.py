"""Dynamic Time Warping (PROTOCOL.md §5, method B1).

Symmetric step weights: a diagonal step costs 2 x frame cost, a horizontal or vertical
step 1 x frame cost, and the first cell counts as diagonal. Every warping path then has
total weight n + m, so  distance = minimum total weighted cost / (n + m).
Frame cost = Euclidean distance between two 54-dim frames. Smaller = more similar.
"""
import numpy as np
from numba import njit


def dtw_reference(a, b, band=None):
    """Slow, plain-Python version. Used only to check the fast one."""
    n, m = len(a), len(b)
    INF = float("inf")
    D = [[INF] * m for _ in range(n)]
    for i in range(n):
        lo, hi = 0, m - 1
        if band is not None:
            c = i * (m - 1) / max(n - 1, 1)
            lo, hi = max(0, int(np.ceil(c - band))), min(m - 1, int(np.floor(c + band)))
        for j in range(lo, hi + 1):
            d = float(np.sqrt(((a[i] - b[j]) ** 2).sum()))
            if i == 0 and j == 0:
                D[i][j] = 2 * d
                continue
            best = INF
            if i > 0:
                best = min(best, D[i - 1][j] + d)            # vertical
            if j > 0:
                best = min(best, D[i][j - 1] + d)            # horizontal
            if i > 0 and j > 0:
                best = min(best, D[i - 1][j - 1] + 2 * d)    # diagonal
            D[i][j] = best
    return D[n - 1][m - 1] / (n + m)


@njit(cache=True)
def dtw(a, b, band=-1.0):
    """Fast version (Numba). band < 0 means unconstrained; otherwise a radius in frames
    around the length-scaled diagonal."""
    n, m = a.shape[0], b.shape[0]
    INF = np.inf
    prev = np.full(m, INF)
    cur = np.full(m, INF)
    for i in range(n):
        lo, hi = 0, m - 1
        if band >= 0:
            c = i * (m - 1) / max(n - 1, 1)
            lo = max(0, int(np.ceil(c - band)))
            hi = min(m - 1, int(np.floor(c + band)))
        cur[:] = INF
        for j in range(lo, hi + 1):
            s = 0.0
            for k in range(a.shape[1]):
                diff = a[i, k] - b[j, k]
                s += diff * diff
            d = np.sqrt(s)
            if i == 0 and j == 0:
                cur[j] = 2 * d
                continue
            best = INF
            if i > 0 and prev[j] + d < best:
                best = prev[j] + d
            if j > 0 and cur[j - 1] + d < best:
                best = cur[j - 1] + d
            if i > 0 and j > 0 and prev[j - 1] + 2 * d < best:
                best = prev[j - 1] + 2 * d
            cur[j] = best
        prev, cur = cur, prev
    return prev[m - 1] / (n + m)


def band_radius(n, m, share):
    """Band radius in frames for a window given as a share of the longer sequence
    (PROTOCOL.md, Amendment A1). The band is centred on the length-scaled diagonal
    j = i * (m - 1) / (n - 1), i.e. on normalised time, so a length difference alone never
    pushes the end cell (n - 1, m - 1) outside the band. share=None means unconstrained."""
    return -1.0 if share is None else share * max(n, m)


def path_exists(n, m, radius):
    """True if the band contains a warping path from (0, 0) to (n - 1, m - 1).
    Uses the same window rule as dtw(). Row i can be entered from row i - 1 only by a
    vertical or diagonal step, so each row's window must start at most one column after
    the previous row's window ends; within a row, horizontal steps fill the window."""
    if radius < 0:
        return True
    prev_hi = -1
    for i in range(n):
        c = i * (m - 1) / max(n - 1, 1)
        lo, hi = max(0, int(np.ceil(c - radius))), min(m - 1, int(np.floor(c + radius)))
        if lo > hi or lo > prev_hi + 1:
            return False
        prev_hi = hi
    return prev_hi == m - 1


def dtw_matrix(queries, gallery, band=-1.0):
    """Distance matrix (len(queries), len(gallery))."""
    out = np.empty((len(queries), len(gallery)))
    for qi, q in enumerate(queries):
        for gi, g in enumerate(gallery):
            out[qi, gi] = dtw(q, g, band)
    return out
