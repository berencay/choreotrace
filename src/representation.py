"""Canonical coordinates (PROTOCOL.md §4): root-relative, heading-aligned, scale-free.

Uses only the sequence itself, so it can be applied to any split without leakage.
"""
import numpy as np

FPS = 60
L_SHO, R_SHO, L_HIP, R_HIP, L_ANK, R_ANK, NOSE = 5, 6, 11, 12, 15, 16, 0
HEADING_FRAMES = 30          # first 0.5 s
MIN_R = 0.9                  # heading reliability threshold


def horizontal_axes(up_axis: int):
    """The two coordinate axes that span the horizontal plane."""
    return [a for a in range(3) if a != up_axis]


def torso_length(x):
    """Per-frame distance between shoulder midpoint and hip midpoint."""
    return np.linalg.norm((x[:, L_SHO] + x[:, R_SHO]) / 2 - (x[:, L_HIP] + x[:, R_HIP]) / 2, axis=1)


def heading(x, up_axis: int, start: int = 0, frames: int = HEADING_FRAMES):
    """Mean horizontal hip direction (left -> right hip) in a window.

    Returns (angle in radians, R). R is the mean resultant length of the per-frame unit
    directions: 1 = steady direction, near 0 = the dancer is turning.
    """
    h0, h1 = horizontal_axes(up_axis)
    v = (x[start:start + frames, R_HIP] - x[start:start + frames, L_HIP])[:, [h0, h1]]
    unit = v / np.linalg.norm(v, axis=1, keepdims=True)
    mean = unit.mean(axis=0)
    return float(np.arctan2(mean[1], mean[0])), float(np.linalg.norm(mean))


def rotate_about_vertical(points, angle, up_axis: int):
    """Rotate (..., 3) points by `angle` in the horizontal plane."""
    h0, h1 = horizontal_axes(up_axis)
    c, s = np.cos(angle), np.sin(angle)
    out = points.copy()
    out[..., h0] = c * points[..., h0] - s * points[..., h1]
    out[..., h1] = s * points[..., h0] + c * points[..., h1]
    return out


def canonicalize(x, up_axis: int):
    """(N, 17, 3) keypoints -> ((N, 54) canonical features, info).

    54 = 17 joints x 3 (relative to the hip midpoint) + 3 (root travel from frame 0).
    """
    root = (x[:, L_HIP] + x[:, R_HIP]) / 2
    rel = x - root[:, None, :]
    travel = root - root[0]

    angle, r = heading(x, up_axis)
    flagged = r < MIN_R
    if not flagged:                                   # turn the start heading onto +h0
        rel = rotate_about_vertical(rel, -angle, up_axis)
        travel = rotate_about_vertical(travel, -angle, up_axis)

    scale = float(np.median(torso_length(x)))
    feats = np.concatenate([rel.reshape(len(x), 51), travel], axis=1) / scale
    return feats, {"R": r, "heading_flagged": bool(flagged), "scale": scale}
