from __future__ import annotations

import numpy as np


def unproject_depth(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return camera-frame points and row-major integer ``(y, x)`` pixels."""
    depth = np.asarray(depth_m)
    selected = np.asarray(mask)
    camera = np.asarray(intrinsics, dtype=np.float64)
    if depth.ndim != 2 or not np.issubdtype(depth.dtype, np.number):
        raise ValueError("depth_m must be a numeric 2D array")
    if selected.shape != depth.shape or selected.dtype != np.bool_:
        raise ValueError("mask must be a boolean array matching depth_m")
    if (
        camera.shape != (3, 3)
        or not np.isfinite(camera).all()
        or camera[0, 0] <= 0
        or camera[1, 1] <= 0
    ):
        raise ValueError("intrinsics must be finite 3x3 with positive fx and fy")
    pixels = np.argwhere(selected)
    z = depth[pixels[:, 0], pixels[:, 1]].astype(np.float64, copy=False)
    if not np.isfinite(z).all() or np.any(z <= 0):
        raise ValueError("selected depth values must be finite and positive")
    y = pixels[:, 0].astype(np.float64, copy=False)
    x = pixels[:, 1].astype(np.float64, copy=False)
    points = np.column_stack(
        (
            (x - camera[0, 2]) * z / camera[0, 0],
            (y - camera[1, 2]) * z / camera[1, 1],
            z,
        )
    )
    return points, pixels
