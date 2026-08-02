from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class ColoredPointFrame:
    points_world: np.ndarray
    colors_rgb: np.ndarray

    def __post_init__(self) -> None:
        points = np.asarray(self.points_world)
        colors = np.asarray(self.colors_rgb)
        if (
            points.ndim != 2
            or points.shape[1:] != (3,)
            or points.shape[0] == 0
            or not np.issubdtype(points.dtype, np.number)
            or not np.isfinite(points).all()
        ):
            raise ValueError("points_world must be a non-empty finite numeric Nx3 array")
        if (
            colors.shape != points.shape
            or not np.issubdtype(colors.dtype, np.number)
            or not np.isfinite(colors).all()
            or np.any((colors < 0) | (colors > 255))
        ):
            raise ValueError("colors_rgb must be finite Nx3 values in [0, 255]")


def fuse_sequence(
    frames: Iterable[ColoredPointFrame],
    voxel_size_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Average world points and RGB values in lexicographically sorted voxels."""
    if (
        isinstance(voxel_size_m, bool)
        or not isinstance(voxel_size_m, Real)
        or not np.isfinite(voxel_size_m)
        or voxel_size_m <= 0
    ):
        raise ValueError("voxel_size_m must be a finite positive scalar")
    voxel_chunks: list[np.ndarray] = []
    point_sum_chunks: list[np.ndarray] = []
    color_sum_chunks: list[np.ndarray] = []
    count_chunks: list[np.ndarray] = []
    for frame in frames:
        if not isinstance(frame, ColoredPointFrame):
            raise TypeError("frames must contain only ColoredPointFrame values")
        points = np.asarray(frame.points_world, dtype=np.float64)
        colors = np.asarray(frame.colors_rgb, dtype=np.float64)
        voxel_indices = np.floor(points / float(voxel_size_m)).astype(np.int64)
        unique_voxels, inverse = np.unique(
            voxel_indices, axis=0, return_inverse=True
        )
        group_count = unique_voxels.shape[0]
        counts = np.bincount(inverse, minlength=group_count).astype(np.float64)
        point_sums = np.zeros((group_count, 3), dtype=np.float64)
        color_sums = np.zeros((group_count, 3), dtype=np.float64)
        np.add.at(point_sums, inverse, points)
        np.add.at(color_sums, inverse, colors)
        voxel_chunks.append(unique_voxels)
        point_sum_chunks.append(point_sums)
        color_sum_chunks.append(color_sums)
        count_chunks.append(counts)
    if not voxel_chunks:
        raise ValueError("frames must be a non-empty iterable")

    all_voxels = np.concatenate(voxel_chunks, axis=0)
    unique_voxels, inverse = np.unique(all_voxels, axis=0, return_inverse=True)
    group_count = unique_voxels.shape[0]
    counts = np.zeros(group_count, dtype=np.float64)
    point_sums = np.zeros((group_count, 3), dtype=np.float64)
    color_sums = np.zeros((group_count, 3), dtype=np.float64)
    np.add.at(counts, inverse, np.concatenate(count_chunks))
    np.add.at(point_sums, inverse, np.concatenate(point_sum_chunks, axis=0))
    np.add.at(color_sums, inverse, np.concatenate(color_sum_chunks, axis=0))
    return point_sums / counts[:, None], color_sums / counts[:, None]
