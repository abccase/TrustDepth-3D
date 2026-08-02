from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import numpy as np
from scipy.spatial import cKDTree

from trustdepth3d.geometry.unproject import unproject_depth


@dataclass(frozen=True)
class PointCloudMetrics:
    precision: float
    recall: float
    fscore: float
    predicted_points: int
    reference_points: int
    threshold_m: float


def per_pixel_3d_error(
    pred_depth_m: np.ndarray,
    gt_depth_m: np.ndarray,
    intrinsics: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Return camera-frame L2 errors in row-major valid-pixel order."""
    pred = np.asarray(pred_depth_m)
    gt = np.asarray(gt_depth_m)
    if pred.shape != gt.shape:
        raise ValueError("predicted and ground-truth depths must share shape")
    pred_points, pred_pixels = unproject_depth(pred, intrinsics, valid_mask)
    gt_points, gt_pixels = unproject_depth(gt, intrinsics, valid_mask)
    if not np.array_equal(pred_pixels, gt_pixels):
        raise ValueError("predicted and ground-truth pixel order mismatch")
    return np.linalg.norm(pred_points - gt_points, axis=1)


def pointcloud_metrics(
    predicted: np.ndarray,
    reference: np.ndarray,
    threshold_m: float,
) -> PointCloudMetrics:
    """Return bidirectional nearest-neighbour metrics at a metric threshold."""
    if (
        isinstance(threshold_m, bool)
        or not isinstance(threshold_m, Real)
        or not np.isfinite(threshold_m)
        or threshold_m <= 0
    ):
        raise ValueError("threshold_m must be a finite positive scalar")
    predicted_points = np.asarray(predicted)
    reference_points = np.asarray(reference)
    for name, points in (
        ("predicted", predicted_points),
        ("reference", reference_points),
    ):
        if (
            points.ndim != 2
            or points.shape[1:] != (3,)
            or points.shape[0] == 0
            or not np.issubdtype(points.dtype, np.number)
            or not np.isfinite(points).all()
        ):
            raise ValueError(f"{name} point cloud must be a non-empty finite numeric Nx3 array")
    predicted_to_reference = cKDTree(reference_points).query(
        predicted_points, k=1, workers=1
    )[0]
    reference_to_predicted = cKDTree(predicted_points).query(
        reference_points, k=1, workers=1
    )[0]
    threshold = float(threshold_m)
    precision = float(np.mean(predicted_to_reference <= threshold))
    recall = float(np.mean(reference_to_predicted <= threshold))
    denominator = precision + recall
    fscore = 0.0 if denominator == 0.0 else 2.0 * precision * recall / denominator
    return PointCloudMetrics(
        precision,
        recall,
        fscore,
        int(predicted_points.shape[0]),
        int(reference_points.shape[0]),
        threshold,
    )
