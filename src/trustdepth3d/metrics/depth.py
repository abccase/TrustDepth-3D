from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthMetrics:
    abs_rel: float
    rmse_m: float
    delta1: float
    valid_pixels: int


def compute_depth_metrics(
    pred_m: np.ndarray,
    gt_m: np.ndarray,
    valid_mask: np.ndarray,
) -> DepthMetrics:
    """Compute frozen depth metrics from finite positive values selected by ``valid_mask``."""
    if pred_m.shape != gt_m.shape or pred_m.shape != valid_mask.shape:
        raise ValueError("pred_m, gt_m, and valid_mask must have identical shapes")
    if valid_mask.dtype != np.bool_:
        raise ValueError("valid_mask must be boolean")

    retained = valid_mask & np.isfinite(pred_m) & np.isfinite(gt_m) & (pred_m > 0) & (gt_m > 0)
    pred = np.asarray(pred_m[retained], dtype=np.float64)
    gt = np.asarray(gt_m[retained], dtype=np.float64)
    if pred.size == 0:
        raise ValueError("no valid depth pixels")

    ratios = np.maximum(pred / gt, gt / pred)
    return DepthMetrics(
        abs_rel=float(np.mean(np.abs(pred - gt) / gt, dtype=np.float64)),
        rmse_m=float(np.sqrt(np.mean((pred - gt) ** 2, dtype=np.float64))),
        delta1=float(np.mean(ratios < 1.25, dtype=np.float64)),
        valid_pixels=int(pred.size),
    )
