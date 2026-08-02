from __future__ import annotations

import cv2
import numpy as np

from trustdepth3d.features.tta import TTA_NAMES, TTAPrediction
from trustdepth3d.metrics.detection import percentile_rank

FEATURE_NAMES = (
    "raw_risk",
    "raw_percentile",
    "tta_log_std",
    "rgb_grad",
    "depth_log_grad",
    "log_depth",
)


def _normalized_sobel(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    stable_values = np.array(values, dtype=np.float64, order="C", copy=True)
    sobel_x = cv2.Sobel(stable_values, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(stable_values, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = np.hypot(sobel_x, sobel_y, dtype=np.float64)
    scale = float(np.percentile(magnitude[valid_mask], 95))
    if scale <= 0:
        return np.zeros(values.shape, dtype=np.float32)
    return np.clip(magnitude / scale, 0.0, 2.0).astype(np.float32)


def build_pixel_features(
    rgb_uint8: np.ndarray,
    predictions: dict[str, TTAPrediction],
    raw_direction: int,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Return the frozen H x W x 6 float32 deploy-feature tensor."""
    if (
        not isinstance(rgb_uint8, np.ndarray)
        or rgb_uint8.dtype != np.uint8
        or rgb_uint8.ndim != 3
        or rgb_uint8.shape[2] != 3
    ):
        raise ValueError("rgb_uint8 must have shape (H, W, 3) and dtype uint8")
    shape = rgb_uint8.shape[:2]
    if (
        not isinstance(valid_mask, np.ndarray)
        or valid_mask.dtype != np.bool_
        or valid_mask.shape != shape
        or not np.any(valid_mask)
    ):
        raise ValueError("valid_mask must be a non-empty boolean HxW array")
    if raw_direction not in (-1, 1) or isinstance(raw_direction, bool):
        raise ValueError("raw_direction must be -1 or +1")
    if not isinstance(predictions, dict) or set(predictions) != set(TTA_NAMES):
        raise ValueError("predictions must contain exactly the frozen TTA names")
    for name in TTA_NAMES:
        prediction = predictions[name]
        if not isinstance(prediction, TTAPrediction) or prediction.name != name:
            raise TypeError("predictions must contain matching TTAPrediction values")
        if prediction.depth_m.shape != shape or prediction.raw_confidence.shape != shape:
            raise ValueError("all TTA predictions must align with the RGB shape")

    base = predictions["base_l5"]
    raw_risk = (base.raw_confidence * raw_direction).astype(np.float32)
    raw_percentile = percentile_rank(base.raw_confidence, valid_mask).astype(np.float32)

    depth_stack = np.stack(
        [predictions[name].depth_m for name in TTA_NAMES], axis=0
    ).astype(np.float32)
    epsilon = np.finfo(np.float32).tiny
    tta_log_std = np.std(np.log(np.clip(depth_stack, epsilon, None)), axis=0, ddof=0).astype(
        np.float32
    )

    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    rgb_grad = _normalized_sobel(gray, valid_mask)
    log_base_depth = np.log(np.clip(base.depth_m, epsilon, None)).astype(np.float32)
    depth_log_grad = _normalized_sobel(log_base_depth, valid_mask)
    log_depth = np.log(np.clip(base.depth_m, 0.3, 8.0)).astype(np.float32)

    features = np.stack(
        (
            raw_risk,
            raw_percentile,
            tta_log_std,
            rgb_grad,
            depth_log_grad,
            log_depth,
        ),
        axis=-1,
    ).astype(np.float32)
    features[~valid_mask] = np.nan
    if not np.isfinite(features[valid_mask]).all():
        raise ValueError("valid deploy features must be finite")
    return features
