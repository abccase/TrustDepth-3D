from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

if TYPE_CHECKING:
    from trustdepth3d.models.unidepth_adapter import UniDepthAdapter


TTA_PROTOCOL_VERSION = "flip5-low3-high7-v1"
TTA_NAMES = ("base_l5", "flip_l5", "low_l3", "high_l7")


@dataclass(frozen=True)
class TTAPrediction:
    """One aligned TTA prediction in original-image pixel coordinates."""

    name: str
    depth_m: np.ndarray
    raw_confidence: np.ndarray
    resolution_level: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        if self.depth_m.ndim != 2 or self.raw_confidence.shape != self.depth_m.shape:
            raise ValueError("TTA depth and confidence must share shape (H, W)")
        if not np.isfinite(self.depth_m).all() or not np.all(self.depth_m > 0):
            raise ValueError("TTA depth must be finite and strictly positive")
        if not np.isfinite(self.raw_confidence).all():
            raise ValueError("TTA confidence must be finite")
        if (
            isinstance(self.resolution_level, bool)
            or not isinstance(self.resolution_level, int)
            or not 0 <= self.resolution_level <= 9
        ):
            raise ValueError("resolution_level must be an integer in [0, 9]")


def flip_intrinsics(intrinsics: np.ndarray, width: int) -> np.ndarray:
    """Return intrinsics for a horizontal pixel flip without modifying the input."""
    if not isinstance(intrinsics, np.ndarray) or intrinsics.shape != (3, 3):
        raise ValueError("intrinsics must be a finite array with shape (3, 3)")
    if not np.isfinite(intrinsics).all():
        raise ValueError("intrinsics must be a finite array with shape (3, 3)")
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError("width must be an integer greater than 1")
    if width <= 1:
        raise ValueError("width must be greater than 1")
    flipped = intrinsics.copy()
    flipped[0, 2] = (width - 1) - flipped[0, 2]
    return flipped


def undo_horizontal_flip(array: np.ndarray) -> np.ndarray:
    """Reverse the width axis of an HxW or HxWxC pixel array."""
    if not isinstance(array, np.ndarray) or array.ndim not in (2, 3):
        raise ValueError("array must have shape (H, W) or (H, W, C)")
    return np.flip(array, axis=1).copy()


def resize_pixel_array(
    array: np.ndarray,
    output_shape: tuple[int, int],
    *,
    is_valid_mask: bool,
) -> np.ndarray:
    """Resize a pixel array from HxW to ``output_shape=(height, width)``."""
    if not isinstance(array, np.ndarray) or array.ndim not in (2, 3):
        raise ValueError("array must be a 2D or 3D pixel array")
    if (
        not isinstance(output_shape, tuple)
        or len(output_shape) != 2
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in output_shape
        )
    ):
        raise ValueError("output_shape must be positive integer (height, width)")
    if is_valid_mask:
        if array.dtype != np.bool_ or array.ndim != 2:
            raise TypeError("valid mask must be a 2D boolean array")
        resized = cv2.resize(
            array.astype(np.uint8),
            (output_shape[1], output_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        return resized.astype(np.bool_)
    if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
        raise ValueError("pixel values must be finite numeric data")
    resized = cv2.resize(
        array.astype(np.float32, copy=False),
        (output_shape[1], output_shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    return np.asarray(resized, dtype=np.float32)


def collect_tta_predictions(
    adapter: UniDepthAdapter,
    rgb_uint8: np.ndarray,
    intrinsics: np.ndarray,
    levels: tuple[int, int, int] = (5, 3, 7),
) -> dict[str, TTAPrediction]:
    """Collect and align exactly the frozen base/flip/low/high prediction set."""
    predictions, _ = collect_tta_predictions_with_performance(
        adapter, rgb_uint8, intrinsics, levels
    )
    return predictions


def collect_tta_predictions_with_performance(
    adapter: UniDepthAdapter,
    rgb_uint8: np.ndarray,
    intrinsics: np.ndarray,
    levels: tuple[int, int, int] = (5, 3, 7),
) -> tuple[dict[str, TTAPrediction], dict[str, dict[str, float]]]:
    """Collect aligned TTA predictions and auditable per-variant performance."""
    if not isinstance(rgb_uint8, np.ndarray) or rgb_uint8.dtype != np.uint8:
        raise ValueError("rgb_uint8 must be uint8")
    if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
        raise ValueError("rgb_uint8 must have shape (H, W, 3)")
    if (
        not isinstance(levels, tuple)
        or len(levels) != 3
        or any(isinstance(level, bool) or not isinstance(level, int) for level in levels)
    ):
        raise ValueError("levels must be an integer (base, low, high) triple")
    base_level, low_level, high_level = levels
    calls: tuple[tuple[str, int, bool], ...] = (
        (TTA_NAMES[0], base_level, False),
        (TTA_NAMES[1], base_level, True),
        (TTA_NAMES[2], low_level, False),
        (TTA_NAMES[3], high_level, False),
    )
    output_shape = rgb_uint8.shape[:2]
    collected: dict[str, TTAPrediction] = {}
    performance: dict[str, dict[str, float]] = {}
    for name, level, horizontal_flip in calls:
        started = time.perf_counter()
        prediction: Any = adapter.predict(
            rgb_uint8,
            intrinsics,
            level,
            horizontal_flip=horizontal_flip,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        depth = resize_pixel_array(
            np.asarray(prediction.depth_m), output_shape, is_valid_mask=False
        )
        confidence = resize_pixel_array(
            np.asarray(prediction.raw_confidence), output_shape, is_valid_mask=False
        )
        collected[name] = TTAPrediction(name, depth, confidence, level)
        latency_ms = float(getattr(prediction, "latency_ms", elapsed_ms))
        peak_vram_mb = float(getattr(prediction, "peak_vram_mb", 0.0))
        if (
            not np.isfinite((latency_ms, peak_vram_mb)).all()
            or latency_ms < 0
            or peak_vram_mb < 0
        ):
            raise ValueError("TTA performance values must be finite and non-negative")
        performance[name] = {
            "latency_ms": latency_ms,
            "peak_vram_mb": peak_vram_mb,
        }
    return collected, performance
