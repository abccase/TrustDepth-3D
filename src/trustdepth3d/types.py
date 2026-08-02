from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DepthPrediction:
    """Normalized single-frame UniDepth prediction in original image coordinates."""

    depth_m: np.ndarray
    raw_confidence: np.ndarray
    points_camera_m: np.ndarray
    intrinsics: np.ndarray
    latency_ms: float
    peak_vram_mb: float

    def __post_init__(self) -> None:
        height_width = self.depth_m.shape
        if self.depth_m.ndim != 2:
            raise ValueError("depth_m must have shape (H, W)")
        if self.raw_confidence.shape != height_width:
            raise ValueError("raw_confidence must have shape (H, W)")
        if self.points_camera_m.shape != (*height_width, 3):
            raise ValueError("points_camera_m must have shape (H, W, 3)")
        if self.intrinsics.shape != (3, 3):
            raise ValueError("intrinsics must have shape (3, 3)")

        for field_name, values in (
            ("depth_m", self.depth_m),
            ("raw_confidence", self.raw_confidence),
            ("points_camera_m", self.points_camera_m),
            ("intrinsics", self.intrinsics),
        ):
            if not np.isfinite(values).all():
                raise ValueError(f"{field_name} must contain only finite values")
        if not np.all(self.depth_m > 0):
            raise ValueError("depth_m must be strictly positive")
        if not np.isfinite(self.latency_ms) or self.latency_ms < 0:
            raise ValueError("latency_ms must be finite and non-negative")
        if not np.isfinite(self.peak_vram_mb) or self.peak_vram_mb < 0:
            raise ValueError("peak_vram_mb must be finite and non-negative")
