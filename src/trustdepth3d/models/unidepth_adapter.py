from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from trustdepth3d.features.tta import flip_intrinsics, undo_horizontal_flip
from trustdepth3d.types import DepthPrediction


class UniDepthAdapter:
    """Frozen UniDepthV2 adapter with normalized NumPy outputs."""

    def __init__(
        self,
        repo_id: str = "lpiccinelli/unidepth-v2-vits14",
        device: str | torch.device = "cuda",
        dtype: str | torch.dtype = "float16",
        model: Any | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.device = torch.device(device)
        self.dtype = self._resolve_dtype(dtype)

        if model is None:
            from unidepth.models import UniDepthV2

            model = UniDepthV2.from_pretrained(repo_id)
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
            if parameter.is_floating_point() and parameter.dtype != self.dtype:
                raise RuntimeError(
                    f"model dtype verification failed: expected {self.dtype}, got {parameter.dtype}"
                )

    @staticmethod
    def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
        if isinstance(dtype, torch.dtype):
            resolved = dtype
        elif isinstance(dtype, str):
            resolved = getattr(torch, dtype, None)
        else:
            resolved = None
        if not isinstance(resolved, torch.dtype) or not resolved.is_floating_point:
            raise ValueError(f"dtype must name a floating torch dtype; got {dtype!r}")
        return resolved

    def predict(
        self,
        rgb_uint8: np.ndarray,
        intrinsics: np.ndarray | None,
        resolution_level: int,
        horizontal_flip: bool = False,
    ) -> DepthPrediction:
        self._validate_inputs(rgb_uint8, intrinsics, resolution_level)
        height, width = rgb_uint8.shape[:2]
        input_rgb = np.array(
            rgb_uint8[:, ::-1] if horizontal_flip else rgb_uint8,
            dtype=np.uint8,
            copy=True,
            order="C",
        )
        rgb_tensor = torch.from_numpy(input_rgb.transpose(2, 0, 1))
        camera = self._prepare_camera(intrinsics, width, horizontal_flip)
        self.model.resolution_level = resolution_level

        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)
        started_at = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.infer(rgb_tensor, camera)
        if is_cuda:
            torch.cuda.synchronize(self.device)
        latency_ms = (time.perf_counter() - started_at) * 1000.0
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(self.device) / (1024.0**2) if is_cuda else 0.0
        )

        if not isinstance(outputs, Mapping):
            raise TypeError("UniDepth infer output must be a mapping")
        required_keys = {"depth", "confidence", "points", "intrinsics"}
        missing_keys = sorted(required_keys.difference(outputs))
        if missing_keys:
            available_keys = ", ".join(sorted(outputs))
            raise KeyError(
                f"Missing UniDepth output keys: {', '.join(missing_keys)}; "
                f"available keys: {available_keys}"
            )

        depth = self._normalize_image(outputs["depth"], "depth")
        confidence = self._normalize_image(outputs["confidence"], "confidence")
        points = self._normalize_points(outputs["points"])
        normalized_intrinsics = self._normalize_intrinsics(outputs["intrinsics"])
        self._validate_output_resolution(depth, confidence, points, height, width)

        if horizontal_flip:
            depth = undo_horizontal_flip(depth)
            confidence = undo_horizontal_flip(confidence)
            points = undo_horizontal_flip(points)
            points[..., 0] *= -1.0
            normalized_intrinsics = flip_intrinsics(normalized_intrinsics, width)

        return DepthPrediction(
            depth_m=depth,
            raw_confidence=confidence,
            points_camera_m=points,
            intrinsics=normalized_intrinsics,
            latency_ms=latency_ms,
            peak_vram_mb=peak_vram_mb,
        )

    @staticmethod
    def _validate_inputs(
        rgb_uint8: np.ndarray, intrinsics: np.ndarray | None, resolution_level: int
    ) -> None:
        if not isinstance(rgb_uint8, np.ndarray) or rgb_uint8.dtype != np.uint8:
            raise ValueError("rgb_uint8 must be a uint8 array with shape (H, W, 3)")
        if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
            raise ValueError("rgb_uint8 must have shape (H, W, 3)")
        if (
            isinstance(resolution_level, bool)
            or not isinstance(resolution_level, int)
            or not 0 <= resolution_level <= 9
        ):
            raise ValueError("resolution_level must be an integer in [0, 9]")
        if intrinsics is not None and (
            not isinstance(intrinsics, np.ndarray)
            or intrinsics.shape != (3, 3)
            or not np.isfinite(intrinsics).all()
        ):
            raise ValueError("intrinsics must be a finite array with shape (3, 3)")

    def _prepare_camera(
        self, intrinsics: np.ndarray | None, width: int, horizontal_flip: bool
    ) -> torch.Tensor | None:
        if intrinsics is None:
            return None
        camera = intrinsics.astype(np.float32, copy=True)
        if horizontal_flip:
            camera = flip_intrinsics(camera, width)
        return torch.from_numpy(camera)

    @staticmethod
    def _validate_output_resolution(
        depth: np.ndarray,
        confidence: np.ndarray,
        points: np.ndarray,
        height: int,
        width: int,
    ) -> None:
        expected_image_shape = (height, width)
        expected_points_shape = (height, width, 3)
        if (
            depth.shape != expected_image_shape
            or confidence.shape != expected_image_shape
            or points.shape != expected_points_shape
        ):
            raise ValueError(
                "UniDepth outputs must match the original RGB resolution "
                f"{expected_image_shape}; got depth={depth.shape}, "
                f"confidence={confidence.shape}, points={points.shape}"
            )

    @staticmethod
    def _as_numpy(value: Any, field_name: str) -> np.ndarray:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"UniDepth output {field_name} must be a torch.Tensor")
        return value.detach().to(device="cpu", dtype=torch.float32).numpy()

    @classmethod
    def _normalize_image(cls, value: Any, field_name: str) -> np.ndarray:
        array = cls._as_numpy(value, field_name)
        if array.ndim == 4 and array.shape[:2] == (1, 1):
            array = array[0, 0]
        elif array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        if array.ndim != 2:
            raise ValueError(f"UniDepth output {field_name} must normalize to shape (H, W)")
        return array

    @classmethod
    def _normalize_points(cls, value: Any) -> np.ndarray:
        array = cls._as_numpy(value, "points")
        if array.ndim == 4 and array.shape[0] == 1 and array.shape[1] == 3:
            array = array[0].transpose(1, 2, 0)
        elif array.ndim == 3 and array.shape[0] == 3:
            array = array.transpose(1, 2, 0)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("UniDepth output points must normalize to shape (H, W, 3)")
        return array

    @classmethod
    def _normalize_intrinsics(cls, value: Any) -> np.ndarray:
        array = cls._as_numpy(value, "intrinsics")
        if array.ndim == 3 and array.shape[0] == 1:
            array = array[0]
        if array.shape != (3, 3):
            raise ValueError("UniDepth output intrinsics must normalize to shape (3, 3)")
        return array
