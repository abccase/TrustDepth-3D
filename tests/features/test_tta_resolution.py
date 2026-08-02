from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from trustdepth3d.features.tta import (
    TTA_PROTOCOL_VERSION,
    collect_tta_predictions,
    resize_pixel_array,
)
from trustdepth3d.pipelines.infer import build_cache_key, build_tta_cache_key


class _RecordingAdapter:
    def __init__(self, shapes: list[tuple[int, int]] | None = None) -> None:
        self.calls: list[tuple[int, bool]] = []
        self.shapes = shapes or [(3, 5)] * 4

    def predict(
        self,
        _rgb: np.ndarray,
        _intrinsics: np.ndarray,
        resolution_level: int,
        *,
        horizontal_flip: bool = False,
    ) -> SimpleNamespace:
        self.calls.append((resolution_level, horizontal_flip))
        height, width = self.shapes[len(self.calls) - 1]
        return SimpleNamespace(
            depth_m=np.full((height, width), len(self.calls), dtype=np.float32),
            raw_confidence=np.full((height, width), len(self.calls) / 10, dtype=np.float32),
        )


def test_collector_uses_exact_four_names_and_frozen_call_order() -> None:
    adapter = _RecordingAdapter()

    predictions = collect_tta_predictions(
        adapter,
        np.zeros((3, 5, 3), dtype=np.uint8),
        np.eye(3, dtype=np.float32),
    )

    assert tuple(predictions) == ("base_l5", "flip_l5", "low_l3", "high_l7")
    assert adapter.calls == [(5, False), (5, True), (3, False), (7, False)]
    assert [item.resolution_level for item in predictions.values()] == [5, 5, 3, 7]


def test_collector_aligns_all_depth_and_confidence_to_rgb_shape() -> None:
    adapter = _RecordingAdapter([(3, 5), (2, 4), (1, 2), (6, 10)])

    predictions = collect_tta_predictions(
        adapter,
        np.zeros((3, 5, 3), dtype=np.uint8),
        np.eye(3, dtype=np.float32),
    )

    assert all(item.depth_m.shape == (3, 5) for item in predictions.values())
    assert all(item.raw_confidence.shape == (3, 5) for item in predictions.values())


def test_resize_uses_bilinear_for_values_and_nearest_for_valid_masks() -> None:
    values = np.array([[1.0, 2.0], [3.0, 5.0]], dtype=np.float32)
    mask = np.array([[True, False], [False, True]])

    resized_values = resize_pixel_array(values, (4, 3), is_valid_mask=False)
    resized_mask = resize_pixel_array(mask, (4, 3), is_valid_mask=True)

    np.testing.assert_allclose(
        resized_values,
        cv2.resize(values, (3, 4), interpolation=cv2.INTER_LINEAR),
    )
    np.testing.assert_array_equal(
        resized_mask,
        cv2.resize(mask.astype(np.uint8), (3, 4), interpolation=cv2.INTER_NEAREST).astype(bool),
    )
    assert resized_values.dtype == np.float32
    assert resized_mask.dtype == np.bool_


def test_tta_cache_key_adds_frozen_protocol_and_differs_from_base(tmp_path) -> None:
    rgb_path = tmp_path / "rgb.bin"
    rgb_path.write_bytes(b"rgb")
    intrinsics = np.eye(3, dtype=np.float32)

    base = build_cache_key(rgb_path, intrinsics, "u", "r", 5, "float16")
    tta = build_tta_cache_key(rgb_path, intrinsics, "u", "r", "float16")

    assert TTA_PROTOCOL_VERSION == "flip5-low3-high7-v1"
    assert tta.payload["tta_protocol"] == TTA_PROTOCOL_VERSION
    assert tta.digest != base.digest
