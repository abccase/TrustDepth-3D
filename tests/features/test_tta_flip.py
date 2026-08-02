from __future__ import annotations

import numpy as np
import pytest
import torch

from trustdepth3d.features.tta import flip_intrinsics, undo_horizontal_flip
from trustdepth3d.models.unidepth_adapter import UniDepthAdapter


@pytest.mark.parametrize(
    "array",
    [
        np.arange(12, dtype=np.float32).reshape(3, 4),
        np.arange(36, dtype=np.float32).reshape(3, 4, 3),
    ],
)
def test_undo_horizontal_flip_is_an_involution(array: np.ndarray) -> None:
    restored = undo_horizontal_flip(undo_horizontal_flip(array))

    np.testing.assert_array_equal(restored, array)


def test_undo_horizontal_flip_reverses_the_pixel_width_axis() -> None:
    image = np.arange(24, dtype=np.float32).reshape(2, 4, 3)

    restored = undo_horizontal_flip(image)

    np.testing.assert_array_equal(restored[:, 0], image[:, -1])
    np.testing.assert_array_equal(restored[:, -1], image[:, 0])


def test_flip_intrinsics_uses_exact_pixel_center_transform_without_mutation() -> None:
    intrinsics = np.array(
        [[525.0, 0.0, 318.6], [0.0, 524.0, 239.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    before = intrinsics.copy()

    flipped = flip_intrinsics(intrinsics, width=640)

    np.testing.assert_array_equal(intrinsics, before)
    assert flipped[0, 2] == pytest.approx(320.4)
    np.testing.assert_array_equal(flipped[[0, 1, 1], [0, 1, 2]], [525.0, 524.0, 239.5])


@pytest.mark.parametrize("width", [True, 1, 0, -1])
def test_flip_intrinsics_rejects_invalid_width(width: int) -> None:
    with pytest.raises((TypeError, ValueError), match="width"):
        flip_intrinsics(np.eye(3, dtype=np.float32), width)


class _CoordinateModel:
    def __init__(self) -> None:
        self.parameter = torch.nn.Parameter(torch.ones(1))
        self.resolution_level = 0

    def to(self, **_: object) -> _CoordinateModel:
        return self

    def eval(self) -> _CoordinateModel:
        return self

    def parameters(self) -> list[torch.nn.Parameter]:
        return [self.parameter]

    def infer(self, rgb: torch.Tensor, camera: torch.Tensor) -> dict[str, torch.Tensor]:
        depth = rgb[0].to(dtype=torch.float32) + 1.0
        height, width = depth.shape
        return {
            "depth": depth[None, None],
            "confidence": depth[None, None] / 10.0,
            "points": torch.zeros((1, 3, height, width), dtype=torch.float32),
            "intrinsics": camera[None],
        }


def test_adapter_flip_restores_depth_confidence_and_intrinsics_to_base_coordinates() -> None:
    rgb = np.zeros((2, 4, 3), dtype=np.uint8)
    rgb[..., 0] = np.arange(4, dtype=np.uint8)
    intrinsics = np.array(
        [[4.0, 0.0, 1.25], [0.0, 5.0, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    adapter = UniDepthAdapter(model=_CoordinateModel(), device="cpu", dtype="float32")

    base = adapter.predict(rgb, intrinsics, resolution_level=5)
    flipped = adapter.predict(rgb, intrinsics, resolution_level=5, horizontal_flip=True)

    np.testing.assert_array_equal(flipped.depth_m, base.depth_m)
    np.testing.assert_array_equal(flipped.raw_confidence, base.raw_confidence)
    np.testing.assert_allclose(flipped.intrinsics, intrinsics)
