from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch

from trustdepth3d.models.unidepth_adapter import UniDepthAdapter
from trustdepth3d.types import DepthPrediction


def test_depth_prediction_exposes_required_image_and_camera_shapes() -> None:
    height, width = 4, 6
    prediction = DepthPrediction(
        depth_m=np.ones((height, width), dtype=np.float32),
        raw_confidence=np.zeros((height, width), dtype=np.float32),
        points_camera_m=np.zeros((height, width, 3), dtype=np.float32),
        intrinsics=np.eye(3, dtype=np.float32),
        latency_ms=12.5,
        peak_vram_mb=64.0,
    )

    assert prediction.depth_m.shape == (height, width)
    assert prediction.raw_confidence.shape == (height, width)
    assert prediction.points_camera_m.shape == (height, width, 3)
    assert prediction.intrinsics.shape == (3, 3)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("depth_m", np.ones((4, 6, 1), dtype=np.float32)),
        ("raw_confidence", np.full((4, 6), np.nan, dtype=np.float32)),
        ("points_camera_m", np.zeros((4, 6, 2), dtype=np.float32)),
        ("intrinsics", np.ones((3, 3), dtype=np.float32) * np.inf),
    ],
)
def test_depth_prediction_rejects_invalid_array_contracts(
    field_name: str, value: np.ndarray
) -> None:
    values: dict[str, np.ndarray] = {
        "depth_m": np.ones((4, 6), dtype=np.float32),
        "raw_confidence": np.zeros((4, 6), dtype=np.float32),
        "points_camera_m": np.zeros((4, 6, 3), dtype=np.float32),
        "intrinsics": np.eye(3, dtype=np.float32),
    }
    values[field_name] = value

    with pytest.raises(ValueError, match=field_name):
        DepthPrediction(
            **values,
            latency_ms=1.0,
            peak_vram_mb=2.0,
        )


def test_depth_prediction_rejects_non_positive_depth() -> None:
    with pytest.raises(ValueError, match="depth_m"):
        DepthPrediction(
            depth_m=np.array([[0.0]], dtype=np.float32),
            raw_confidence=np.array([[0.0]], dtype=np.float32),
            points_camera_m=np.zeros((1, 1, 3), dtype=np.float32),
            intrinsics=np.eye(3, dtype=np.float32),
            latency_ms=1.0,
            peak_vram_mb=2.0,
        )


class _TensorOutputModel:
    def __init__(self) -> None:
        self.parameter = torch.nn.Parameter(torch.ones(1))
        self.training = True
        self.device: torch.device | None = None
        self.dtype: torch.dtype | None = None
        self.rgb: torch.Tensor | None = None
        self.camera: torch.Tensor | None = None

    def to(
        self, device: torch.device | None = None, dtype: torch.dtype | None = None
    ) -> _TensorOutputModel:
        if device is not None:
            self.device = torch.device(device)
        if dtype is not None:
            self.dtype = dtype
            self.parameter.data = self.parameter.data.to(dtype=dtype)
        return self

    def eval(self) -> _TensorOutputModel:
        self.training = False
        return self

    def parameters(self) -> list[torch.nn.Parameter]:
        return [self.parameter]

    def infer(self, rgb: torch.Tensor, camera: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        self.rgb = rgb.detach().clone()
        self.camera = None if camera is None else camera.detach().clone()
        return {
            "depth": torch.tensor([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]], dtype=torch.float64),
            "confidence": torch.tensor(
                [[[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]]], dtype=torch.float64
            ),
            "points": torch.tensor(
                [
                    [
                        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                        [[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
                        [[13.0, 14.0, 15.0], [16.0, 17.0, 18.0]],
                    ]
                ],
                dtype=torch.float64,
            ),
            "intrinsics": (
                camera.to(dtype=torch.float64).unsqueeze(0)
                if camera is not None
                else torch.tensor(
                    [[[4.0, 0.0, 2.0], [0.0, 5.0, 1.0], [0.0, 0.0, 1.0]]],
                    dtype=torch.float64,
                )
            ),
        }


def test_adapter_normalizes_tensor_outputs_and_restores_horizontal_flip() -> None:
    model = _TensorOutputModel()
    adapter = UniDepthAdapter(model=model, device="cpu", dtype="float16")
    rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    intrinsics = np.array([[4.0, 0.0, 1.0], [0.0, 5.0, 1.0], [0.0, 0.0, 1.0]])

    prediction = adapter.predict(rgb, intrinsics, resolution_level=5, horizontal_flip=True)

    assert model.device == torch.device("cpu")
    assert adapter.dtype is torch.float16
    assert model.dtype is torch.float16
    assert model.parameter.dtype is torch.float16
    assert model.training is False
    assert model.parameter.requires_grad is False
    assert model.rgb is not None
    np.testing.assert_array_equal(
        model.rgb.numpy(), np.ascontiguousarray(rgb[:, ::-1]).transpose(2, 0, 1)
    )
    assert model.camera is not None
    np.testing.assert_array_equal(
        model.camera.numpy(), np.array([[4.0, 0.0, 1.0], [0.0, 5.0, 1.0], [0.0, 0.0, 1.0]])
    )
    assert prediction.depth_m.dtype == np.float32
    assert prediction.raw_confidence.dtype == np.float32
    assert prediction.points_camera_m.dtype == np.float32
    assert prediction.intrinsics.dtype == np.float32
    np.testing.assert_array_equal(prediction.depth_m, [[3.0, 2.0, 1.0], [6.0, 5.0, 4.0]])
    np.testing.assert_array_equal(
        prediction.points_camera_m[..., 0], [[-3.0, -2.0, -1.0], [-6.0, -5.0, -4.0]]
    )
    np.testing.assert_array_equal(prediction.intrinsics, intrinsics.astype(np.float32))
    assert prediction.latency_ms >= 0.0
    assert prediction.peak_vram_mb == 0.0


def test_adapter_copies_read_only_rgb_before_torch_conversion() -> None:
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb.setflags(write=False)
    adapter = UniDepthAdapter(model=_TensorOutputModel(), device="cpu")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adapter.predict(rgb, None, resolution_level=5)

    messages = [str(item.message) for item in caught]
    assert not any("not writable" in message for message in messages)


def test_adapter_rejects_an_unknown_configured_dtype() -> None:
    with pytest.raises(ValueError, match="dtype"):
        UniDepthAdapter(model=_TensorOutputModel(), device="cpu", dtype="not-a-torch-dtype")


class _WrongResolutionModel(_TensorOutputModel):
    def infer(
        self, rgb: torch.Tensor, camera: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        return {
            "depth": torch.ones((1, 1, 1, 1)),
            "confidence": torch.ones((1, 1, 1, 1)),
            "points": torch.ones((1, 3, 1, 1)),
            "intrinsics": torch.eye(3).unsqueeze(0),
        }


def test_adapter_rejects_outputs_that_are_not_at_the_original_rgb_resolution() -> None:
    adapter = UniDepthAdapter(model=_WrongResolutionModel(), device="cpu")

    with pytest.raises(ValueError, match="original RGB resolution"):
        adapter.predict(np.zeros((2, 3, 3), dtype=np.uint8), None, resolution_level=5)


@pytest.mark.parametrize("resolution_level", [False, True])
def test_adapter_rejects_boolean_resolution_levels(resolution_level: bool) -> None:
    adapter = UniDepthAdapter(model=_TensorOutputModel(), device="cpu")

    with pytest.raises(ValueError, match="resolution_level"):
        adapter.predict(
            np.zeros((2, 3, 3), dtype=np.uint8), None, resolution_level=resolution_level
        )


class _MissingKeyModel(_TensorOutputModel):
    def infer(self, rgb: torch.Tensor, camera: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        return {"depth": torch.ones((1, 1, 2, 3)), "unexpected": torch.ones(1)}


def test_adapter_lists_available_upstream_keys_when_required_key_is_missing() -> None:
    adapter = UniDepthAdapter(model=_MissingKeyModel(), device="cpu")

    with pytest.raises(KeyError, match=r"confidence.*depth.*unexpected"):
        adapter.predict(np.zeros((2, 3, 3), dtype=np.uint8), None, resolution_level=5)


@pytest.mark.parametrize(
    ("rgb", "intrinsics", "resolution_level", "field_name"),
    [
        (np.zeros((2, 3), dtype=np.uint8), None, 5, "rgb_uint8"),
        (np.zeros((2, 3, 3), dtype=np.float32), None, 5, "rgb_uint8"),
        (np.zeros((2, 3, 3), dtype=np.uint8), np.ones((2, 2)), 5, "intrinsics"),
        (np.zeros((2, 3, 3), dtype=np.uint8), None, 10, "resolution_level"),
    ],
)
def test_adapter_rejects_invalid_inputs(
    rgb: np.ndarray, intrinsics: np.ndarray | None, resolution_level: int, field_name: str
) -> None:
    adapter = UniDepthAdapter(model=_TensorOutputModel(), device="cpu")

    with pytest.raises(ValueError, match=field_name):
        adapter.predict(rgb, intrinsics, resolution_level=resolution_level)
