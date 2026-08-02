from __future__ import annotations

import inspect

import numpy as np

from trustdepth3d.features.pixel_features import (
    FEATURE_NAMES,
    _normalized_sobel,
    build_pixel_features,
)
from trustdepth3d.features.tta import TTA_NAMES, TTAPrediction


def _predictions(
    depths: tuple[float, float, float, float], shape: tuple[int, int] = (5, 7)
) -> dict[str, TTAPrediction]:
    levels = (5, 5, 3, 7)
    return {
        name: TTAPrediction(
            name,
            np.full(shape, depth, dtype=np.float32),
            np.linspace(0.1, 0.9, num=shape[0] * shape[1], dtype=np.float32).reshape(shape),
            level,
        )
        for name, depth, level in zip(TTA_NAMES, depths, levels, strict=True)
    }


def test_feature_names_and_function_signature_are_frozen_and_gt_free() -> None:
    assert FEATURE_NAMES == (
        "raw_risk",
        "raw_percentile",
        "tta_log_std",
        "rgb_grad",
        "depth_log_grad",
        "log_depth",
    )
    assert tuple(inspect.signature(build_pixel_features).parameters) == (
        "rgb_uint8",
        "predictions",
        "raw_direction",
        "valid_mask",
    )


def test_tta_log_std_matches_population_standard_deviation_by_hand() -> None:
    predictions = _predictions((1.0, 1.0, 2.0, 2.0))
    features = build_pixel_features(
        np.zeros((5, 7, 3), dtype=np.uint8),
        predictions,
        1,
        np.ones((5, 7), dtype=bool),
    )

    expected = np.std(np.log(np.array([1.0, 1.0, 2.0, 2.0])), ddof=0)
    np.testing.assert_allclose(features[..., 2], expected, rtol=1e-6)


def test_constant_rgb_and_depth_have_zero_normalized_gradients() -> None:
    features = build_pixel_features(
        np.full((5, 7, 3), 100, dtype=np.uint8),
        _predictions((2.0, 2.0, 2.0, 2.0)),
        1,
        np.ones((5, 7), dtype=bool),
    )

    np.testing.assert_array_equal(features[..., 3], 0.0)
    np.testing.assert_array_equal(features[..., 4], 0.0)
    assert np.isfinite(features).all()


def test_depth_vertical_step_is_nonzero_only_near_the_boundary() -> None:
    predictions = _predictions((1.0, 1.0, 1.0, 1.0), shape=(7, 9))
    stepped = np.ones((7, 9), dtype=np.float32)
    stepped[:, 5:] = 2.0
    base = predictions["base_l5"]
    predictions["base_l5"] = TTAPrediction(
        base.name, stepped, base.raw_confidence, base.resolution_level
    )

    features = build_pixel_features(
        np.zeros((7, 9, 3), dtype=np.uint8),
        predictions,
        1,
        np.ones((7, 9), dtype=bool),
    )

    gradient = features[..., 4]
    assert np.all(gradient[:, :3] == 0)
    assert np.all(gradient[:, 7:] == 0)
    assert np.any(gradient[:, 3:7] > 0)


def test_invalid_pixels_are_nan_across_all_six_float32_features() -> None:
    valid = np.ones((5, 7), dtype=bool)
    valid[1, 2] = False

    features = build_pixel_features(
        np.zeros((5, 7, 3), dtype=np.uint8),
        _predictions((1.0, 1.1, 0.9, 1.2)),
        -1,
        valid,
    )

    assert features.shape == (5, 7, 6)
    assert features.dtype == np.float32
    assert np.isnan(features[1, 2]).all()
    assert np.isfinite(features[valid]).all()
    np.testing.assert_allclose(
        features[..., 0][valid],
        -_predictions((1.0, 1.1, 0.9, 1.2))["base_l5"].raw_confidence[valid],
    )


def test_normalized_sobel_is_bitwise_stable_across_buffer_alignments() -> None:
    source = np.random.default_rng(7).normal(size=(480, 640)).astype(np.float32)
    valid = np.ones(source.shape, dtype=np.bool_)
    outputs = []
    for offset in range(16):
        backing = np.empty(source.size + offset + 32, dtype=np.float32)
        aligned_differently = backing[offset : offset + source.size].reshape(source.shape)
        aligned_differently[:] = source
        outputs.append(_normalized_sobel(aligned_differently, valid))

    for output in outputs[1:]:
        np.testing.assert_array_equal(output, outputs[0])
