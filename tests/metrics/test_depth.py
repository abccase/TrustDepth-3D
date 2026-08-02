from __future__ import annotations

import math

import numpy as np
import pytest

from trustdepth3d.metrics.depth import compute_depth_metrics


def test_compute_depth_metrics_uses_hand_calculated_absrel_and_rmse() -> None:
    """A wrong denominator or non-float64 accumulation changes these hand values."""
    metrics = compute_depth_metrics(
        pred_m=np.array([1.0, 3.0]),
        gt_m=np.array([1.0, 2.0]),
        valid_mask=np.array([True, True]),
    )

    assert metrics.abs_rel == pytest.approx(0.25)
    assert metrics.rmse_m == pytest.approx(math.sqrt(0.5))
    assert metrics.delta1 == pytest.approx(0.5)
    assert metrics.valid_pixels == 2


def test_compute_depth_metrics_treats_delta1_ratio_boundary_as_incorrect() -> None:
    """Changing the strict < 1.25 protocol boundary must fail this test."""
    metrics = compute_depth_metrics(
        pred_m=np.array([1.25]), gt_m=np.array([1.0]), valid_mask=np.array([True])
    )

    assert metrics.delta1 == 0.0


def test_compute_depth_metrics_rejects_empty_retained_population_exactly() -> None:
    """Removing the no-data guard must fail with its public error contract."""
    with pytest.raises(ValueError, match="^no valid depth pixels$"):
        compute_depth_metrics(
            pred_m=np.array([np.nan, -1.0]),
            gt_m=np.array([1.0, 0.0]),
            valid_mask=np.array([True, True]),
        )


def test_compute_depth_metrics_validates_shapes_boolean_mask_and_does_not_mutate_inputs() -> None:
    """Accepting mismatches/non-boolean masks or mutating source arrays is a protocol bug."""
    pred = np.array([1.0, np.nan])
    gt = np.array([1.0, 2.0])
    mask = np.array([True, True])
    before = (pred.copy(), gt.copy(), mask.copy())

    metrics = compute_depth_metrics(pred, gt, mask)

    assert metrics.valid_pixels == 1
    np.testing.assert_array_equal(pred, before[0])
    np.testing.assert_array_equal(gt, before[1])
    np.testing.assert_array_equal(mask, before[2])
    with pytest.raises(ValueError, match="identical shapes"):
        compute_depth_metrics(np.ones(2), np.ones(3), np.ones(2, dtype=bool))
    with pytest.raises(ValueError, match="boolean"):
        compute_depth_metrics(np.ones(2), np.ones(2), np.ones(2, dtype=np.uint8))
