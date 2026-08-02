from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pytest

from trustdepth3d.metrics.calibration import (
    brier_score,
    compute_calibration_metrics,
    expected_calibration_error,
)


def test_brier_score_is_zero_for_perfect_probabilities() -> None:
    """Replacing squared probability error with any nonzero result must fail this test."""
    assert brier_score(np.array([0, 1]), np.array([0.0, 1.0])) == 0.0


def test_brier_score_accepts_a_single_label_class() -> None:
    """Requiring both label classes would incorrectly reject valid calibration inputs."""
    assert brier_score(np.array([1, 1]), np.array([0.5, 0.5])) == 0.25


@pytest.mark.parametrize(
    "metric",
    [
        brier_score,
        lambda labels, probabilities: expected_calibration_error(labels, probabilities),
        lambda labels, probabilities: compute_calibration_metrics(labels, probabilities),
    ],
)
def test_probability_metrics_reject_out_of_range_probabilities(
    metric: Callable[[np.ndarray, np.ndarray], object],
) -> None:
    """Removing inclusive probability-range validation must fail every public metric path."""
    with pytest.raises(ValueError, match=r"^probabilities outside \[0, 1\]$"):
        metric(np.array([0, 1]), np.array([-0.1, 1.0]))
    with pytest.raises(ValueError, match=r"^probabilities outside \[0, 1\]$"):
        metric(np.array([0, 1]), np.array([0.0, 1.1]))


def test_probability_metrics_reject_complex_probabilities_without_cast_warnings() -> None:
    """Casting complex probabilities before rejection would silently discard invalid values."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(TypeError, match="probabilities must be real"):
            brier_score(np.array([0, 1]), np.array([0.0 + 0.0j, 1.0 + 0.1j]))
    assert caught == []


@pytest.mark.parametrize(
    "labels, probabilities",
    [
        (np.array([], dtype=int), np.array([], dtype=float)),
        (np.array([[0, 1]]), np.array([0.0, 1.0])),
        (np.array([0, 1]), np.array([0.0, np.nan])),
        (np.array([0, 2]), np.array([0.0, 1.0])),
    ],
)
def test_probability_metrics_reject_invalid_binary_vector_inputs(
    labels: np.ndarray, probabilities: np.ndarray
) -> None:
    """Dropping vector, finiteness, or exact-binary validation must fail this public boundary test."""
    with pytest.raises((TypeError, ValueError)):
        compute_calibration_metrics(labels, probabilities)


def test_metrics_do_not_mutate_numpy_inputs() -> None:
    """In-place sorting or casting of a caller's arrays would fail this immutability test."""
    labels = np.array([0, 1, 0, 1], dtype=np.int64)
    probabilities = np.array([0.8, 0.1, 0.6, 0.3], dtype=np.float64)
    labels_before = labels.copy()
    probabilities_before = probabilities.copy()

    compute_calibration_metrics(labels, probabilities, n_bins=2)

    np.testing.assert_array_equal(labels, labels_before)
    np.testing.assert_array_equal(probabilities, probabilities_before)


def test_equal_frequency_ece_has_fifteen_exact_two_sample_bins() -> None:
    """Equal-width binning or a wrong split count would fail this 30-to-15 partition test."""
    labels = np.resize(np.array([0, 1]), 30)
    probabilities = np.linspace(0.0, 1.0, 30)

    ece, bins = expected_calibration_error(labels, probabilities)

    assert isinstance(ece, float)
    assert len(bins) == 15
    assert [entry["count"] for entry in bins] == [2] * 15
    assert sum(entry["count"] for entry in bins) == 30
    assert [entry["mean_probability"] for entry in bins] == sorted(
        entry["mean_probability"] for entry in bins
    )
    assert all(set(entry) == {
        "mean_probability",
        "fraction_positive",
        "count",
        "lower_probability",
        "upper_probability",
    } for entry in bins)


def test_equal_frequency_ece_reduces_bin_count_for_fewer_samples() -> None:
    """Keeping empty requested bins instead of reducing to sample count would fail this test."""
    _, bins = expected_calibration_error(
        np.array([0, 1, 1]), np.array([0.2, 0.5, 0.9]), n_bins=15
    )

    assert len(bins) == 3
    assert [entry["count"] for entry in bins] == [1, 1, 1]


def test_equal_frequency_ece_matches_a_hand_calculation() -> None:
    """An unweighted or equal-width ECE implementation would fail this hand-derived result."""
    ece, bins = expected_calibration_error(
        np.array([0, 1, 0, 1]), np.array([0.1, 0.3, 0.6, 0.8]), n_bins=2
    )

    assert ece == pytest.approx(0.25)
    assert bins[0]["mean_probability"] == pytest.approx(0.2)
    assert bins[0]["fraction_positive"] == pytest.approx(0.5)
    assert bins[1]["mean_probability"] == pytest.approx(0.7)
    assert bins[1]["fraction_positive"] == pytest.approx(0.5)


def test_equal_frequency_ece_preserves_stable_order_for_probability_ties() -> None:
    """An unstable probability sort can move tied labels between reported equal-frequency bins."""
    _, bins = expected_calibration_error(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.5, 0.5, 0.5]), n_bins=2
    )

    assert bins[0]["mean_probability"] == pytest.approx(0.3)
    assert bins[0]["fraction_positive"] == 0.0
    assert bins[1]["mean_probability"] == 0.5
    assert bins[1]["fraction_positive"] == 1.0


def test_equal_frequency_bin_mean_stays_within_observed_bounds_for_ties() -> None:
    probabilities = np.full(10_001, 0.1, dtype=np.float64)
    labels = np.resize(np.array([0, 1]), probabilities.size)

    _, bins = expected_calibration_error(labels, probabilities, n_bins=1)

    assert bins[0]["lower_probability"] <= bins[0]["mean_probability"]
    assert bins[0]["mean_probability"] <= bins[0]["upper_probability"]


@pytest.mark.parametrize("n_bins", [0, -1])
def test_equal_frequency_ece_rejects_nonpositive_bin_counts(n_bins: int) -> None:
    """Accepting zero or negative bins would make the partition contract ill-defined."""
    with pytest.raises(ValueError, match="n_bins must be a positive integer"):
        expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0]), n_bins=n_bins)


@pytest.mark.parametrize("n_bins", [True, 1.0])
def test_equal_frequency_ece_rejects_boolean_or_noninteger_bin_counts(n_bins: object) -> None:
    """Treating booleans or floats as counts would violate the frozen integer-only interface."""
    with pytest.raises(TypeError, match="n_bins must be a positive integer"):
        expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0]), n_bins=n_bins)  # type: ignore[arg-type]


def test_compute_calibration_metrics_combines_the_public_metric_results() -> None:
    """Returning a different ECE partition or Brier computation would fail this integration test."""
    labels = np.array([0, 1, 0, 1])
    probabilities = np.array([0.1, 0.3, 0.6, 0.8])

    result = compute_calibration_metrics(labels, probabilities, n_bins=2)

    assert result.ece == pytest.approx(0.25)
    assert result.brier == pytest.approx(0.225)
    assert len(result.bins) == 2
