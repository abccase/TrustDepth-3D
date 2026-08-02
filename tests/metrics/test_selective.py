from __future__ import annotations

import numpy as np
import pytest

from trustdepth3d.metrics.selective import SelectiveMetrics, _downsample_curve, risk_coverage_curve


def test_perfect_risk_ordering_retains_low_error_prefixes() -> None:
    """Reversing the risk order would retain costly pixels first."""
    metrics = risk_coverage_curve(
        np.array([0.0, 0.0, 1.0, 1.0]), np.array([0.1, 0.2, 0.8, 0.9])
    )

    assert metrics.coverage.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert metrics.retained_risk.tolist() == pytest.approx([0.0, 0.0, 1.0 / 3.0, 0.5])
    assert np.all(np.diff(metrics.retained_risk) >= 0.0)


def test_oracle_scores_have_zero_ause() -> None:
    """Subtracting the oracle from itself must not create selective regret."""
    errors = np.array([0.4, 0.1, 0.3, 0.2])

    metrics = risk_coverage_curve(errors, errors)

    assert metrics.ause == pytest.approx(0.0, abs=1e-14)
    assert metrics.aurc == pytest.approx(np.trapezoid(metrics.oracle_risk, metrics.coverage))


def test_equal_risk_scores_preserve_input_order_deterministically() -> None:
    """Replacing stable sorting would make tied score curves non-reproducible."""
    errors = np.array([0.7, 0.1, 0.5])
    scores = np.array([1.0, 1.0, 1.0])

    first = risk_coverage_curve(errors, scores)
    second = risk_coverage_curve(errors, scores)

    assert first.retained_risk.tolist() == pytest.approx([0.7, 0.4, 13.0 / 30.0])
    assert first.coverage.tobytes() == second.coverage.tobytes()
    assert first.retained_risk.tobytes() == second.retained_risk.tobytes()
    assert first.oracle_risk.tobytes() == second.oracle_risk.tobytes()


@pytest.mark.parametrize(
    ("errors", "scores", "exception"),
    [
        (np.array([0.0]), np.array([0.0, 1.0]), ValueError),
        (np.array([]), np.array([]), ValueError),
        (np.array([np.nan]), np.array([0.0]), ValueError),
        (np.array([-0.1]), np.array([0.0]), ValueError),
        (np.array([1 + 0j]), np.array([0.0]), TypeError),
        (np.array([True]), np.array([0.0]), TypeError),
    ],
)
def test_curve_rejects_invalid_scientific_vectors(
    errors: np.ndarray, scores: np.ndarray, exception: type[Exception]
) -> None:
    """Accepting malformed errors or scores would silently corrupt AURC."""
    with pytest.raises(exception):
        risk_coverage_curve(errors, scores)


def test_curve_does_not_mutate_input_arrays() -> None:
    """In-place sorting would corrupt pooled audit samples reused by baselines."""
    errors = np.array([0.2, 0.1])
    scores = np.array([0.9, 0.1])
    before_errors = errors.copy()
    before_scores = scores.copy()

    risk_coverage_curve(errors, scores)

    assert np.array_equal(errors, before_errors)
    assert np.array_equal(scores, before_scores)


def test_downsample_curve_is_deterministic_and_keeps_both_protocol_endpoints() -> None:
    """Dropping either endpoint would misrepresent full retention or minimum coverage."""
    coverage = np.arange(1, 1003, dtype=np.float64) / 1002.0
    risk = np.arange(1002, dtype=np.float64)
    metrics = SelectiveMetrics(0.0, 0.0, coverage, risk, risk)

    first_coverage, first_risk = _downsample_curve(metrics)
    second_coverage, second_risk = _downsample_curve(metrics)

    assert len(first_coverage) == len(first_risk) == 1001
    assert (first_coverage[0], first_coverage[-1]) == (coverage[0], coverage[-1])
    assert (first_risk[0], first_risk[-1]) == (risk[0], risk[-1])
    assert first_coverage.tobytes() == second_coverage.tobytes()
    assert first_risk.tobytes() == second_risk.tobytes()
