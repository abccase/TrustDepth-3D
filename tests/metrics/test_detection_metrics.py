from pathlib import Path

import numpy as np
import pytest

from trustdepth3d.metrics import detection
from trustdepth3d.metrics.detection import (
    audit_detection_index,
    compute_detection_metrics,
    percentile_rank,
)


def test_compute_detection_metrics_reports_perfect_and_reversed_rankings() -> None:
    """The frozen bad-depth detector metrics must retain their exact synthetic meaning."""
    labels = np.array([0, 0, 1, 1])

    perfect = compute_detection_metrics(labels, np.array([0.1, 0.2, 0.8, 0.9]))
    reversed_metrics = compute_detection_metrics(labels, np.array([0.9, 0.8, 0.2, 0.1]))

    assert perfect.auroc == 1.0
    assert perfect.auprc == 1.0
    assert perfect.prevalence == 0.5
    assert perfect.pixels == 4
    assert reversed_metrics.auroc == 0.0


def test_compute_detection_metrics_rejects_a_single_class_exactly() -> None:
    """A single-class frame is not an AUROC=0.5 result."""
    with pytest.raises(ValueError, match="^both classes required$"):
        compute_detection_metrics(np.array([False, False]), np.array([0.1, 0.9]))


@pytest.mark.parametrize(
    ("labels", "scores", "error"),
    [
        (np.array([[0, 1]]), np.array([0.1, 0.9]), ValueError),
        (np.array([0, 1]), np.array([[0.1, 0.9]]), ValueError),
        (np.array([0, 1]), np.array([0.1]), ValueError),
        (np.array([], dtype=bool), np.array([], dtype=float), ValueError),
        (np.array([0, 2]), np.array([0.1, 0.9]), ValueError),
        (np.array([0.0, np.nan]), np.array([0.1, 0.9]), ValueError),
        (np.array([0, 1]), np.array([0.1, np.inf]), ValueError),
        (np.array([0 + 0j, 1 + 0j]), np.array([0.1, 0.9]), TypeError),
        (np.array([0, 1]), np.array([0.1 + 0j, 0.9 + 0j]), TypeError),
    ],
)
def test_compute_detection_metrics_rejects_malformed_inputs(
    labels: np.ndarray, scores: np.ndarray, error: type[Exception]
) -> None:
    """Shape, finiteness, and binary-label checks protect sklearn's metric boundary."""
    with pytest.raises(error):
        compute_detection_metrics(labels, scores)


def test_compute_detection_metrics_does_not_mutate_its_inputs() -> None:
    """Metric computation cannot overwrite cache-derived labels or upstream scores."""
    labels = np.array([False, False, True, True])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    before_labels, before_scores = labels.copy(), scores.copy()

    compute_detection_metrics(labels, scores)

    np.testing.assert_array_equal(labels, before_labels)
    np.testing.assert_array_equal(scores, before_scores)


def test_percentile_rank_uses_average_ties_and_nan_outside_valid_mask() -> None:
    """The image-internal baseline ranks valid raw scores only."""
    values = np.array([[5.0, 1.0, np.nan, 5.0]])
    valid_mask = np.array([[True, True, False, True]])

    actual = percentile_rank(values, valid_mask)

    np.testing.assert_allclose(actual[valid_mask], np.array([5 / 6, 1 / 3, 5 / 6]))
    assert actual.dtype == np.float64
    assert np.isnan(actual[0, 2])


def test_percentile_rank_calls_rankdata_with_only_finite_valid_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid NaN/Inf values must never reach scipy's rank implementation."""
    seen: dict[str, object] = {}

    def fake_rankdata(values: np.ndarray, method: str) -> np.ndarray:
        seen["values"] = values.copy()
        seen["method"] = method
        return np.array([2.0, 1.0])

    monkeypatch.setattr(detection.stats, "rankdata", fake_rankdata)
    actual = percentile_rank(
        np.array([[4.0, np.nan], [np.inf, 2.0]]),
        np.array([[True, False], [False, True]]),
    )

    np.testing.assert_array_equal(seen["values"], np.array([4.0, 2.0]))
    assert seen["method"] == "average"
    np.testing.assert_allclose(actual[[0, 1], [0, 1]], np.array([1.0, 0.5]))


@pytest.mark.parametrize(
    ("values", "valid_mask", "error"),
    [
        (np.ones((1, 2)), np.ones((2,), dtype=bool), ValueError),
        (np.ones((1, 2)), np.ones((1, 2), dtype=np.uint8), TypeError),
        (np.array([[np.nan, 1.0]]), np.array([[True, True]]), ValueError),
        (np.array([[1.0 + 0j, 2.0 + 0j]]), np.array([[True, True]]), TypeError),
        (np.ones((1, 2)), np.zeros((1, 2), dtype=bool), ValueError),
    ],
)
def test_percentile_rank_rejects_invalid_inputs(
    values: np.ndarray, valid_mask: np.ndarray, error: type[Exception]
) -> None:
    """Only a non-empty bool valid region with finite raw scores is rankable."""
    with pytest.raises(error):
        percentile_rank(values, valid_mask)


def test_percentile_rank_does_not_mutate_inputs() -> None:
    """Ranking is a pure transform over the supplied raw scores and mask."""
    values = np.array([3.0, 1.0, np.nan])
    valid_mask = np.array([True, True, False])
    before_values, before_mask = values.copy(), valid_mask.copy()

    percentile_rank(values, valid_mask)

    np.testing.assert_equal(values, before_values)
    np.testing.assert_array_equal(valid_mask, before_mask)


@pytest.mark.parametrize("stale_target", ("output", "figure"))
def test_audit_detection_direct_call_rejects_existing_destinations_before_index_read(
    tmp_path: Path, stale_target: str
) -> None:
    """Direct callers cannot overwrite an old result or figure while handling a bad index."""
    output = tmp_path / "detection.json"
    figure = tmp_path / "detection.png"
    target = output if stale_target == "output" else figure
    target.write_bytes(b"stale")

    with pytest.raises(ValueError, match=f"{stale_target} path must be fresh"):
        audit_detection_index(
            tmp_path / "missing-index.jsonl",
            tmp_path / "cache",
            "sha",
            "repo",
            5,
            "float16",
            output,
            figure,
            "debug",
            0.3,
            8.0,
            0.2,
        )
    assert target.read_bytes() == b"stale"


def test_audit_detection_direct_call_rejects_output_figure_alias_before_index_read(
    tmp_path: Path,
) -> None:
    """One path cannot truthfully represent both a JSON audit and a PNG figure."""
    alias = tmp_path / "same-artifact"

    with pytest.raises(ValueError, match="output and figure paths must differ"):
        audit_detection_index(
            tmp_path / "missing-index.jsonl",
            tmp_path / "cache",
            "sha",
            "repo",
            5,
            "float16",
            alias,
            alias,
            "debug",
            0.3,
            8.0,
            0.2,
        )
