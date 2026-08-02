from __future__ import annotations

import numpy as np
import pytest

from trustdepth3d.metrics.pointcloud import PointCloudMetrics, pointcloud_metrics


def test_identical_nonempty_clouds_have_perfect_metrics() -> None:
    points = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])

    metrics = pointcloud_metrics(points, points.copy(), threshold_m=0.05)

    assert metrics == PointCloudMetrics(1.0, 1.0, 1.0, 2, 2, 0.05)


def test_clouds_separated_by_one_metre_have_zero_metrics() -> None:
    predicted = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    reference = predicted + np.array([1.0, 0.0, 0.0])

    metrics = pointcloud_metrics(predicted, reference, threshold_m=0.05)

    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.fscore == 0.0


def test_predicted_subset_has_perfect_precision_and_lower_recall() -> None:
    predicted = np.array([[0.0, 0.0, 0.0]])
    reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    metrics = pointcloud_metrics(predicted, reference, threshold_m=0.05)

    assert metrics.precision == 1.0
    assert metrics.recall == 0.5
    assert metrics.fscore == pytest.approx(2.0 / 3.0)
    assert metrics.predicted_points == 1
    assert metrics.reference_points == 2


@pytest.mark.parametrize(
    ("predicted", "reference"),
    [
        (np.empty((0, 3)), np.ones((1, 3))),
        (np.ones((1, 3)), np.empty((0, 3))),
    ],
)
def test_empty_point_cloud_is_rejected(
    predicted: np.ndarray, reference: np.ndarray
) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        pointcloud_metrics(predicted, reference, threshold_m=0.05)


@pytest.mark.parametrize("threshold", [0.0, -0.1, np.nan, np.inf])
def test_invalid_threshold_is_rejected(threshold: float) -> None:
    with pytest.raises(ValueError, match="threshold"):
        pointcloud_metrics(np.zeros((1, 3)), np.zeros((1, 3)), threshold)
