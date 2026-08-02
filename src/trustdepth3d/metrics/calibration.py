from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CalibrationMetrics:
    ece: float
    brier: float
    bins: list[dict[str, float]]


def _is_real_numeric_or_bool(dtype: np.dtype[object]) -> bool:
    return np.issubdtype(dtype, np.bool_) or (
        np.issubdtype(dtype, np.number) and not np.issubdtype(dtype, np.complexfloating)
    )


def _validated_probability_inputs(
    y_true: np.ndarray, p_bad: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(y_true, np.ndarray) or not isinstance(p_bad, np.ndarray):
        raise TypeError("y_true and p_bad must be NumPy arrays")
    if y_true.ndim != 1 or p_bad.ndim != 1:
        raise ValueError("y_true and p_bad must be one-dimensional")
    if y_true.shape != p_bad.shape or y_true.size == 0:
        raise ValueError("y_true and p_bad must have equal nonzero length")
    if not _is_real_numeric_or_bool(y_true.dtype):
        raise TypeError("labels must be real numeric or boolean")
    if not _is_real_numeric_or_bool(p_bad.dtype):
        raise TypeError("probabilities must be real numeric or boolean")
    if not np.isfinite(y_true).all() or not np.isfinite(p_bad).all():
        raise ValueError("labels and probabilities must be finite")
    if not np.all((y_true == 0) | (y_true == 1)):
        raise ValueError("labels must be boolean or numeric exact {0, 1}")

    labels = y_true.astype(np.float64, copy=False)
    probabilities = p_bad.astype(np.float64, copy=False)
    if not np.all((probabilities >= 0.0) & (probabilities <= 1.0)):
        raise ValueError("probabilities outside [0, 1]")
    return labels, probabilities


def _validated_n_bins(n_bins: int) -> int:
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)):
        raise TypeError("n_bins must be a positive integer")
    if n_bins <= 0:
        raise ValueError("n_bins must be a positive integer")
    return int(n_bins)


def brier_score(y_true: np.ndarray, p_bad: np.ndarray) -> float:
    """Return the float64 Brier score for finite binary labels and bad-depth probabilities."""
    labels, probabilities = _validated_probability_inputs(y_true, p_bad)
    return float(np.mean((probabilities - labels) ** 2, dtype=np.float64))


def expected_calibration_error(
    y_true: np.ndarray,
    p_bad: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, list[dict[str, float]]]:
    """Compute equal-frequency ECE and ascending probability-bin summaries."""
    requested_bins = _validated_n_bins(n_bins)
    labels, probabilities = _validated_probability_inputs(y_true, p_bad)
    sorted_indices = np.argsort(probabilities, kind="stable")
    partitions = np.array_split(sorted_indices, min(requested_bins, probabilities.size))
    summaries: list[dict[str, float]] = []
    ece = np.float64(0.0)
    total = np.float64(probabilities.size)
    for indices in partitions:
        bin_probabilities = probabilities[indices]
        bin_labels = labels[indices]
        count = int(indices.size)
        lower_probability = float(bin_probabilities[0])
        upper_probability = float(bin_probabilities[-1])
        mean_probability = min(
            max(float(np.mean(bin_probabilities, dtype=np.float64)), lower_probability),
            upper_probability,
        )
        fraction_positive = float(np.mean(bin_labels, dtype=np.float64))
        summaries.append(
            {
                "mean_probability": mean_probability,
                "fraction_positive": fraction_positive,
                "count": count,  # type: ignore[dict-item]
                "lower_probability": lower_probability,
                "upper_probability": upper_probability,
            }
        )
        ece += np.float64(count) / total * abs(mean_probability - fraction_positive)
    return float(ece), summaries


def compute_calibration_metrics(
    y_true: np.ndarray,
    p_bad: np.ndarray,
    n_bins: int = 15,
) -> CalibrationMetrics:
    """Compute the frozen Brier, 15-bin equal-frequency ECE calibration summary."""
    ece, bins = expected_calibration_error(y_true, p_bad, n_bins=n_bins)
    return CalibrationMetrics(ece=ece, brier=brier_score(y_true, p_bad), bins=bins)
