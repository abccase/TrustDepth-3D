from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class RiskDirection:
    multiplier: int
    spearman_rho: float
    p_value: float
    samples: int
    weak_direction: bool


def infer_risk_direction(
    raw_scores: np.ndarray,
    log_errors: np.ndarray,
    split_name: str,
) -> RiskDirection:
    """Infer score orientation from finite train-only observations."""
    if split_name != "train":
        raise ValueError("risk direction may only be inferred from train split")
    if not isinstance(raw_scores, np.ndarray) or not isinstance(log_errors, np.ndarray):
        raise TypeError("raw_scores and log_errors must be NumPy arrays")
    if raw_scores.ndim != 1 or log_errors.ndim != 1:
        raise ValueError("raw_scores and log_errors must be one-dimensional")
    if raw_scores.shape != log_errors.shape or raw_scores.size == 0:
        raise ValueError("raw_scores and log_errors must have equal nonzero length")
    if not np.isfinite(raw_scores).all() or not np.isfinite(log_errors).all():
        raise ValueError("raw_scores and log_errors must be finite")
    if np.all(raw_scores == raw_scores[0]) or np.all(log_errors == log_errors[0]):
        raise ValueError("Spearman correlation is undefined for constant input")
    rho, p_value = stats.spearmanr(raw_scores, log_errors)
    if not np.isfinite(rho) or not np.isfinite(p_value):
        raise ValueError("Spearman correlation must be finite")
    weak_direction = abs(float(rho)) < 0.02
    multiplier = 1 if weak_direction or rho > 0 else -1
    return RiskDirection(multiplier, float(rho), float(p_value), int(raw_scores.size), weak_direction)
