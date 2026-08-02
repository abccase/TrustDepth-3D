from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


def _feature_column(features: pd.DataFrame, name: str) -> np.ndarray:
    if not isinstance(features, pd.DataFrame) or features.empty or name not in features:
        raise ValueError(f"features must contain a non-empty {name!r} column")
    values = features[name].to_numpy(dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"feature {name!r} must be finite")
    return values


@dataclass(frozen=True)
class IsotonicRiskModel:
    name: str
    feature_name: str
    regressor: IsotonicRegression
    training_sha256: str

    def predict_bad_probability(self, features: pd.DataFrame) -> np.ndarray:
        values = _feature_column(features, self.feature_name)
        probabilities = np.asarray(self.regressor.predict(values), dtype=np.float64)
        if probabilities.shape != values.shape or not np.isfinite(probabilities).all():
            raise ValueError("isotonic model returned invalid probabilities")
        return np.clip(probabilities, 0.0, 1.0)


def fit_isotonic_risk(
    raw_risk: np.ndarray,
    labels: np.ndarray,
    sample_weight: np.ndarray,
    *,
    training_sha256: str,
) -> IsotonicRiskModel:
    values = np.asarray(raw_risk, dtype=np.float64)
    targets = np.asarray(labels)
    weights = np.asarray(sample_weight, dtype=np.float64)
    if (
        values.ndim != 1
        or values.size == 0
        or not np.isfinite(values).all()
        or targets.shape != values.shape
        or set(np.unique(targets)) != {False, True}
        or weights.shape != values.shape
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError("isotonic training arrays must be finite, aligned, weighted, and two-class")
    if not isinstance(training_sha256, str) or not training_sha256:
        raise ValueError("training_sha256 must be a non-empty string")
    regressor = IsotonicRegression(increasing=True, out_of_bounds="clip")
    regressor.fit(values, targets.astype(np.bool_), sample_weight=weights)
    return IsotonicRiskModel("isotonic-raw", "raw_risk", regressor, training_sha256)


@dataclass(frozen=True)
class EmpiricalCDFScorer:
    name: str
    feature_name: str
    sorted_training_values: np.ndarray
    training_sha256: str

    @classmethod
    def fit(
        cls,
        name: str,
        feature_name: str,
        training_values: np.ndarray,
        *,
        training_sha256: str,
    ) -> EmpiricalCDFScorer:
        values = np.asarray(training_values, dtype=np.float64)
        if (
            name not in {"raw-confidence", "tta-only"}
            or feature_name not in {"raw_risk", "tta_log_std"}
            or values.ndim != 1
            or values.size == 0
            or not np.isfinite(values).all()
            or not isinstance(training_sha256, str)
            or not training_sha256
        ):
            raise ValueError("invalid empirical CDF training contract")
        frozen = np.sort(values, kind="stable")
        frozen.setflags(write=False)
        return cls(name, feature_name, frozen, training_sha256)

    def predict_bad_probability(self, features: pd.DataFrame) -> np.ndarray:
        values = _feature_column(features, self.feature_name)
        ranks = np.searchsorted(self.sorted_training_values, values, side="right")
        return np.asarray(ranks / self.sorted_training_values.size, dtype=np.float64)
