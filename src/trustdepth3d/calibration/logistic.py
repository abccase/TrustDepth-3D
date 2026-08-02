from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class CalibratedRiskModel:
    """Frozen feature order, fitted probability pipeline, and training provenance."""

    feature_names: tuple[str, ...]
    pipeline: Pipeline
    training_sha256: str
    config_sha256: str
    upstream_sha: str
    created_at: str
    sklearn_version: str

    def predict_bad_probability(
        self,
        features: np.ndarray,
        *,
        feature_names: tuple[str, ...] | None = None,
    ) -> np.ndarray:
        names = self.feature_names if feature_names is None else tuple(feature_names)
        if names != self.feature_names:
            raise ValueError(
                f"expected feature order {self.feature_names!r}; received {names!r}"
            )
        matrix = np.asarray(features)
        if (
            matrix.ndim != 2
            or matrix.shape[1] != len(self.feature_names)
            or matrix.shape[0] == 0
            or not np.issubdtype(matrix.dtype, np.number)
            or not np.isfinite(matrix).all()
        ):
            raise ValueError(
                f"features must be a non-empty finite matrix with {len(self.feature_names)} columns"
            )
        probabilities = np.asarray(self.pipeline.predict_proba(matrix)[:, 1], dtype=np.float64)
        if probabilities.shape != (matrix.shape[0],) or not np.isfinite(probabilities).all():
            raise ValueError("classifier returned invalid bad-depth probabilities")
        if np.any((probabilities < 0.0) | (probabilities > 1.0)):
            raise ValueError("classifier probabilities must be in [0, 1]")
        return probabilities


def fit_calibrated_logistic(
    features: np.ndarray,
    labels: np.ndarray,
    sample_weight: np.ndarray,
    *,
    feature_names: tuple[str, ...],
    training_sha256: str,
    config_sha256: str,
    upstream_sha: str,
    created_at: str,
) -> CalibratedRiskModel:
    """Fit the preregistered weighted StandardScaler + logistic pipeline."""
    matrix = np.asarray(features)
    targets = np.asarray(labels)
    weights = np.asarray(sample_weight)
    names = tuple(feature_names)
    if (
        matrix.ndim != 2
        or matrix.shape[0] == 0
        or matrix.shape[1] != len(names)
        or not names
        or len(set(names)) != len(names)
        or not np.issubdtype(matrix.dtype, np.number)
        or not np.isfinite(matrix).all()
    ):
        raise ValueError("features and feature_names must define a finite non-empty matrix")
    if targets.shape != (matrix.shape[0],) or set(np.unique(targets)) != {False, True}:
        raise ValueError("training labels must align and contain both boolean classes")
    if (
        weights.shape != (matrix.shape[0],)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
    ):
        raise ValueError("sample weights must be aligned, finite, and strictly positive")
    if not all(isinstance(value, str) and value for value in (training_sha256, config_sha256, upstream_sha, created_at)):
        raise ValueError("training provenance values must be non-empty strings")
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=20260727,
                ),
            ),
        ]
    )
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always", ConvergenceWarning)
        pipeline.fit(matrix, targets.astype(np.bool_), classifier__sample_weight=weights)
    if any(issubclass(item.category, ConvergenceWarning) for item in captured):
        raise ValueError("logistic regression did not converge within max_iter=1000")
    return CalibratedRiskModel(
        feature_names=names,
        pipeline=pipeline,
        training_sha256=training_sha256,
        config_sha256=config_sha256,
        upstream_sha=upstream_sha,
        created_at=created_at,
        sklearn_version=sklearn.__version__,
    )
