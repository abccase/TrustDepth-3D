from __future__ import annotations

import numpy as np
import pytest

from trustdepth3d.calibration.logistic import fit_calibrated_logistic
from trustdepth3d.features.pixel_features import FEATURE_NAMES


def _training_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    negative = np.linspace(-2.0, -0.2, 20, dtype=np.float32)
    positive = np.linspace(0.2, 2.0, 20, dtype=np.float32)
    signal = np.concatenate((negative, positive))
    features = np.column_stack([signal + index / 100 for index in range(6)]).astype(np.float32)
    labels = np.concatenate((np.zeros(20, dtype=np.bool_), np.ones(20, dtype=np.bool_)))
    return features, labels, np.ones(40, dtype=np.float64)


def test_calibrated_risk_probability_has_frozen_shape_and_range() -> None:
    features, labels, weights = _training_data()
    model = fit_calibrated_logistic(
        features,
        labels,
        weights,
        feature_names=FEATURE_NAMES,
        training_sha256="a" * 64,
        config_sha256="b" * 64,
        upstream_sha="c" * 40,
        created_at="2026-08-01T00:00:00+00:00",
    )

    probabilities = model.predict_bad_probability(features[:10])

    assert probabilities.shape == (10,)
    assert probabilities.dtype == np.float64
    assert np.all((0.0 <= probabilities) & (probabilities <= 1.0))
    assert model.pipeline.named_steps["classifier"].get_params() == {
        **model.pipeline.named_steps["classifier"].get_params(),
        "C": 1.0,
        "class_weight": None,
        "max_iter": 1000,
        "penalty": "l2",
        "random_state": 20260727,
        "solver": "lbfgs",
    }


def test_calibrated_risk_rejects_wrong_feature_order_with_expected_names() -> None:
    features, labels, weights = _training_data()
    model = fit_calibrated_logistic(
        features,
        labels,
        weights,
        feature_names=FEATURE_NAMES,
        training_sha256="a" * 64,
        config_sha256="b" * 64,
        upstream_sha="c" * 40,
        created_at="2026-08-01T00:00:00+00:00",
    )
    wrong_order = (*FEATURE_NAMES[1:], FEATURE_NAMES[0])

    with pytest.raises(ValueError, match="expected feature order") as error:
        model.predict_bad_probability(features, feature_names=wrong_order)

    assert repr(FEATURE_NAMES) in str(error.value)


def test_classifier_sample_weight_changes_fitted_probability() -> None:
    features, labels, weights = _training_data()
    balanced = fit_calibrated_logistic(
        features,
        labels,
        weights,
        feature_names=FEATURE_NAMES,
        training_sha256="a" * 64,
        config_sha256="b" * 64,
        upstream_sha="c" * 40,
        created_at="2026-08-01T00:00:00+00:00",
    )
    positive_heavy = weights.copy()
    positive_heavy[labels] = 20.0
    weighted = fit_calibrated_logistic(
        features,
        labels,
        positive_heavy,
        feature_names=FEATURE_NAMES,
        training_sha256="a" * 64,
        config_sha256="b" * 64,
        upstream_sha="c" * 40,
        created_at="2026-08-01T00:00:00+00:00",
    )

    zero = np.zeros((1, 6), dtype=np.float32)
    assert weighted.predict_bad_probability(zero)[0] > balanced.predict_bad_probability(zero)[0]
