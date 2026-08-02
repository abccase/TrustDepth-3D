from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from trustdepth3d.calibration.isotonic import (
    EmpiricalCDFScorer,
    IsotonicRiskModel,
    fit_isotonic_risk,
)
from trustdepth3d.calibration.logistic import fit_calibrated_logistic
from trustdepth3d.features.pixel_features import FEATURE_NAMES
from trustdepth3d.pipelines.build_table import FEATURE_TABLE_COLUMNS
from trustdepth3d.pipelines.evaluate import (
    EXPECTED_METHOD_NAMES,
    build_scorer_registry,
    strict_scorer_registry,
)
from trustdepth3d.pipelines.fit import fit_isotonic_table, sha256_file


def test_isotonic_is_monotonic_and_clips_outside_training_range() -> None:
    model = fit_isotonic_risk(
        np.array([0.0, 1.0, 2.0, 3.0]),
        np.array([False, False, True, True]),
        np.ones(4),
        training_sha256="a" * 64,
    )

    values = pd.DataFrame({"raw_risk": [-10.0, 0.0, 0.5, 2.5, 3.0, 10.0]})
    probabilities = model.predict_bad_probability(values)

    assert np.all(np.diff(probabilities) >= 0)
    assert probabilities[0] == probabilities[1]
    assert probabilities[-1] == probabilities[-2]
    assert np.all((0.0 <= probabilities) & (probabilities <= 1.0))


def test_empirical_cdf_uses_frozen_training_values_and_clips_to_unit_interval() -> None:
    scorer = EmpiricalCDFScorer.fit(
        "raw-confidence",
        "raw_risk",
        np.array([1.0, 2.0, 2.0, 4.0]),
        training_sha256="a" * 64,
    )

    probabilities = scorer.predict_bad_probability(
        pd.DataFrame({"raw_risk": [-1.0, 1.0, 2.0, 5.0]})
    )

    np.testing.assert_array_equal(probabilities, [0.0, 0.25, 0.75, 1.0])


def test_exact_five_method_registry_has_unified_probability_interface() -> None:
    rows = 20
    signal = np.linspace(-2, 2, rows, dtype=np.float32)
    frame = pd.DataFrame(
        {name: signal + index / 10 for index, name in enumerate(FEATURE_NAMES)}
    )
    frame["raw_percentile"] = np.linspace(0.0, 1.0, rows, dtype=np.float32)
    labels = signal > 0
    weights = np.ones(rows)
    proposed = fit_calibrated_logistic(
        frame.loc[:, FEATURE_NAMES].to_numpy(),
        labels,
        weights,
        feature_names=FEATURE_NAMES,
        training_sha256="a" * 64,
        config_sha256="b" * 64,
        upstream_sha="c" * 40,
        created_at="2026-08-01T00:00:00+00:00",
    )
    isotonic = fit_isotonic_risk(
        signal, labels, weights, training_sha256="a" * 64
    )
    raw_cdf = EmpiricalCDFScorer.fit(
        "raw-confidence", "raw_risk", signal, training_sha256="a" * 64
    )
    tta_cdf = EmpiricalCDFScorer.fit(
        "tta-only", "tta_log_std", frame["tta_log_std"], training_sha256="a" * 64
    )

    registry = build_scorer_registry(proposed, isotonic, raw_cdf, tta_cdf)

    assert tuple(registry) == EXPECTED_METHOD_NAMES
    for scorer in registry.values():
        probabilities = scorer.predict_bad_probability(frame)
        assert probabilities.shape == (rows,)
        assert np.all((0.0 <= probabilities) & (probabilities <= 1.0))
    with pytest.raises(ValueError, match="duplicate scorer name"):
        strict_scorer_registry([raw_cdf, raw_cdf])


def _train_table() -> pd.DataFrame:
    rows = 40
    signal = np.linspace(-2, 2, rows, dtype=np.float32)
    return pd.DataFrame(
        {
            "sequence": pd.array(["sequence"] * rows, dtype="string"),
            "split": pd.array(["train"] * rows, dtype="string"),
            "timestamp_s": np.arange(rows, dtype=np.float64),
            "pixel_y": np.arange(rows, dtype=np.int32),
            "pixel_x": np.zeros(rows, dtype=np.int32),
            **{name: (signal + i / 100).astype(np.float32) for i, name in enumerate(FEATURE_NAMES)},
            "bad_label": signal > 0,
            "sample_weight": np.ones(rows, dtype=np.float64),
        },
        columns=FEATURE_TABLE_COLUMNS,
    )


def test_fit_isotonic_table_saves_three_train_provenance_models(tmp_path: Path) -> None:
    table_path = tmp_path / "train.parquet"
    _train_table().to_parquet(table_path, index=False)
    isotonic_path = tmp_path / "isotonic-raw.joblib"

    result = fit_isotonic_table(table_path, isotonic_path)

    assert result == {
        "rows": 40,
        "training_sha256": sha256_file(table_path),
        "outputs": {
            "isotonic-raw": str(isotonic_path),
            "raw-confidence": str(tmp_path / "raw-cdf.joblib"),
            "tta-only": str(tmp_path / "tta-cdf.joblib"),
        },
        "test_split_used": False,
    }
    for filename in ("isotonic-raw.joblib", "raw-cdf.joblib", "tta-cdf.joblib"):
        model = joblib.load(tmp_path / filename)
        assert model.training_sha256 == sha256_file(table_path)
    assert isinstance(joblib.load(isotonic_path), IsotonicRiskModel)
