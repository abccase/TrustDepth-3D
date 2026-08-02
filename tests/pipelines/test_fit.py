from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.features.pixel_features import FEATURE_NAMES
from trustdepth3d.pipelines.build_table import FEATURE_TABLE_COLUMNS
from trustdepth3d.pipelines.fit import (
    fit_logistic_table,
    fit_sensitivity_models,
    sha256_file,
)


def _feature_table(split: str) -> pd.DataFrame:
    rows = 40
    signal = np.linspace(-2, 2, rows, dtype=np.float32)
    return pd.DataFrame(
        {
            "sequence": pd.array(["sequence"] * rows, dtype="string"),
            "split": pd.array([split] * rows, dtype="string"),
            "timestamp_s": np.arange(rows, dtype=np.float64),
            "pixel_y": np.arange(rows, dtype=np.int32),
            "pixel_x": np.zeros(rows, dtype=np.int32),
            **{
                name: (signal + index / 100).astype(np.float32)
                for index, name in enumerate(FEATURE_NAMES)
            },
            "bad_label": signal > 0,
            "sample_weight": np.ones(rows, dtype=np.float64),
        },
        columns=FEATURE_TABLE_COLUMNS,
    )


def _inputs(tmp_path: Path, split: str = "train") -> tuple[Path, Path, Path]:
    table_path = tmp_path / f"{split}.parquet"
    _feature_table(split).to_parquet(table_path, index=False)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 20260727\n", encoding="utf-8")
    upstream_path = tmp_path / "upstream.txt"
    upstream_path.write_text("upstream-sha\n", encoding="utf-8")
    return table_path, config_path, upstream_path


def test_sha256_file_changes_when_training_table_contents_change(tmp_path: Path) -> None:
    table_path, _, _ = _inputs(tmp_path)
    before = sha256_file(table_path)
    changed = _feature_table("train")
    changed.loc[0, "raw_risk"] = np.float32(99.0)
    changed.to_parquet(table_path, index=False)

    assert sha256_file(table_path) != before


def test_fit_logistic_rejects_test_split_before_writing_model(tmp_path: Path) -> None:
    table, config, upstream = _inputs(tmp_path, split="test")
    output = tmp_path / "model.joblib"

    with pytest.raises(ValueError, match="train split"):
        fit_logistic_table(
            table,
            output,
            tmp_path / "metrics.json",
            config_path=config,
            upstream_sha_file=upstream,
        )

    assert not output.exists()
    cli = CliRunner().invoke(
        app,
        [
            "fit-logistic",
            "--train-table",
            str(table),
            "--output",
            str(output),
            "--metrics-output",
            str(tmp_path / "cli-metrics.json"),
            "--config",
            str(config),
            "--upstream-sha-file",
            str(upstream),
        ],
    )
    assert cli.exit_code == 1
    assert "train split" in cli.stdout
    assert not output.exists()


def test_fit_logistic_serializes_provenance_and_train_selfcheck(tmp_path: Path) -> None:
    table, config, upstream = _inputs(tmp_path)
    output = tmp_path / "model.joblib"
    metrics = tmp_path / "metrics.json"

    result = fit_logistic_table(
        table,
        output,
        metrics,
        config_path=config,
        upstream_sha_file=upstream,
        created_at="2026-08-01T00:00:00+00:00",
    )

    loaded = joblib.load(output)
    assert loaded.training_sha256 == sha256_file(table)
    assert loaded.config_sha256 == sha256_file(config)
    assert loaded.upstream_sha == "upstream-sha"
    assert loaded.created_at == "2026-08-01T00:00:00+00:00"
    assert loaded.feature_names == FEATURE_NAMES
    assert loaded.predict_bad_probability(np.zeros((2, 6), np.float32)).shape == (2,)
    payload = json.loads(metrics.read_text(encoding="utf-8"))
    assert payload == result
    assert payload["split"] == "train"
    assert payload["test_split_used"] is False
    assert payload["converged"] is True
    assert payload["positive_mean_probability"] > payload["negative_mean_probability"]
    assert payload["probability_std"] > 0
    assert [row["feature"] for row in payload["coefficients"]] == list(FEATURE_NAMES)
    assert sorted(row["absolute_rank"] for row in payload["coefficients"]) == list(range(1, 7))


def test_sensitivity_models_relabel_aligned_train_rows_and_lock_registry(
    tmp_path: Path,
) -> None:
    feature_path, config, upstream = _inputs(tmp_path)
    features = pd.read_parquet(feature_path)
    raw = features.loc[
        :, ["sequence", "split", "timestamp_s", "pixel_y", "pixel_x"]
    ].copy()
    raw["abs_log_error"] = np.linspace(0.0, 0.7, len(raw), dtype=np.float32)
    raw_path = tmp_path / "train-raw.parquet"
    raw.to_parquet(raw_path, index=False)
    registry_path = tmp_path / "sensitivity-registry.json"

    registry = fit_sensitivity_models(
        feature_path,
        raw_path,
        tmp_path / "models",
        registry_path,
        feature_names=FEATURE_NAMES[:3],
        config_path=config,
        upstream_sha_file=upstream,
        created_at="2026-08-01T00:00:00+00:00",
    )

    assert registry["test_split_used"] is False
    assert registry["training_sha256"] == sha256_file(feature_path)
    assert registry["raw_training_sha256"] == sha256_file(raw_path)
    assert [entry["label_name"] for entry in registry["models"]] == [
        "log1p10",
        "log1p5625",
    ]
    assert all(entry["feature_names"] == list(FEATURE_NAMES[:3]) for entry in registry["models"])
    assert all(Path(entry["model_path"]).is_file() for entry in registry["models"])
    assert json.loads(registry_path.read_text(encoding="utf-8")) == registry
    for entry in registry["models"]:
        model = joblib.load(entry["model_path"])
        probabilities = model.predict_bad_probability(
            features.loc[:, list(FEATURE_NAMES[:3])].to_numpy(np.float32),
            feature_names=FEATURE_NAMES[:3],
        )
        assert np.isfinite(probabilities).all()
