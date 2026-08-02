from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from typer.testing import CliRunner

from trustdepth3d.calibration.logistic import fit_calibrated_logistic
from trustdepth3d.cli import app
from trustdepth3d.pipelines.evaluate import (
    frozen_evaluation_lock,
    load_frozen_proposed_model,
    verify_sha256_manifest,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(path: Path, *files: Path) -> None:
    path.write_text(
        "".join(f"{_sha256(file)}  {file.name}\n" for file in files),
        encoding="utf-8",
    )


def test_manifest_verification_rejects_a_mismatched_frozen_file(tmp_path: Path) -> None:
    model = tmp_path / "model.joblib"
    model.write_bytes(b"frozen")
    manifest = tmp_path / "models.sha256"
    _manifest(manifest, model)
    model.write_bytes(b"changed")

    with pytest.raises(ValueError, match="SHA mismatch.*model.joblib"):
        verify_sha256_manifest(manifest, root=tmp_path)


def test_evaluation_lock_rejects_model_mutation_during_evaluation(tmp_path: Path) -> None:
    model = tmp_path / "model.joblib"
    source = tmp_path / "evaluate.py"
    model.write_bytes(b"frozen-model")
    source.write_text("frozen source\n", encoding="utf-8")
    model_manifest = tmp_path / "models.sha256"
    source_manifest = tmp_path / "source.sha256"
    _manifest(model_manifest, model)
    _manifest(source_manifest, source)

    with (
        pytest.raises(ValueError, match="frozen evaluation state changed"),
        frozen_evaluation_lock(model_manifest, source_manifest, root=tmp_path),
    ):
        model.write_bytes(b"mutated-during-evaluation")


def test_manifest_rejects_paths_outside_the_project_root(tmp_path: Path) -> None:
    manifest = tmp_path / "models.sha256"
    manifest.write_text(f"{'0' * 64}  ../outside.joblib\n", encoding="utf-8")

    with pytest.raises(ValueError, match="outside root"):
        verify_sha256_manifest(manifest, root=tmp_path)


def test_test_evaluation_requires_pretest_manifests_before_reading_table(
    tmp_path: Path,
) -> None:
    frozen = tmp_path / "frozen-method.json"
    frozen.write_text("{}\n", encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            "--split",
            "test",
            "--table",
            str(tmp_path / "missing-test.parquet"),
            "--models-dir",
            str(tmp_path / "models"),
            "--frozen",
            str(frozen),
            "--model-manifest",
            str(tmp_path / "missing-models.sha256"),
            "--source-manifest",
            str(tmp_path / "missing-source.sha256"),
            "--output",
            str(tmp_path / "test-methods.csv"),
        ],
    )

    assert result.exit_code == 1
    assert "pre-test model manifest" in result.stdout
    assert "missing-test.parquet" not in result.stdout


def test_frozen_model_loader_uses_and_verifies_the_selected_artifact(tmp_path: Path) -> None:
    train = tmp_path / "train-features.parquet"
    config = tmp_path / "base.yaml"
    sensitivity = tmp_path / "sensitivity-registry.json"
    train.write_bytes(b"frozen training table")
    config.write_text("seed: 20260727\n", encoding="utf-8")
    sensitivity.write_text("{}\n", encoding="utf-8")
    features = ("raw_risk", "raw_percentile", "tta_log_std")
    model = fit_calibrated_logistic(
        np.array([[0.0, 0.1, 0.2], [1.0, 0.9, 0.8]], dtype=np.float32),
        np.array([False, True]),
        np.ones(2, dtype=np.float64),
        feature_names=features,
        training_sha256=_sha256(train),
        config_sha256=_sha256(config),
        upstream_sha="8" * 40,
        created_at="2026-08-01T00:00:00+00:00",
    )
    selected = tmp_path / "ablation-3.joblib"
    joblib.dump(model, selected)
    frozen = tmp_path / "frozen-method.json"
    frozen.write_text(
        json.dumps(
            {
                "config_path": config.name,
                "config_sha256": _sha256(config),
                "feature_names": list(features),
                "frozen_date": "2026-08-01",
                "method_name": "proposed-logistic",
                "model_path": selected.name,
                "model_sha256": _sha256(selected),
                "refit_after_freeze_permitted": False,
                "risk_threshold_strategy": {},
                "schema_version": 1,
                "selection": "three-feature model",
                "sensitivity_registry_path": sensitivity.name,
                "sensitivity_registry_sha256": _sha256(sensitivity),
                "test_split_used": False,
                "training_table_path": train.name,
                "training_table_sha256": _sha256(train),
                "validation_bootstrap_path": "validation-bootstrap.json",
                "validation_goal_path": "validation-goal.json",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    loaded = load_frozen_proposed_model(frozen, root=tmp_path)

    assert loaded.feature_names == features
    selected.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="frozen model SHA mismatch"):
        load_frozen_proposed_model(frozen, root=tmp_path)
