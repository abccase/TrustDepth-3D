from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from trustdepth3d.calibration.isotonic import EmpiricalCDFScorer, fit_isotonic_risk
from trustdepth3d.cli import app
from trustdepth3d.features.pixel_features import FEATURE_NAMES
from trustdepth3d.pipelines.evaluate import (
    ABLATION_FEATURE_SETS,
    METRIC_COLUMNS,
    FrozenRiskSpec,
    bootstrap_metric_differences,
    check_validation_goal,
    evaluate_ablations,
    evaluate_scorers,
    evaluate_table_path,
    evaluate_test_sensitivity,
    load_frozen_test_sensitivity_assets,
    save_ablation_bar_chart,
    save_reliability_figures,
)
from trustdepth3d.pipelines.fit import fit_calibrated_logistic, sha256_file


@dataclass(frozen=True)
class ColumnScorer:
    name: str
    column: str

    def predict_bad_probability(self, features: pd.DataFrame) -> np.ndarray:
        return features[self.column].to_numpy(dtype=np.float64)


def _validation_table() -> pd.DataFrame:
    labels_a = np.array([False, False, True, True])
    labels_b = np.array([False, True] * 4)
    labels = np.concatenate((labels_a, labels_b))
    score_a = np.array([0.1, 0.2, 0.8, 0.9])
    score_b = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1])
    scores = np.concatenate((score_a, score_b)).astype(np.float32)
    rows = len(labels)
    return pd.DataFrame(
        {
            "sequence": pd.array(["a"] * 4 + ["b"] * 8, dtype="string"),
            "split": pd.array(["validation"] * rows, dtype="string"),
            "timestamp_s": np.arange(rows, dtype=np.float64),
            "pixel_y": np.arange(rows, dtype=np.int32),
            "pixel_x": np.zeros(rows, dtype=np.int32),
            **{name: scores.copy() for name in FEATURE_NAMES},
            "abs_log_error": np.linspace(0.01, 0.6, rows, dtype=np.float32),
            "bad_label": labels,
            "sample_weight": np.ones(rows, dtype=np.float64),
        }
    )


def test_evaluation_outputs_micro_and_sequence_equal_macro_schema() -> None:
    table = _validation_table()
    registry = {
        "method-a": ColumnScorer("method-a", "raw_risk"),
        "method-b": ColumnScorer("method-b", "raw_percentile"),
    }

    summary, per_sequence = evaluate_scorers(table, registry, split="validation")

    assert tuple(summary.columns) == METRIC_COLUMNS
    assert set(summary["aggregation"]) == {"macro_mean", "macro_std", "micro"}
    assert len(summary) == 6
    assert tuple(per_sequence.columns) == (
        "split",
        "method",
        "sequence",
        "AUROC",
        "AUPRC",
        "AURC",
        "AUSE",
        "ECE",
        "Brier",
        "pixels",
    )
    macro = summary.query("method == 'method-a' and aggregation == 'macro_mean'").iloc[0]
    micro = summary.query("method == 'method-a' and aggregation == 'micro'").iloc[0]
    sequence_aurocs = per_sequence.query("method == 'method-a'")["AUROC"]
    assert macro["AUROC"] == sequence_aurocs.mean()
    assert macro["sequences"] == 2
    assert micro["pixels"] == 12
    assert macro["AUROC"] != micro["AUROC"]


def test_selective_metrics_use_continuous_abs_log_error_not_binary_label() -> None:
    table = _validation_table()
    registry = {"method-a": ColumnScorer("method-a", "raw_risk")}
    first, _ = evaluate_scorers(table, registry, split="validation")
    changed = table.copy()
    changed["abs_log_error"] = changed["abs_log_error"].to_numpy()[::-1].copy()

    second, _ = evaluate_scorers(changed, registry, split="validation")

    assert first.query("aggregation == 'macro_mean'").iloc[0]["AUROC"] == second.query(
        "aggregation == 'macro_mean'"
    ).iloc[0]["AUROC"]
    assert first.query("aggregation == 'macro_mean'").iloc[0]["AUSE"] != second.query(
        "aggregation == 'macro_mean'"
    ).iloc[0]["AUSE"]


def test_evaluate_test_requires_frozen_method_before_reading_table(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "evaluate",
            "--split",
            "test",
            "--table",
            str(tmp_path / "missing.parquet"),
            "--models-dir",
            str(tmp_path / "models"),
            "--frozen",
            str(tmp_path / "missing-frozen-method.json"),
            "--output",
            str(tmp_path / "test-methods.csv"),
        ],
    )

    assert result.exit_code == 1
    assert "frozen-method.json" in result.stdout
    assert "missing.parquet" not in result.stdout


def test_frozen_test_evaluation_uses_aligned_error_sidecar_and_fixed_output_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = _validation_table()
    table["split"] = pd.array(["test"] * len(table), dtype="string")
    errors = table.loc[
        :, ("sequence", "split", "timestamp_s", "pixel_y", "pixel_x", "abs_log_error")
    ]
    features = table.drop(columns="abs_log_error")
    table_path = tmp_path / "test-features.parquet"
    features.to_parquet(table_path, index=False)
    errors.to_parquet(tmp_path / "test-errors.parquet", index=False)
    monkeypatch.setattr(
        "trustdepth3d.pipelines.evaluate.load_frozen_scorer_registry",
        lambda *_args, **_kwargs: {
            "method-a": ColumnScorer("method-a", "raw_risk")
        },
    )

    summary, per_sequence = evaluate_table_path(
        table_path,
        tmp_path / "models",
        tmp_path / "test-methods.csv",
        split="test",
        frozen_path=tmp_path / "frozen-method.json",
    )

    assert len(summary) == 3
    assert len(per_sequence) == 2
    assert (tmp_path / "test-per-sequence.csv").is_file()


def test_six_ablations_are_cumulative_and_refit_from_train_only(tmp_path: Path) -> None:
    assert ABLATION_FEATURE_SETS == tuple(
        FEATURE_NAMES[:count] for count in range(1, len(FEATURE_NAMES) + 1)
    )
    train = _validation_table().copy()
    train["split"] = pd.array(["train"] * len(train), dtype="string")
    validation = _validation_table()
    train_path = tmp_path / "train.parquet"
    validation_path = tmp_path / "validation.parquet"
    train.to_parquet(train_path, index=False)
    validation.to_parquet(validation_path, index=False)

    summary = evaluate_ablations(
        train_path,
        validation_path,
        tmp_path / "ablations.csv",
        tmp_path / "models",
        training_sha256=sha256_file(train_path),
        config_sha256="b" * 64,
        upstream_sha="c" * 40,
        created_at="2026-08-01T00:00:00+00:00",
    )

    assert len(summary) == 18
    assert set(summary["aggregation"]) == {"macro_mean", "macro_std", "micro"}
    assert tuple(summary.query("aggregation == 'macro_mean'")["feature_count"]) == (1, 2, 3, 4, 5, 6)
    assert all((tmp_path / "models" / f"ablation-{count}.joblib").is_file() for count in range(1, 7))


def test_sequence_bootstrap_is_deterministic_and_reports_two_metric_intervals() -> None:
    per_sequence = pd.DataFrame(
        {
            "method": ["proposed-logistic", "proposed-logistic", "tta-only", "tta-only"],
            "sequence": ["a", "b", "a", "b"],
            "AUSE": [0.1, 0.2, 0.3, 0.5],
            "ECE": [0.05, 0.1, 0.2, 0.4],
        }
    )

    first = bootstrap_metric_differences(
        per_sequence,
        proposed="proposed-logistic",
        baseline="tta-only",
        samples=2000,
        seed=20260727,
    )
    second = bootstrap_metric_differences(
        per_sequence,
        proposed="proposed-logistic",
        baseline="tta-only",
        samples=2000,
        seed=20260727,
    )

    assert first == second
    assert first["samples"] == 2000
    assert first["seed"] == 20260727
    assert first["metrics"]["AUSE"]["mean_difference"] == -0.25
    assert first["metrics"]["ECE"]["mean_difference"] == pytest.approx(-0.225)


def test_validation_goal_requires_calibration_gain_without_large_auroc_drop() -> None:
    rows = []
    for method, auroc, ause, ece, brier in (
        ("raw-confidence", 0.72, 0.04, 0.30, 0.25),
        ("raw-percentile", 0.71, 0.05, 0.31, 0.26),
        ("tta-only", 0.82, 0.02, 0.29, 0.24),
        ("proposed-logistic", 0.79, 0.018, 0.03, 0.06),
    ):
        rows.append(
            {
                "method": method,
                "aggregation": "macro_mean",
                "AUROC": auroc,
                "AUSE": ause,
                "ECE": ece,
                "Brier": brier,
            }
        )

    failed = check_validation_goal(pd.DataFrame(rows))
    rows[-1]["AUROC"] = 0.805
    passed = check_validation_goal(pd.DataFrame(rows))

    assert failed["passed"] is False
    assert failed["auroc_drop"] == pytest.approx(0.03)
    assert passed["passed"] is True
    assert passed["calibration_improvements"] == ["AUSE", "ECE", "Brier"]


def test_reliability_figures_include_pooled_and_each_sequence(tmp_path: Path) -> None:
    table = _validation_table()
    registry = {
        "method-a": ColumnScorer("method-a", "raw_risk"),
        "method-b": ColumnScorer("method-b", "raw_percentile"),
    }

    outputs = save_reliability_figures(table, registry, tmp_path / "figures")

    assert len(outputs) == 6
    assert all(path.is_file() and path.stat().st_size > 0 for path in outputs)
    assert {path.name for path in outputs} == {
        "pooled.png",
        "sequence-a.png",
        "sequence-b.png",
    }


def test_test_sensitivity_keeps_three_experiments_separate_and_joins_3d() -> None:
    table = _validation_table()
    table["split"] = pd.array(["test"] * len(table), dtype="string")
    table["abs_log_error"] = np.array(
        [0.01, 0.10, 0.30, 0.60, 0.02, 0.12, 0.25, 0.55, 0.03, 0.15, 0.35, 0.70],
        dtype=np.float32,
    )
    table["bad_label"] = table["abs_log_error"].to_numpy() > np.log(1.25)
    table.loc[2, "abs_log_error"] = np.float32(np.log(1.25) - 3.0e-8)
    table.loc[2, "bad_label"] = True
    ablation_specs = tuple(
        FrozenRiskSpec(
            name=f"ablation-{count}",
            scorer=ColumnScorer(f"ablation-{count}", feature),
            feature_names=FEATURE_NAMES[:count],
            label_name="log1p25",
            label_threshold=float(np.log(1.25)),
            model_path=f"models/ablation-{count}.joblib",
            model_sha256=str(count) * 64,
        )
        for count, feature in enumerate(FEATURE_NAMES, start=1)
    )
    label_specs = (
        FrozenRiskSpec(
            name="proposed-logistic",
            scorer=ColumnScorer("proposed-logistic", "tta_log_std"),
            feature_names=FEATURE_NAMES[:3],
            label_name="log1p25",
            label_threshold=float(np.log(1.25)),
            model_path="models/ablation-3.joblib",
            model_sha256="a" * 64,
        ),
        FrozenRiskSpec(
            name="sensitivity-log1p10",
            scorer=ColumnScorer("sensitivity-log1p10", "tta_log_std"),
            feature_names=FEATURE_NAMES[:3],
            label_name="log1p10",
            label_threshold=float(np.log(1.10)),
            model_path="models/sensitivity-log1p10.joblib",
            model_sha256="b" * 64,
        ),
        FrozenRiskSpec(
            name="sensitivity-log1p5625",
            scorer=ColumnScorer("sensitivity-log1p5625", "tta_log_std"),
            feature_names=FEATURE_NAMES[:3],
            label_name="log1p5625",
            label_threshold=float(np.log(1.25**2)),
            model_path="models/sensitivity-log1p5625.joblib",
            model_sha256="c" * 64,
        ),
    )
    coverage_registry = {
        "raw-confidence": ColumnScorer("raw-confidence", "raw_risk"),
        "raw-percentile": ColumnScorer("raw-percentile", "raw_percentile"),
        "tta-only": ColumnScorer("tta-only", "tta_log_std"),
        "isotonic-raw": ColumnScorer("isotonic-raw", "raw_risk"),
        "proposed-logistic": ColumnScorer("proposed-logistic", "tta_log_std"),
    }
    pointcloud_rows = []
    for sequence in ("a", "b"):
        pointcloud_rows.append(
            {
                "split": "test",
                "aggregation": "sequence",
                "sequence": sequence,
                "method": "all-points",
                "target_coverage": 1.0,
                "realized_coverage": 1.0,
                "precision": 0.4,
                "recall": 0.8,
                "fscore": 0.533333333333,
            }
        )
        for method in coverage_registry:
            for coverage in (1.0, 0.9, 0.8, 0.7, 0.5):
                pointcloud_rows.append(
                    {
                        "split": "test",
                        "aggregation": "sequence",
                        "sequence": sequence,
                        "method": method,
                        "target_coverage": coverage,
                        "realized_coverage": coverage,
                        "precision": 0.7 if sequence == "a" and method == "raw-confidence" and coverage == 0.5 else 0.5,
                        "recall": 0.6,
                        "fscore": 0.545454545455,
                    }
                )
    sequence_3d = pd.DataFrame(pointcloud_rows)
    macro_3d = (
        sequence_3d.groupby(["method", "target_coverage"], sort=False)
        .agg(
            realized_coverage=("realized_coverage", "mean"),
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            fscore=("fscore", "mean"),
        )
        .reset_index()
    )
    macro_3d.insert(0, "sequence", "__macro__")
    macro_3d.insert(0, "aggregation", "macro_mean")
    macro_3d.insert(0, "split", "test")

    result = evaluate_test_sensitivity(
        table,
        ablation_specs=ablation_specs,
        label_specs=label_specs,
        coverage_registry=coverage_registry,
        pointcloud_table=pd.concat((sequence_3d, macro_3d), ignore_index=True),
    )

    assert set(result["experiment"]) == {
        "feature_ablation",
        "label_threshold",
        "coverage",
    }
    assert len(result.query("experiment == 'feature_ablation'")) == 18
    assert len(result.query("experiment == 'label_threshold'")) == 9
    assert len(result.query("experiment == 'coverage'")) == 78
    ablation = result.query(
        "experiment == 'feature_ablation' and method == 'ablation-3' and aggregation == 'macro_mean'"
    ).iloc[0]
    assert ablation["feature_names"] == "raw_risk+raw_percentile+tta_log_std"
    assert ablation["model_sha256"] == "3" * 64
    labels = result.query("experiment == 'label_threshold' and aggregation == 'macro_mean'")
    assert set(labels["label_name"]) == {"log1p10", "log1p25", "log1p5625"}
    coverage = result.query(
        "experiment == 'coverage' and aggregation == 'sequence' and sequence == 'a' "
        "and method == 'raw-confidence' and target_coverage == 0.5"
    ).iloc[0]
    assert coverage["retained_abs_log_error"] == pytest.approx(0.055)
    assert coverage["realized_coverage_2d"] == 0.5
    assert coverage["precision_3d"] == 0.7


def test_frozen_sensitivity_loader_rejects_rehashed_wrong_feature_model(
    tmp_path: Path,
) -> None:
    root = tmp_path
    models_dir = root / "artifacts/models"
    ablations_dir = models_dir / "ablations"
    cache_dir = root / "artifacts/cache"
    config_dir = root / "configs"
    ablations_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)
    config_dir.mkdir(parents=True)
    training_path = cache_dir / "train-features.parquet"
    config_path = config_dir / "base.yaml"
    training_path.write_bytes(b"frozen train table")
    config_path.write_text("evaluation:\n  log_error_threshold: 0.22314355131420976\n")
    training_sha = sha256_file(training_path)
    config_sha = sha256_file(config_path)
    upstream_sha = "8" * 40
    matrix = np.array(
        [
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
            [0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
            [0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
            [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
        ],
        dtype=np.float32,
    )
    labels = np.array([False, False, False, True, True, True])
    weights = np.ones(6, dtype=np.float64)

    def fitted(names: tuple[str, ...]):
        return fit_calibrated_logistic(
            matrix[:, : len(names)],
            labels,
            weights,
            feature_names=names,
            training_sha256=training_sha,
            config_sha256=config_sha,
            upstream_sha=upstream_sha,
            created_at="2026-08-01T00:00:00+00:00",
        )

    for count, names in enumerate(ABLATION_FEATURE_SETS, start=1):
        joblib.dump(fitted(names), ablations_dir / f"ablation-{count}.joblib")
    sensitivity_entries = []
    for label_name, threshold in (
        ("log1p10", float(np.log(1.10))),
        ("log1p5625", float(np.log(1.25**2))),
    ):
        path = models_dir / f"sensitivity-{label_name}.joblib"
        joblib.dump(fitted(FEATURE_NAMES[:3]), path)
        sensitivity_entries.append(
            {
                "label_name": label_name,
                "label_threshold": threshold,
                "feature_names": list(FEATURE_NAMES[:3]),
                "model_path": path.relative_to(root).as_posix(),
                "model_sha256": sha256_file(path),
            }
        )
    registry_path = models_dir / "sensitivity-registry.json"
    registry_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "split": "train",
                "test_split_used": False,
                "training_sha256": training_sha,
                "config_sha256": config_sha,
                "upstream_sha": upstream_sha,
                "models": sensitivity_entries,
            }
        )
    )
    raw_values = matrix[:, 0].astype(np.float64)
    joblib.dump(
        fit_isotonic_risk(raw_values, labels, weights, training_sha256=training_sha),
        models_dir / "isotonic-raw.joblib",
    )
    joblib.dump(
        EmpiricalCDFScorer.fit(
            "raw-confidence", "raw_risk", raw_values, training_sha256=training_sha
        ),
        models_dir / "raw-cdf.joblib",
    )
    joblib.dump(
        EmpiricalCDFScorer.fit(
            "tta-only", "tta_log_std", matrix[:, 2], training_sha256=training_sha
        ),
        models_dir / "tta-cdf.joblib",
    )
    frozen_path = models_dir / "frozen-method.json"
    frozen_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "method_name": "proposed-logistic",
                "selection": "test fixture",
                "feature_names": list(FEATURE_NAMES[:3]),
                "model_path": "artifacts/models/ablations/ablation-3.joblib",
                "model_sha256": sha256_file(ablations_dir / "ablation-3.joblib"),
                "training_table_path": "artifacts/cache/train-features.parquet",
                "training_table_sha256": training_sha,
                "config_path": "configs/base.yaml",
                "config_sha256": config_sha,
                "sensitivity_registry_path": "artifacts/models/sensitivity-registry.json",
                "sensitivity_registry_sha256": sha256_file(registry_path),
                "risk_threshold_strategy": {"label_threshold": float(np.log(1.25))},
                "validation_goal_path": "unused",
                "validation_bootstrap_path": "unused",
                "frozen_date": "2026-08-01",
                "test_split_used": False,
                "refit_after_freeze_permitted": False,
            }
        )
    )

    manifest_path = root / "model-sha256.txt"

    def write_manifest() -> None:
        paths = sorted(
            [
                *ablations_dir.glob("*.joblib"),
                *models_dir.glob("*.joblib"),
                registry_path,
                frozen_path,
                training_path,
                config_path,
            ]
        )
        manifest_path.write_text(
            "".join(
                f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root).as_posix()}\n"
                for path in paths
            )
        )

    write_manifest()
    ablation_specs, label_specs, coverage_registry = load_frozen_test_sensitivity_assets(
        frozen_path,
        manifest_path,
        models_dir,
        root=root,
    )
    assert tuple(spec.name for spec in ablation_specs) == tuple(
        f"ablation-{count}" for count in range(1, 7)
    )
    assert tuple(spec.label_name for spec in label_specs) == (
        "log1p25",
        "log1p10",
        "log1p5625",
    )
    assert tuple(coverage_registry) == (
        "raw-confidence",
        "raw-percentile",
        "tta-only",
        "isotonic-raw",
        "proposed-logistic",
    )

    joblib.dump(fitted(FEATURE_NAMES[:3]), ablations_dir / "ablation-4.joblib")
    write_manifest()
    with pytest.raises(ValueError, match="feature order"):
        load_frozen_test_sensitivity_assets(
            frozen_path,
            manifest_path,
            models_dir,
            root=root,
        )


def test_ablation_bar_chart_requires_six_frozen_mean_and_std_rows(
    tmp_path: Path,
) -> None:
    rows = []
    for count in range(1, 7):
        for aggregation, scale in (("macro_mean", 1.0), ("macro_std", 0.1)):
            rows.append(
                {
                    "experiment": "feature_ablation",
                    "method": f"ablation-{count}",
                    "aggregation": aggregation,
                    "feature_count": count,
                    "feature_names": "+".join(FEATURE_NAMES[:count]),
                    "AUROC": scale * (0.50 + 0.02 * count),
                    "AUSE": scale * (0.08 - 0.005 * count),
                    "ECE": scale * (0.12 - 0.01 * count),
                }
            )
    output = tmp_path / "feature-ablation.png"

    saved = save_ablation_bar_chart(pd.DataFrame(rows), output)

    assert saved == output
    assert output.is_file() and output.stat().st_size > 0
    incomplete = pd.DataFrame(rows[:-2])
    with pytest.raises(ValueError, match="six frozen"):
        save_ablation_bar_chart(incomplete, tmp_path / "incomplete.png")
