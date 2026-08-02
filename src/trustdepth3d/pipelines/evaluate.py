from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import pandas as pd

from trustdepth3d.calibration.isotonic import EmpiricalCDFScorer, IsotonicRiskModel
from trustdepth3d.calibration.logistic import (
    CalibratedRiskModel,
    fit_calibrated_logistic,
)
from trustdepth3d.features.pixel_features import FEATURE_NAMES
from trustdepth3d.metrics.calibration import compute_calibration_metrics
from trustdepth3d.metrics.detection import compute_detection_metrics
from trustdepth3d.metrics.selective import risk_coverage_curve
from trustdepth3d.viz.curves import save_reliability_diagram

EXPECTED_METHOD_NAMES = (
    "raw-confidence",
    "raw-percentile",
    "tta-only",
    "isotonic-raw",
    "proposed-logistic",
)
METRIC_NAMES = ("AUROC", "AUPRC", "AURC", "AUSE", "ECE", "Brier")
METRIC_COLUMNS = (
    "split",
    "method",
    "aggregation",
    *METRIC_NAMES,
    "pixels",
    "sequences",
)
SENSITIVITY_COLUMNS = (
    "experiment",
    "split",
    "method",
    "aggregation",
    "sequence",
    "label_name",
    "label_threshold",
    "feature_count",
    "feature_names",
    "target_coverage",
    "realized_coverage_2d",
    "realized_coverage_3d",
    *METRIC_NAMES,
    "retained_abs_log_error",
    "precision_3d",
    "recall_3d",
    "fscore_3d",
    "pixels",
    "sequences",
    "model_path",
    "model_sha256",
)
ABLATION_FEATURE_SETS = tuple(
    FEATURE_NAMES[:count] for count in range(1, len(FEATURE_NAMES) + 1)
)
FROZEN_METHOD_KEYS = {
    "config_path",
    "config_sha256",
    "feature_names",
    "frozen_date",
    "method_name",
    "model_path",
    "model_sha256",
    "refit_after_freeze_permitted",
    "risk_threshold_strategy",
    "schema_version",
    "selection",
    "sensitivity_registry_path",
    "sensitivity_registry_sha256",
    "test_split_used",
    "training_table_path",
    "training_table_sha256",
    "validation_bootstrap_path",
    "validation_goal_path",
}


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _frozen_project_path(value: object, *, root: Path, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"frozen method {field} must be a non-empty path")
    project_root = root.resolve(strict=True)
    candidate = (project_root / value).resolve(strict=False)
    if not candidate.is_relative_to(project_root):
        raise ValueError(f"frozen method {field} points outside project root")
    if not candidate.is_file():
        raise ValueError(f"frozen method {field} is missing: {value}")
    return candidate


def load_frozen_proposed_model(
    frozen_path: Path, *, root: Path
) -> CalibratedRiskModel:
    """Load the once-selected proposed model only after strict provenance checks."""
    payload = json.loads(frozen_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != FROZEN_METHOD_KEYS:
        raise ValueError("frozen method registry schema mismatch")
    if (
        payload["schema_version"] != 1
        or payload["method_name"] != "proposed-logistic"
        or payload["test_split_used"] is not False
        or payload["refit_after_freeze_permitted"] is not False
    ):
        raise ValueError("frozen method registry violates the pre-test selection contract")
    feature_names = payload["feature_names"]
    if (
        not isinstance(feature_names, list)
        or not feature_names
        or any(not isinstance(name, str) or not name for name in feature_names)
        or len(set(feature_names)) != len(feature_names)
    ):
        raise ValueError("frozen method feature_names are invalid")
    model_path = _frozen_project_path(
        payload["model_path"], root=root, field="model_path"
    )
    training_path = _frozen_project_path(
        payload["training_table_path"], root=root, field="training_table_path"
    )
    config_path = _frozen_project_path(
        payload["config_path"], root=root, field="config_path"
    )
    sensitivity_path = _frozen_project_path(
        payload["sensitivity_registry_path"],
        root=root,
        field="sensitivity_registry_path",
    )
    expected_hashes = (
        ("model", model_path, payload["model_sha256"]),
        ("training table", training_path, payload["training_table_sha256"]),
        ("config", config_path, payload["config_sha256"]),
        ("sensitivity registry", sensitivity_path, payload["sensitivity_registry_sha256"]),
    )
    for name, path, expected in expected_hashes:
        if not isinstance(expected, str) or len(expected) != 64 or _sha256_path(path) != expected:
            raise ValueError(f"frozen {name} SHA mismatch")
    model = joblib.load(model_path)
    if not isinstance(model, CalibratedRiskModel):
        raise TypeError("frozen proposed model artifact has the wrong type")
    if model.feature_names != tuple(feature_names):
        raise ValueError("frozen model feature order mismatch")
    if model.training_sha256 != payload["training_table_sha256"]:
        raise ValueError("frozen model training SHA mismatch")
    if model.config_sha256 != payload["config_sha256"]:
        raise ValueError("frozen model config SHA mismatch")
    return model


def verify_sha256_manifest(manifest_path: Path, *, root: Path) -> dict[str, str]:
    """Verify a strict sha256sum-style manifest without allowing root escape."""
    project_root = root.resolve(strict=True)
    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("SHA manifest must be non-empty")
    verified: dict[str, str] = {}
    for line_number, line in enumerate(lines, start=1):
        if len(line) < 67 or line[64:66] != "  ":
            raise ValueError(f"invalid SHA manifest line {line_number}")
        expected = line[:64]
        relative = line[66:]
        if any(character not in "0123456789abcdef" for character in expected):
            raise ValueError(f"invalid SHA digest on line {line_number}")
        if not relative or relative in verified:
            raise ValueError(f"empty or duplicate SHA path on line {line_number}")
        candidate = (project_root / relative).resolve(strict=False)
        if not candidate.is_relative_to(project_root):
            raise ValueError(f"SHA manifest path outside root: {relative}")
        if not candidate.is_file():
            raise ValueError(f"frozen file missing: {relative}")
        actual = _sha256_path(candidate)
        if actual != expected:
            raise ValueError(f"SHA mismatch for frozen file: {relative}")
        verified[relative] = actual
    return verified


@contextmanager
def frozen_evaluation_lock(
    model_manifest: Path,
    source_manifest: Path,
    *,
    root: Path,
) -> Iterator[None]:
    """Verify manifests and every frozen file before and after one evaluation."""
    model_manifest_sha = _sha256_path(model_manifest)
    source_manifest_sha = _sha256_path(source_manifest)
    verify_sha256_manifest(model_manifest, root=root)
    verify_sha256_manifest(source_manifest, root=root)
    try:
        yield
    finally:
        try:
            if _sha256_path(model_manifest) != model_manifest_sha:
                raise ValueError("model manifest changed")
            if _sha256_path(source_manifest) != source_manifest_sha:
                raise ValueError("source manifest changed")
            verify_sha256_manifest(model_manifest, root=root)
            verify_sha256_manifest(source_manifest, root=root)
        except (OSError, ValueError) as exc:
            raise ValueError(f"frozen evaluation state changed: {exc}") from exc


class RiskScorer(Protocol):
    name: str

    def predict_bad_probability(self, features: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class FrozenRiskSpec:
    name: str
    scorer: RiskScorer
    feature_names: tuple[str, ...]
    label_name: str
    label_threshold: float
    model_path: str
    model_sha256: str


@dataclass(frozen=True)
class RawPercentileScorer:
    name: str = "raw-percentile"

    def predict_bad_probability(self, features: pd.DataFrame) -> np.ndarray:
        if not isinstance(features, pd.DataFrame) or features.empty or "raw_percentile" not in features:
            raise ValueError("features must contain a non-empty 'raw_percentile' column")
        values = features["raw_percentile"].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("raw_percentile must be finite and in [0, 1]")
        return values


@dataclass(frozen=True)
class LogisticRiskScorer:
    model: CalibratedRiskModel
    name: str = "proposed-logistic"

    def predict_bad_probability(self, features: pd.DataFrame) -> np.ndarray:
        if not isinstance(features, pd.DataFrame) or features.empty:
            raise ValueError("features must be a non-empty DataFrame")
        missing = [name for name in self.model.feature_names if name not in features]
        if missing:
            raise ValueError(f"missing logistic features: {missing}")
        matrix = features.loc[:, list(self.model.feature_names)].to_numpy(dtype=np.float32)
        return self.model.predict_bad_probability(
            matrix, feature_names=self.model.feature_names
        )


@dataclass(frozen=True)
class AblationRiskScorer:
    name: str
    model: CalibratedRiskModel

    def predict_bad_probability(self, features: pd.DataFrame) -> np.ndarray:
        missing = [name for name in self.model.feature_names if name not in features]
        if missing:
            raise ValueError(f"missing ablation features: {missing}")
        matrix = features.loc[:, list(self.model.feature_names)].to_numpy(dtype=np.float32)
        return self.model.predict_bad_probability(
            matrix, feature_names=self.model.feature_names
        )


def load_frozen_test_sensitivity_assets(
    frozen_path: Path,
    model_manifest_path: Path,
    models_dir: Path,
    *,
    root: Path,
) -> tuple[
    tuple[FrozenRiskSpec, ...],
    tuple[FrozenRiskSpec, ...],
    dict[str, RiskScorer],
]:
    """Load only pre-test-locked ablation, threshold and baseline scorers."""
    project_root = root.resolve(strict=True)
    verified = verify_sha256_manifest(model_manifest_path, root=project_root)

    def locked_path(path: Path, *, name: str) -> tuple[Path, str, str]:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(project_root):
            raise ValueError(f"{name} path points outside project root")
        relative = resolved.relative_to(project_root).as_posix()
        digest = _sha256_path(resolved)
        if verified.get(relative) != digest:
            raise ValueError(f"{name} is not locked by the model manifest")
        return resolved, relative, digest

    locked_path(frozen_path, name="frozen method registry")
    proposed = load_frozen_proposed_model(frozen_path, root=project_root)
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    if not np.isclose(
        float(frozen["risk_threshold_strategy"].get("label_threshold", np.nan)),
        float(np.log(1.25)),
        rtol=0.0,
        atol=1e-15,
    ):
        raise ValueError("frozen primary label threshold mismatch")
    expected_training = proposed.training_sha256
    expected_config = proposed.config_sha256
    expected_upstream = proposed.upstream_sha

    ablation_specs: list[FrozenRiskSpec] = []
    for count, expected_features in enumerate(ABLATION_FEATURE_SETS, start=1):
        name = f"ablation-{count}"
        path, relative, digest = locked_path(
            models_dir / "ablations" / f"{name}.joblib", name=name
        )
        model = joblib.load(path)
        if not isinstance(model, CalibratedRiskModel):
            raise TypeError(f"{name} artifact has the wrong type")
        if model.feature_names != expected_features:
            raise ValueError(f"{name} feature order mismatch")
        if (
            model.training_sha256 != expected_training
            or model.config_sha256 != expected_config
            or model.upstream_sha != expected_upstream
        ):
            raise ValueError(f"{name} training provenance mismatch")
        ablation_specs.append(
            FrozenRiskSpec(
                name=name,
                scorer=AblationRiskScorer(name, model),
                feature_names=model.feature_names,
                label_name="log1p25",
                label_threshold=float(np.log(1.25)),
                model_path=relative,
                model_sha256=digest,
            )
        )

    registry_path = _frozen_project_path(
        frozen["sensitivity_registry_path"],
        root=project_root,
        field="sensitivity_registry_path",
    )
    locked_path(registry_path, name="sensitivity registry")
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if (
        not isinstance(registry, dict)
        or registry.get("schema_version") != 1
        or registry.get("split") != "train"
        or registry.get("test_split_used") is not False
        or registry.get("training_sha256") != expected_training
        or registry.get("config_sha256") != expected_config
        or registry.get("upstream_sha") != expected_upstream
        or not isinstance(registry.get("models"), list)
    ):
        raise ValueError("sensitivity registry training provenance mismatch")
    entries = registry["models"]
    expected_entries = (
        ("log1p10", float(np.log(1.10))),
        ("log1p5625", float(np.log(1.25**2))),
    )
    if len(entries) != len(expected_entries):
        raise ValueError("sensitivity registry must contain exactly two models")
    label_specs: list[FrozenRiskSpec] = [
        FrozenRiskSpec(
            name="proposed-logistic",
            scorer=LogisticRiskScorer(proposed),
            feature_names=proposed.feature_names,
            label_name="log1p25",
            label_threshold=float(np.log(1.25)),
            model_path=str(frozen["model_path"]),
            model_sha256=str(frozen["model_sha256"]),
        )
    ]
    for entry, (label_name, threshold) in zip(entries, expected_entries, strict=True):
        if (
            not isinstance(entry, dict)
            or entry.get("label_name") != label_name
            or not np.isclose(
                float(entry.get("label_threshold", np.nan)),
                threshold,
                rtol=0.0,
                atol=1e-15,
            )
            or tuple(entry.get("feature_names", ())) != proposed.feature_names
        ):
            raise ValueError("sensitivity model label or feature contract mismatch")
        path = _frozen_project_path(
            entry.get("model_path"), root=project_root, field="sensitivity model_path"
        )
        locked, relative, digest = locked_path(path, name=f"sensitivity {label_name}")
        if entry.get("model_sha256") != digest:
            raise ValueError("sensitivity model registry SHA mismatch")
        model = joblib.load(locked)
        if not isinstance(model, CalibratedRiskModel):
            raise TypeError("sensitivity model artifact has the wrong type")
        if model.feature_names != proposed.feature_names:
            raise ValueError("sensitivity model feature order mismatch")
        if (
            model.training_sha256 != expected_training
            or model.config_sha256 != expected_config
            or model.upstream_sha != expected_upstream
        ):
            raise ValueError("sensitivity model training provenance mismatch")
        name = f"sensitivity-{label_name}"
        label_specs.append(
            FrozenRiskSpec(
                name=name,
                scorer=AblationRiskScorer(name, model),
                feature_names=model.feature_names,
                label_name=label_name,
                label_threshold=threshold,
                model_path=relative,
                model_sha256=digest,
            )
        )

    for filename in ("isotonic-raw.joblib", "raw-cdf.joblib", "tta-cdf.joblib"):
        locked_path(models_dir / filename, name=filename)
    coverage_registry = load_frozen_scorer_registry(
        models_dir, frozen_path, root=project_root
    )
    return tuple(ablation_specs), tuple(label_specs), coverage_registry


def strict_scorer_registry(scorers: list[RiskScorer]) -> dict[str, RiskScorer]:
    registry: dict[str, RiskScorer] = {}
    for scorer in scorers:
        name = getattr(scorer, "name", None)
        if not isinstance(name, str) or not name:
            raise ValueError("scorer name must be a non-empty string")
        if name in registry:
            raise ValueError(f"duplicate scorer name: {name}")
        registry[name] = scorer
    return registry


def build_scorer_registry(
    proposed: CalibratedRiskModel,
    isotonic: IsotonicRiskModel,
    raw_cdf: EmpiricalCDFScorer,
    tta_cdf: EmpiricalCDFScorer,
) -> dict[str, RiskScorer]:
    registry = strict_scorer_registry(
        [raw_cdf, RawPercentileScorer(), tta_cdf, isotonic, LogisticRiskScorer(proposed)]
    )
    if tuple(registry) != EXPECTED_METHOD_NAMES:
        raise ValueError(
            f"expected exact method registry {EXPECTED_METHOD_NAMES!r}; received {tuple(registry)!r}"
        )
    return registry


def _score_metrics(
    labels: np.ndarray, errors: np.ndarray, probabilities: np.ndarray
) -> dict[str, float]:
    detection = compute_detection_metrics(labels, probabilities)
    selective = risk_coverage_curve(errors, probabilities)
    calibration = compute_calibration_metrics(labels, probabilities, n_bins=15)
    return {
        "AUROC": detection.auroc,
        "AUPRC": detection.auprc,
        "AURC": selective.aurc,
        "AUSE": selective.ause,
        "ECE": calibration.ece,
        "Brier": calibration.brier,
    }


def _validate_evaluation_table(table: pd.DataFrame, split: str) -> None:
    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError("evaluation table must be a non-empty DataFrame")
    required = {"sequence", "split", "bad_label", *FEATURE_NAMES}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"evaluation table missing columns: {sorted(missing)}")
    if set(table["split"].astype(str).unique()) != {split}:
        raise ValueError("evaluation table split mismatch")
    if table["bad_label"].dtype != np.bool_ or set(table["bad_label"].unique()) != {False, True}:
        raise ValueError("evaluation labels must be boolean and contain both classes")


def evaluate_scorers(
    table: pd.DataFrame,
    registry: dict[str, RiskScorer],
    *,
    split: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return micro and sequence-equal macro metrics plus per-sequence details."""
    _validate_evaluation_table(table, split)
    if not registry:
        raise ValueError("scorer registry must be non-empty")
    if "abs_log_error" not in table:
        raise ValueError("evaluation table must contain continuous abs_log_error")
    labels = table["bad_label"].to_numpy(dtype=np.bool_)
    errors = table["abs_log_error"].to_numpy(dtype=np.float64)
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("abs_log_error must be finite and non-negative")
    sequences = tuple(sorted(table["sequence"].astype(str).unique()))
    per_sequence_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for method, scorer in registry.items():
        if scorer.name != method:
            raise ValueError("scorer registry key/name mismatch")
        probabilities = np.asarray(scorer.predict_bad_probability(table), dtype=np.float64)
        if (
            probabilities.shape != labels.shape
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
        ):
            raise ValueError(f"method {method} returned invalid probabilities")
        for sequence in sequences:
            selected = table["sequence"].astype(str).to_numpy() == sequence
            sequence_labels = labels[selected]
            if set(np.unique(sequence_labels)) != {False, True}:
                raise ValueError(f"sequence {sequence} must contain both classes")
            metrics = _score_metrics(
                sequence_labels, errors[selected], probabilities[selected]
            )
            per_sequence_rows.append(
                {
                    "split": split,
                    "method": method,
                    "sequence": sequence,
                    **metrics,
                    "pixels": int(selected.sum()),
                }
            )
        method_rows = [row for row in per_sequence_rows if row["method"] == method]
        metric_matrix = np.array(
            [[float(row[name]) for name in METRIC_NAMES] for row in method_rows],
            dtype=np.float64,
        )
        micro_metrics = _score_metrics(labels, errors, probabilities)
        for aggregation, metrics in (
            ("macro_mean", dict(zip(METRIC_NAMES, metric_matrix.mean(axis=0), strict=True))),
            ("macro_std", dict(zip(METRIC_NAMES, metric_matrix.std(axis=0), strict=True))),
            ("micro", micro_metrics),
        ):
            summary_rows.append(
                {
                    "split": split,
                    "method": method,
                    "aggregation": aggregation,
                    **{name: float(metrics[name]) for name in METRIC_NAMES},
                    "pixels": len(table),
                    "sequences": len(sequences),
                }
            )
    summary = pd.DataFrame(summary_rows, columns=METRIC_COLUMNS)
    per_sequence = pd.DataFrame(
        per_sequence_rows,
        columns=("split", "method", "sequence", *METRIC_NAMES, "pixels"),
    )
    return summary, per_sequence


def evaluate_test_sensitivity(
    table: pd.DataFrame,
    *,
    ablation_specs: tuple[FrozenRiskSpec, ...],
    label_specs: tuple[FrozenRiskSpec, ...],
    coverage_registry: dict[str, RiskScorer],
    pointcloud_table: pd.DataFrame,
) -> pd.DataFrame:
    """Return frozen feature, label-threshold and coverage sensitivity rows."""
    _validate_evaluation_table(table, "test")
    if "abs_log_error" not in table:
        raise ValueError("test sensitivity table must contain abs_log_error")
    errors = table["abs_log_error"].to_numpy(dtype=np.float64)
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("test sensitivity errors must be finite and non-negative")
    expected_ablations = tuple(f"ablation-{count}" for count in range(1, 7))
    if tuple(spec.name for spec in ablation_specs) != expected_ablations or any(
        spec.feature_names != ABLATION_FEATURE_SETS[index]
        for index, spec in enumerate(ablation_specs)
    ):
        raise ValueError("feature ablation specs must match the frozen cumulative sets")
    expected_labels = {
        "proposed-logistic": ("log1p25", float(np.log(1.25))),
        "sensitivity-log1p10": ("log1p10", float(np.log(1.10))),
        "sensitivity-log1p5625": ("log1p5625", float(np.log(1.25**2))),
    }
    if tuple(spec.name for spec in label_specs) != tuple(expected_labels):
        raise ValueError("label sensitivity specs must contain the three frozen thresholds")
    for spec in (*ablation_specs, *label_specs):
        if spec.scorer.name != spec.name:
            raise ValueError("frozen sensitivity scorer name mismatch")
        if (
            not spec.feature_names
            or not isinstance(spec.model_path, str)
            or not spec.model_path
            or not isinstance(spec.model_sha256, str)
            or len(spec.model_sha256) != 64
        ):
            raise ValueError("invalid frozen sensitivity model metadata")
    for spec in label_specs:
        label_name, threshold = expected_labels[spec.name]
        if spec.label_name != label_name or not np.isclose(
            spec.label_threshold, threshold, rtol=0.0, atol=1e-15
        ):
            raise ValueError("label sensitivity threshold mismatch")
    if tuple(coverage_registry) != EXPECTED_METHOD_NAMES or any(
        key != scorer.name for key, scorer in coverage_registry.items()
    ):
        raise ValueError("coverage registry must match the frozen method order")

    rows: list[dict[str, object]] = []

    def metric_row(
        *,
        experiment: str,
        method: str,
        aggregation: str,
        sequence: str = "__aggregate__",
        label_name: str = "log1p25",
        label_threshold: float = float(np.log(1.25)),
        feature_count: float = np.nan,
        feature_names: str = "",
        target_coverage: float = np.nan,
        realized_coverage_2d: float = np.nan,
        realized_coverage_3d: float = np.nan,
        retained_abs_log_error: float = np.nan,
        precision_3d: float = np.nan,
        recall_3d: float = np.nan,
        fscore_3d: float = np.nan,
        pixels: float = np.nan,
        sequences: float = np.nan,
        model_path: str = "",
        model_sha256: str = "",
        metrics: dict[str, object] | None = None,
    ) -> dict[str, object]:
        values = {} if metrics is None else metrics
        return {
            "experiment": experiment,
            "split": "test",
            "method": method,
            "aggregation": aggregation,
            "sequence": sequence,
            "label_name": label_name,
            "label_threshold": label_threshold,
            "feature_count": feature_count,
            "feature_names": feature_names,
            "target_coverage": target_coverage,
            "realized_coverage_2d": realized_coverage_2d,
            "realized_coverage_3d": realized_coverage_3d,
            **{name: float(values.get(name, np.nan)) for name in METRIC_NAMES},
            "retained_abs_log_error": retained_abs_log_error,
            "precision_3d": precision_3d,
            "recall_3d": recall_3d,
            "fscore_3d": fscore_3d,
            "pixels": pixels,
            "sequences": sequences,
            "model_path": model_path,
            "model_sha256": model_sha256,
        }

    for spec in ablation_specs:
        summary, _ = evaluate_scorers(
            table, {spec.name: spec.scorer}, split="test"
        )
        for summary_row in summary.to_dict(orient="records"):
            rows.append(
                metric_row(
                    experiment="feature_ablation",
                    method=spec.name,
                    aggregation=str(summary_row["aggregation"]),
                    label_name=spec.label_name,
                    label_threshold=spec.label_threshold,
                    feature_count=float(len(spec.feature_names)),
                    feature_names="+".join(spec.feature_names),
                    pixels=float(summary_row["pixels"]),
                    sequences=float(summary_row["sequences"]),
                    model_path=spec.model_path,
                    model_sha256=spec.model_sha256,
                    metrics=summary_row,
                )
            )

    for spec in label_specs:
        relabeled = table
        if spec.name != "proposed-logistic":
            relabeled = table.copy()
            relabeled["bad_label"] = errors > spec.label_threshold
        summary, _ = evaluate_scorers(
            relabeled, {spec.name: spec.scorer}, split="test"
        )
        for summary_row in summary.to_dict(orient="records"):
            rows.append(
                metric_row(
                    experiment="label_threshold",
                    method=spec.name,
                    aggregation=str(summary_row["aggregation"]),
                    label_name=spec.label_name,
                    label_threshold=spec.label_threshold,
                    feature_count=float(len(spec.feature_names)),
                    feature_names="+".join(spec.feature_names),
                    pixels=float(summary_row["pixels"]),
                    sequences=float(summary_row["sequences"]),
                    model_path=spec.model_path,
                    model_sha256=spec.model_sha256,
                    metrics=summary_row,
                )
            )

    required_3d = {
        "split",
        "aggregation",
        "sequence",
        "method",
        "target_coverage",
        "realized_coverage",
        "precision",
        "recall",
        "fscore",
    }
    if (
        not isinstance(pointcloud_table, pd.DataFrame)
        or pointcloud_table.empty
        or required_3d - set(pointcloud_table.columns)
        or set(pointcloud_table["split"].astype(str)) != {"test"}
        or set(pointcloud_table["aggregation"].astype(str))
        != {"sequence", "macro_mean"}
    ):
        raise ValueError("point-cloud sensitivity table schema mismatch")
    identities = pointcloud_table.loc[
        :, ("aggregation", "sequence", "method", "target_coverage")
    ]
    if identities.duplicated().any():
        raise ValueError("point-cloud sensitivity rows must have unique identities")
    sequence_names = tuple(sorted(table["sequence"].astype(str).unique()))
    if set(
        pointcloud_table.loc[
            pointcloud_table["aggregation"] == "sequence", "sequence"
        ].astype(str)
    ) != set(sequence_names):
        raise ValueError("2D and 3D sensitivity sequences differ")
    sequence_values = table["sequence"].astype(str).to_numpy()
    probabilities = {
        method: np.asarray(scorer.predict_bad_probability(table), dtype=np.float64)
        for method, scorer in coverage_registry.items()
    }
    if any(
        values.shape != errors.shape
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
        for values in probabilities.values()
    ):
        raise ValueError("coverage scorer returned invalid probabilities")
    retained: dict[tuple[str, str, float], tuple[float, float, int]] = {}
    for sequence in sequence_names:
        selected = sequence_values == sequence
        sequence_errors = errors[selected]
        for method in ("all-points", *coverage_registry):
            method_coverages = (1.0,) if method == "all-points" else (1.0, 0.9, 0.8, 0.7, 0.5)
            scores = (
                np.zeros(sequence_errors.shape, dtype=np.float64)
                if method == "all-points"
                else probabilities[method][selected]
            )
            order = np.argsort(scores, kind="stable")
            for coverage in method_coverages:
                count = int(np.ceil(coverage * len(sequence_errors)))
                retained[(sequence, method, coverage)] = (
                    float(sequence_errors[order[:count]].mean(dtype=np.float64)),
                    count / len(sequence_errors),
                    len(sequence_errors),
                )
    for pointcloud_row in pointcloud_table.to_dict(orient="records"):
        aggregation = str(pointcloud_row["aggregation"])
        sequence = str(pointcloud_row["sequence"])
        method = str(pointcloud_row["method"])
        coverage = float(pointcloud_row["target_coverage"])
        if method != "all-points" and method not in coverage_registry:
            raise ValueError(f"unknown point-cloud sensitivity method: {method}")
        if aggregation == "sequence":
            retained_error, realized_2d, pixels = retained[
                (sequence, method, coverage)
            ]
            sequence_count = 1
        else:
            values = [retained[(name, method, coverage)] for name in sequence_names]
            retained_error = float(np.mean([value[0] for value in values]))
            realized_2d = float(np.mean([value[1] for value in values]))
            pixels = sum(value[2] for value in values)
            sequence_count = len(sequence_names)
        rows.append(
            metric_row(
                experiment="coverage",
                method=method,
                aggregation=aggregation,
                sequence=sequence,
                target_coverage=coverage,
                realized_coverage_2d=realized_2d,
                realized_coverage_3d=float(pointcloud_row["realized_coverage"]),
                retained_abs_log_error=retained_error,
                precision_3d=float(pointcloud_row["precision"]),
                recall_3d=float(pointcloud_row["recall"]),
                fscore_3d=float(pointcloud_row["fscore"]),
                pixels=float(pixels),
                sequences=float(sequence_count),
            )
        )
    return pd.DataFrame(rows, columns=SENSITIVITY_COLUMNS)


def save_ablation_bar_chart(table: pd.DataFrame, output_path: Path) -> Path:
    """Save the frozen six-model macro ablation comparison."""
    required = {
        "experiment",
        "method",
        "aggregation",
        "feature_count",
        "feature_names",
        "AUROC",
        "AUSE",
        "ECE",
    }
    if not isinstance(table, pd.DataFrame) or table.empty or required - set(table.columns):
        raise ValueError("ablation chart table schema mismatch")
    selected = table.loc[
        (table["experiment"] == "feature_ablation")
        & table["aggregation"].isin(("macro_mean", "macro_std"))
    ].copy()
    means = selected.loc[selected["aggregation"] == "macro_mean"].sort_values(
        "feature_count"
    )
    standard_deviations = selected.loc[
        selected["aggregation"] == "macro_std"
    ].sort_values("feature_count")
    expected_methods = tuple(f"ablation-{count}" for count in range(1, 7))
    if (
        tuple(means["method"]) != expected_methods
        or tuple(standard_deviations["method"]) != expected_methods
        or tuple(means["feature_count"].astype(int)) != tuple(range(1, 7))
        or tuple(standard_deviations["feature_count"].astype(int))
        != tuple(range(1, 7))
    ):
        raise ValueError("ablation chart requires six frozen mean and std rows")
    numeric = selected.loc[:, ("AUROC", "AUSE", "ECE")].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all() or np.any(numeric < 0):
        raise ValueError("ablation chart metrics must be finite and non-negative")

    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    positions = np.arange(6)
    labels = [
        f"{count}\n+{FEATURE_NAMES[count - 1]}" for count in range(1, 7)
    ]
    colors = ("#4477AA", "#EE6677", "#228833")
    for axis, metric, color in zip(
        axes, ("AUROC", "AUSE", "ECE"), colors, strict=True
    ):
        axis.bar(
            positions,
            means[metric].to_numpy(dtype=np.float64),
            yerr=standard_deviations[metric].to_numpy(dtype=np.float64),
            capsize=3,
            color=color,
            alpha=0.9,
        )
        axis.set_xticks(positions, labels, rotation=35, ha="right")
        axis.set_title(metric)
        axis.set_ylim(bottom=0.0)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Test sequence macro mean ± std")
    figure.suptitle("Frozen cumulative feature ablations (no test refit)")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.tmp-", suffix=".png", dir=output_path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, dpi=160)
        os.replace(temporary, output_path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)
    return output_path


def _atomic_csv(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-", suffix=".csv", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        table.to_csv(temporary, index=False, float_format="%.12g")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json_artifact(payload: dict[str, object], path: Path) -> None:
    """Atomically write a finite, deterministic JSON evaluation artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-", suffix=".json", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_joblib(model: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-", suffix=".joblib", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        joblib.dump(model, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_scorer_registry(
    models_dir: Path, proposed_model_path: Path | None = None
) -> dict[str, RiskScorer]:
    proposed = joblib.load(proposed_model_path or models_dir / "proposed-logistic.joblib")
    isotonic = joblib.load(models_dir / "isotonic-raw.joblib")
    raw_cdf = joblib.load(models_dir / "raw-cdf.joblib")
    tta_cdf = joblib.load(models_dir / "tta-cdf.joblib")
    if not isinstance(proposed, CalibratedRiskModel):
        raise TypeError("invalid proposed logistic model artifact")
    if not isinstance(isotonic, IsotonicRiskModel):
        raise TypeError("invalid isotonic model artifact")
    if not isinstance(raw_cdf, EmpiricalCDFScorer) or not isinstance(
        tta_cdf, EmpiricalCDFScorer
    ):
        raise TypeError("invalid empirical CDF model artifact")
    return build_scorer_registry(proposed, isotonic, raw_cdf, tta_cdf)


def load_frozen_scorer_registry(
    models_dir: Path, frozen_path: Path, *, root: Path
) -> dict[str, RiskScorer]:
    """Load the frozen proposed artifact and train-only baselines for test evaluation."""
    proposed = load_frozen_proposed_model(frozen_path, root=root)
    isotonic = joblib.load(models_dir / "isotonic-raw.joblib")
    raw_cdf = joblib.load(models_dir / "raw-cdf.joblib")
    tta_cdf = joblib.load(models_dir / "tta-cdf.joblib")
    if not isinstance(isotonic, IsotonicRiskModel):
        raise TypeError("invalid isotonic model artifact")
    if not isinstance(raw_cdf, EmpiricalCDFScorer) or not isinstance(
        tta_cdf, EmpiricalCDFScorer
    ):
        raise TypeError("invalid empirical CDF model artifact")
    for baseline in (isotonic, raw_cdf, tta_cdf):
        if baseline.training_sha256 != proposed.training_sha256:
            raise ValueError(f"baseline {baseline.name} training SHA mismatch")
    return build_scorer_registry(proposed, isotonic, raw_cdf, tta_cdf)


def attach_aligned_abs_log_error(
    feature_table: pd.DataFrame, raw_table_path: Path
) -> pd.DataFrame:
    """Attach GT-derived evaluation error after strict row-identity validation."""
    if "abs_log_error" in feature_table:
        errors = feature_table["abs_log_error"].to_numpy(dtype=np.float64)
        if np.isfinite(errors).all() and np.all(errors >= 0):
            return feature_table
        raise ValueError("existing abs_log_error is invalid")
    raw = pd.read_parquet(raw_table_path)
    identity = ("sequence", "split", "timestamp_s", "pixel_y", "pixel_x")
    if raw.empty or "abs_log_error" not in raw or len(raw) != len(feature_table):
        raise ValueError("aligned raw evaluation table schema/row mismatch")
    for name in identity:
        if name not in raw or not np.array_equal(
            feature_table[name].to_numpy(), raw[name].to_numpy()
        ):
            raise ValueError(f"raw/feature evaluation row mismatch: {name}")
    errors = raw["abs_log_error"].to_numpy(dtype=np.float32)
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("raw evaluation abs_log_error is invalid")
    combined = feature_table.copy()
    combined["abs_log_error"] = errors
    return combined


def evaluate_table_path(
    table_path: Path,
    models_dir: Path,
    output_path: Path,
    *,
    split: str,
    proposed_model_path: Path | None = None,
    frozen_path: Path | None = None,
    figures_root: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if split not in {"validation", "test"}:
        raise ValueError("evaluation split must be validation or test")
    if split == "test" and (frozen_path is None or proposed_model_path is not None):
        raise ValueError("test comparison requires only the frozen method registry")
    error_sidecar = table_path.with_name(
        "test-errors.parquet" if split == "test" else "validation-raw.parquet"
    )
    table = attach_aligned_abs_log_error(
        pd.read_parquet(table_path), error_sidecar
    )
    if split == "test":
        assert frozen_path is not None
        registry = load_frozen_scorer_registry(models_dir, frozen_path, root=Path.cwd())
    else:
        registry = load_scorer_registry(models_dir, proposed_model_path)
    summary, per_sequence = evaluate_scorers(table, registry, split=split)
    _atomic_csv(summary, output_path)
    per_sequence_path = (
        output_path.with_name("test-per-sequence.csv")
        if split == "test"
        else output_path.with_name(f"{output_path.stem}-per-sequence.csv")
    )
    _atomic_csv(per_sequence, per_sequence_path)
    if figures_root is not None:
        save_reliability_figures(table, registry, figures_root / output_path.stem)
    return summary, per_sequence


def save_reliability_figures(
    table: pd.DataFrame,
    registry: dict[str, RiskScorer],
    output_root: Path,
) -> list[Path]:
    """Save pooled and per-sequence equal-frequency reliability figures."""
    split_values = tuple(sorted(table["split"].astype(str).unique()))
    if len(split_values) != 1:
        raise ValueError("reliability table must contain exactly one split")
    split = split_values[0]
    _validate_evaluation_table(table, split)
    sequences = tuple(sorted(table["sequence"].astype(str).unique()))
    labels = table["bad_label"].to_numpy(dtype=np.bool_)
    outputs: list[Path] = []
    for method, scorer in registry.items():
        probabilities = np.asarray(scorer.predict_bad_probability(table), dtype=np.float64)
        selections: list[tuple[str, np.ndarray]] = [
            ("pooled", np.ones(len(table), dtype=np.bool_))
        ]
        sequence_values = table["sequence"].astype(str).to_numpy()
        selections.extend(
            (f"sequence-{sequence}", sequence_values == sequence)
            for sequence in sequences
        )
        for name, selected in selections:
            bins = compute_calibration_metrics(
                labels[selected], probabilities[selected], n_bins=15
            ).bins
            output = output_root / method / f"{name}.png"
            save_reliability_diagram(
                bins,
                output,
                f"{split}: {method} ({name})",
            )
            outputs.append(output)
    return outputs


def check_validation_goal(
    summary: pd.DataFrame,
    *,
    proposed: str = "proposed-logistic",
) -> dict[str, object]:
    """Check the preregistered calibration gain and AUROC-retention target."""
    required = {"method", "aggregation", "AUROC", "AUSE", "ECE", "Brier"}
    if not isinstance(summary, pd.DataFrame) or required - set(summary.columns):
        raise ValueError("validation summary schema mismatch")
    macro = summary[summary["aggregation"] == "macro_mean"].set_index("method")
    baselines = ("raw-confidence", "raw-percentile", "tta-only")
    if proposed not in macro.index or any(method not in macro.index for method in baselines):
        raise ValueError("validation summary is missing proposed or non-learning methods")
    best_baseline_auroc = float(macro.loc[list(baselines), "AUROC"].max())
    proposed_auroc = float(macro.loc[proposed, "AUROC"])
    improvements = [
        metric
        for metric in ("AUSE", "ECE", "Brier")
        if float(macro.loc[proposed, metric])
        < float(macro.loc[list(baselines), metric].min())
    ]
    auroc_drop = best_baseline_auroc - proposed_auroc
    return {
        "passed": bool(improvements and auroc_drop <= 0.02),
        "proposed": proposed,
        "nonlearning_baselines": list(baselines),
        "calibration_improvements": improvements,
        "best_baseline_auroc": best_baseline_auroc,
        "proposed_auroc": proposed_auroc,
        "auroc_drop": auroc_drop,
        "maximum_allowed_auroc_drop": 0.02,
    }


def evaluate_ablations(
    train_table_path: Path,
    validation_table_path: Path,
    output_path: Path,
    models_dir: Path,
    *,
    training_sha256: str,
    config_sha256: str,
    upstream_sha: str,
    created_at: str,
) -> pd.DataFrame:
    """Refit each frozen cumulative feature set on train and evaluate validation."""
    from trustdepth3d.pipelines.fit import sha256_file

    if sha256_file(train_table_path) != training_sha256:
        raise ValueError("training table SHA mismatch before ablation fit")
    train = pd.read_parquet(train_table_path)
    validation = attach_aligned_abs_log_error(
        pd.read_parquet(validation_table_path),
        validation_table_path.with_name("validation-raw.parquet"),
    )
    _validate_evaluation_table(train, "train")
    _validate_evaluation_table(validation, "validation")
    labels = train["bad_label"].to_numpy(dtype=np.bool_)
    weights = train["sample_weight"].to_numpy(dtype=np.float64)
    rows: list[pd.DataFrame] = []
    for count, feature_names in enumerate(ABLATION_FEATURE_SETS, start=1):
        model = fit_calibrated_logistic(
            train.loc[:, list(feature_names)].to_numpy(dtype=np.float32),
            labels,
            weights,
            feature_names=feature_names,
            training_sha256=training_sha256,
            config_sha256=config_sha256,
            upstream_sha=upstream_sha,
            created_at=created_at,
        )
        model_path = models_dir / f"ablation-{count}.joblib"
        _atomic_joblib(model, model_path)
        name = f"ablation-{count}"
        summary, _ = evaluate_scorers(
            validation, {name: AblationRiskScorer(name, model)}, split="validation"
        )
        summary["feature_count"] = count
        summary["feature_names"] = "+".join(feature_names)
        summary["model_path"] = str(model_path)
        rows.append(summary)
    result = pd.concat(rows, ignore_index=True)
    _atomic_csv(result, output_path)
    return result


def bootstrap_metric_differences(
    per_sequence: pd.DataFrame,
    *,
    proposed: str,
    baseline: str,
    samples: int,
    seed: int,
) -> dict[str, object]:
    """Bootstrap proposed-minus-baseline AUSE/ECE over whole sequences."""
    if isinstance(samples, bool) or not isinstance(samples, int) or samples <= 0:
        raise ValueError("samples must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    required = {"method", "sequence", "AUSE", "ECE"}
    if not isinstance(per_sequence, pd.DataFrame) or required - set(per_sequence.columns):
        raise ValueError("per-sequence metrics schema mismatch")
    proposed_rows = per_sequence[per_sequence["method"] == proposed].set_index("sequence")
    baseline_rows = per_sequence[per_sequence["method"] == baseline].set_index("sequence")
    sequences = tuple(sorted(set(proposed_rows.index) & set(baseline_rows.index)))
    if not sequences or set(proposed_rows.index) != set(baseline_rows.index):
        raise ValueError("proposed and baseline must have identical non-empty sequence sets")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(sequences), size=(samples, len(sequences)))
    metrics: dict[str, dict[str, float]] = {}
    for metric in ("AUSE", "ECE"):
        differences = np.array(
            [
                float(proposed_rows.loc[sequence, metric])
                - float(baseline_rows.loc[sequence, metric])
                for sequence in sequences
            ],
            dtype=np.float64,
        )
        bootstrap_means = differences[indices].mean(axis=1)
        metrics[metric] = {
            "mean_difference": float(differences.mean()),
            "ci95_lower": float(np.quantile(bootstrap_means, 0.025)),
            "ci95_upper": float(np.quantile(bootstrap_means, 0.975)),
        }
    return {
        "proposed": proposed,
        "baseline": baseline,
        "samples": samples,
        "seed": seed,
        "sequences": list(sequences),
        "metrics": metrics,
    }


def finalize_validation_selection(
    original_summary_path: Path,
    corrected_summary_path: Path,
    corrected_per_sequence_path: Path,
    validation_table_path: Path,
    final_model_path: Path,
    train_table_path: Path,
    config_path: Path,
    sensitivity_registry_path: Path,
    *,
    bootstrap_output: Path,
    goal_output: Path,
    frozen_output: Path,
    sensitivity_validation_output: Path,
    samples: int = 2000,
    seed: int = 20260727,
    frozen_date: str = "2026-08-01",
) -> dict[str, object]:
    """Verify the corrected validation choice and atomically freeze its provenance."""
    from trustdepth3d.pipelines.fit import sha256_file

    original = pd.read_csv(original_summary_path)
    corrected = pd.read_csv(corrected_summary_path)
    per_sequence = pd.read_csv(corrected_per_sequence_path)
    original_goal = check_validation_goal(original)
    corrected_goal = check_validation_goal(corrected)
    if original_goal["passed"] is not False or corrected_goal["passed"] is not True:
        raise ValueError("expected original failure and corrected validation success")
    macro = corrected[corrected["aggregation"] == "macro_mean"].set_index("method")
    nonlearning = ["raw-confidence", "raw-percentile", "tta-only"]
    baseline = str(macro.loc[nonlearning, "AUSE"].astype(float).idxmin())
    bootstrap = bootstrap_metric_differences(
        per_sequence,
        proposed="proposed-logistic",
        baseline=baseline,
        samples=samples,
        seed=seed,
    )
    write_json_artifact(bootstrap, bootstrap_output)
    goal: dict[str, object] = {
        "schema_version": 1,
        "split": "validation",
        "test_split_used": False,
        "original": original_goal,
        "corrected": corrected_goal,
        "correction": {
            "reason": "six-feature model exceeded the maximum validation AUROC drop",
            "allowed_action": "delete problematic trailing features only",
            "selected_feature_count": 3,
            "removed_features": list(FEATURE_NAMES[3:]),
        },
        "bootstrap_path": str(bootstrap_output),
    }
    write_json_artifact(goal, goal_output)

    model = joblib.load(final_model_path)
    if not isinstance(model, CalibratedRiskModel) or model.feature_names != FEATURE_NAMES[:3]:
        raise TypeError("final corrected model must use the first three frozen features")
    if model.training_sha256 != sha256_file(train_table_path):
        raise ValueError("final model training SHA mismatch")
    validation = pd.read_parquet(validation_table_path)
    _validate_evaluation_table(validation, "validation")
    sensitivity_registry = json.loads(
        sensitivity_registry_path.read_text(encoding="utf-8")
    )
    sensitivity_rows: list[dict[str, object]] = []
    for entry in sensitivity_registry.get("models", []):
        path = Path(str(entry["model_path"]))
        if sha256_file(path) != entry["model_sha256"]:
            raise ValueError("sensitivity model SHA mismatch")
        sensitivity_model = joblib.load(path)
        if not isinstance(sensitivity_model, CalibratedRiskModel):
            raise TypeError("invalid sensitivity model artifact")
        matrix = validation.loc[:, list(sensitivity_model.feature_names)].to_numpy(
            dtype=np.float32
        )
        probabilities = sensitivity_model.predict_bad_probability(
            matrix, feature_names=sensitivity_model.feature_names
        )
        if not np.isfinite(probabilities).all() or np.any(
            (probabilities < 0) | (probabilities > 1)
        ):
            raise ValueError("sensitivity validation probabilities are invalid")
        sensitivity_rows.append(
            {
                "label_name": entry["label_name"],
                "model_sha256": entry["model_sha256"],
                "rows": len(probabilities),
                "finite": True,
                "minimum_probability": float(probabilities.min()),
                "maximum_probability": float(probabilities.max()),
                "mean_probability": float(probabilities.mean(dtype=np.float64)),
            }
        )
    if len(sensitivity_rows) != 2:
        raise ValueError("sensitivity registry must contain exactly two models")
    sensitivity_validation: dict[str, object] = {
        "schema_version": 1,
        "split": "validation",
        "purpose": "finite-output confirmation only; not method selection",
        "test_split_used": False,
        "models": sensitivity_rows,
    }
    write_json_artifact(sensitivity_validation, sensitivity_validation_output)

    frozen: dict[str, object] = {
        "schema_version": 1,
        "method_name": "proposed-logistic",
        "selection": "corrected three-feature train-only logistic model",
        "feature_names": list(model.feature_names),
        "model_path": str(final_model_path),
        "model_sha256": sha256_file(final_model_path),
        "training_table_path": str(train_table_path),
        "training_table_sha256": sha256_file(train_table_path),
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "sensitivity_registry_path": str(sensitivity_registry_path),
        "sensitivity_registry_sha256": sha256_file(sensitivity_registry_path),
        "risk_threshold_strategy": {
            "score": "predicted bad-depth probability",
            "ordering": "descending risk for removal",
            "retained_coverages": [1.0, 0.9, 0.8, 0.7, 0.5],
            "label_threshold": float(np.log(1.25)),
        },
        "validation_goal_path": str(goal_output),
        "validation_bootstrap_path": str(bootstrap_output),
        "frozen_date": frozen_date,
        "test_split_used": False,
        "refit_after_freeze_permitted": False,
    }
    write_json_artifact(frozen, frozen_output)
    return {
        "goal": goal,
        "bootstrap": bootstrap,
        "sensitivity_validation": sensitivity_validation,
        "frozen": frozen,
    }
