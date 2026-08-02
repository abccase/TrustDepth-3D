from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from trustdepth3d.calibration.isotonic import EmpiricalCDFScorer, fit_isotonic_risk
from trustdepth3d.calibration.logistic import fit_calibrated_logistic
from trustdepth3d.features.pixel_features import FEATURE_NAMES
from trustdepth3d.pipelines.build_table import FEATURE_TABLE_COLUMNS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_text(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(contents, encoding="utf-8")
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


def _validate_training_table(table: pd.DataFrame) -> None:
    if table.empty or tuple(table.columns) != FEATURE_TABLE_COLUMNS:
        raise ValueError("training table schema mismatch or empty table")
    split_values = set(table["split"].astype(str).unique())
    if split_values != {"train"}:
        raise ValueError(f"fit-logistic requires only the train split; found {sorted(split_values)}")
    if table["bad_label"].dtype != np.bool_ or set(table["bad_label"].unique()) != {False, True}:
        raise ValueError("training table labels must be boolean and contain both classes")
    matrix = table.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    weights = table["sample_weight"].to_numpy(dtype=np.float64)
    if not np.isfinite(matrix).all() or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("training features and sample weights must be finite and weights positive")


def fit_logistic_table(
    train_table: Path,
    output_path: Path,
    metrics_output: Path,
    *,
    config_path: Path,
    upstream_sha_file: Path,
    created_at: str | None = None,
) -> dict[str, object]:
    """Fit and serialize the proposed train-only logistic probability model."""
    table = pd.read_parquet(train_table)
    _validate_training_table(table)
    training_sha = sha256_file(train_table)
    config_sha = sha256_file(config_path)
    upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
    if not upstream_sha:
        raise ValueError("pinned upstream SHA file is empty")
    timestamp = created_at or datetime.now(UTC).isoformat()
    matrix = table.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    labels = table["bad_label"].to_numpy(dtype=np.bool_)
    weights = table["sample_weight"].to_numpy(dtype=np.float64)
    model = fit_calibrated_logistic(
        matrix,
        labels,
        weights,
        feature_names=FEATURE_NAMES,
        training_sha256=training_sha,
        config_sha256=config_sha,
        upstream_sha=upstream_sha,
        created_at=timestamp,
    )
    probabilities = model.predict_bad_probability(matrix, feature_names=FEATURE_NAMES)
    positive_mean = float(np.average(probabilities[labels], weights=weights[labels]))
    negative_mean = float(np.average(probabilities[~labels], weights=weights[~labels]))
    probability_std = float(np.std(probabilities, dtype=np.float64))
    if probability_std <= 0 or positive_mean <= negative_mean:
        raise ValueError("train-only probability self-check failed")
    classifier = model.pipeline.named_steps["classifier"]
    coefficients = np.asarray(classifier.coef_, dtype=np.float64).reshape(-1)
    order = np.argsort(-np.abs(coefficients), kind="stable")
    ranks = np.empty(len(coefficients), dtype=np.int64)
    ranks[order] = np.arange(1, len(coefficients) + 1)
    coefficient_rows = [
        {
            "feature": name,
            "coefficient": float(coefficients[index]),
            "absolute_rank": int(ranks[index]),
        }
        for index, name in enumerate(FEATURE_NAMES)
    ]
    result: dict[str, object] = {
        "schema_version": 1,
        "method": "proposed-logistic",
        "split": "train",
        "test_split_used": False,
        "rows": len(table),
        "positive_labels": int(labels.sum()),
        "negative_labels": int((~labels).sum()),
        "feature_names": list(FEATURE_NAMES),
        "training_sha256": training_sha,
        "config_sha256": config_sha,
        "upstream_sha": upstream_sha,
        "created_at": timestamp,
        "sklearn_version": model.sklearn_version,
        "converged": True,
        "iterations": int(np.max(classifier.n_iter_)),
        "positive_mean_probability": positive_mean,
        "negative_mean_probability": negative_mean,
        "probability_std": probability_std,
        "coefficients": coefficient_rows,
        "coefficient_interpretation": "standardized model parameters; not causal importance",
    }
    _atomic_joblib(model, output_path)
    _atomic_text(metrics_output, json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return result


def fit_isotonic_table(train_table: Path, output_path: Path) -> dict[str, object]:
    """Fit and save train-only isotonic and empirical-CDF baseline states."""
    table = pd.read_parquet(train_table)
    _validate_training_table(table)
    training_sha = sha256_file(train_table)
    labels = table["bad_label"].to_numpy(dtype=np.bool_)
    weights = table["sample_weight"].to_numpy(dtype=np.float64)
    raw_values = table["raw_risk"].to_numpy(dtype=np.float64)
    tta_values = table["tta_log_std"].to_numpy(dtype=np.float64)
    isotonic = fit_isotonic_risk(
        raw_values, labels, weights, training_sha256=training_sha
    )
    raw_cdf = EmpiricalCDFScorer.fit(
        "raw-confidence", "raw_risk", raw_values, training_sha256=training_sha
    )
    tta_cdf = EmpiricalCDFScorer.fit(
        "tta-only", "tta_log_std", tta_values, training_sha256=training_sha
    )
    raw_path = output_path.parent / "raw-cdf.joblib"
    tta_path = output_path.parent / "tta-cdf.joblib"
    _atomic_joblib(isotonic, output_path)
    _atomic_joblib(raw_cdf, raw_path)
    _atomic_joblib(tta_cdf, tta_path)
    return {
        "rows": len(table),
        "training_sha256": training_sha,
        "outputs": {
            "isotonic-raw": str(output_path),
            "raw-confidence": str(raw_path),
            "tta-only": str(tta_path),
        },
        "test_split_used": False,
    }


def fit_sensitivity_models(
    train_feature_table: Path,
    train_raw_table: Path,
    output_dir: Path,
    registry_path: Path,
    *,
    feature_names: tuple[str, ...],
    config_path: Path,
    upstream_sha_file: Path,
    created_at: str | None = None,
) -> dict[str, object]:
    """Relabel aligned train rows at the two preregistered sensitivity thresholds."""
    if not feature_names or any(name not in FEATURE_NAMES for name in feature_names):
        raise ValueError("sensitivity feature names must be a non-empty frozen subset")
    features = pd.read_parquet(train_feature_table)
    _validate_training_table(features)
    raw = pd.read_parquet(train_raw_table)
    identity_columns = ("sequence", "split", "timestamp_s", "pixel_y", "pixel_x")
    required_raw = {*identity_columns, "abs_log_error"}
    if raw.empty or required_raw - set(raw.columns):
        raise ValueError("raw train table schema mismatch")
    if set(raw["split"].astype(str).unique()) != {"train"}:
        raise ValueError("sensitivity labels require only the train split")
    if len(raw) != len(features):
        raise ValueError("raw and feature train tables have different row counts")
    for name in identity_columns:
        left = features[name].to_numpy()
        right = raw[name].to_numpy()
        if not np.array_equal(left, right):
            raise ValueError(f"raw and feature train row identity mismatch: {name}")
    errors = raw["abs_log_error"].to_numpy(dtype=np.float64)
    if not np.isfinite(errors).all() or np.any(errors < 0):
        raise ValueError("raw train absolute log errors must be finite and non-negative")
    training_sha = sha256_file(train_feature_table)
    raw_training_sha = sha256_file(train_raw_table)
    config_sha = sha256_file(config_path)
    upstream_sha = upstream_sha_file.read_text(encoding="utf-8").strip()
    if not upstream_sha:
        raise ValueError("pinned upstream SHA file is empty")
    timestamp = created_at or datetime.now(UTC).isoformat()
    matrix = features.loc[:, list(feature_names)].to_numpy(dtype=np.float32)
    weights = features["sample_weight"].to_numpy(dtype=np.float64)
    entries: list[dict[str, object]] = []
    for label_name, threshold in (
        ("log1p10", float(np.log(1.10))),
        ("log1p5625", float(np.log(1.25**2))),
    ):
        labels = errors > threshold
        if set(np.unique(labels)) != {False, True}:
            raise ValueError(f"sensitivity labels contain one class: {label_name}")
        model = fit_calibrated_logistic(
            matrix,
            labels,
            weights,
            feature_names=feature_names,
            training_sha256=training_sha,
            config_sha256=config_sha,
            upstream_sha=upstream_sha,
            created_at=timestamp,
        )
        model_path = output_dir / f"sensitivity-{label_name}.joblib"
        _atomic_joblib(model, model_path)
        entries.append(
            {
                "label_name": label_name,
                "label_threshold": threshold,
                "positive_labels": int(labels.sum()),
                "negative_labels": int((~labels).sum()),
                "feature_names": list(feature_names),
                "model_path": str(model_path),
                "model_sha256": sha256_file(model_path),
            }
        )
    registry: dict[str, object] = {
        "schema_version": 1,
        "split": "train",
        "test_split_used": False,
        "created_at": timestamp,
        "training_sha256": training_sha,
        "raw_training_sha256": raw_training_sha,
        "config_sha256": config_sha,
        "upstream_sha": upstream_sha,
        "models": entries,
    }
    _atomic_text(
        registry_path,
        json.dumps(registry, sort_keys=True, indent=2, allow_nan=False) + "\n",
    )
    return registry
