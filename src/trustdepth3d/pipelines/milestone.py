from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from trustdepth3d.metrics.calibration import compute_calibration_metrics
from trustdepth3d.viz.curves import save_reliability_diagram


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


def _finite_metric(mapping: object, name: str) -> float:
    if not isinstance(mapping, dict) or name not in mapping:
        raise ValueError(f"missing audit metric: {name}")
    value = float(mapping[name])
    if not np.isfinite(value):
        raise ValueError(f"audit metric must be finite: {name}")
    return value


def generate_m2_report(
    train_table_path: Path,
    validation_table_path: Path,
    validation_audit_path: Path,
    report_path: Path,
    metrics_path: Path,
    reliability_figure_path: Path,
) -> dict[str, object]:
    """Generate the preregistered M2 decision without reading the test split."""
    train = pd.read_parquet(train_table_path, columns=["raw_risk"])
    validation = pd.read_parquet(
        validation_table_path, columns=["sequence", "raw_risk", "bad_label"]
    )
    if train.empty or validation.empty:
        raise ValueError("M2 train and validation tables must be non-empty")
    train_risk = train["raw_risk"].to_numpy(dtype=np.float64)
    validation_risk = validation["raw_risk"].to_numpy(dtype=np.float64)
    labels = validation["bad_label"].to_numpy(dtype=np.bool_)
    if not (
        np.isfinite(train_risk).all()
        and np.isfinite(validation_risk).all()
        and np.any(labels)
        and np.any(~labels)
    ):
        raise ValueError("M2 tables require finite risk and both validation classes")
    train_min = float(np.min(train_risk))
    train_max = float(np.max(train_risk))
    if train_max <= train_min:
        raise ValueError("train raw risk range must be nonzero")
    pseudo_probability = np.clip(
        (validation_risk - train_min) / (train_max - train_min), 0.0, 1.0
    )
    calibration = compute_calibration_metrics(labels, pseudo_probability, n_bins=15)
    save_reliability_diagram(
        calibration.bins,
        reliability_figure_path,
        "M2 validation diagnostic pseudo-probability",
    )

    audit = json.loads(validation_audit_path.read_text(encoding="utf-8"))
    if not isinstance(audit, dict) or not isinstance(audit.get("global"), dict):
        raise TypeError("validation raw audit schema mismatch")
    global_metrics = audit["global"]
    raw_metrics = global_metrics.get("raw_risk")
    percentile_metrics = global_metrics.get("raw_percentile")
    raw_auroc = _finite_metric(raw_metrics, "auroc")
    raw_auprc = _finite_metric(raw_metrics, "auprc")
    raw_aurc = _finite_metric(raw_metrics, "aurc")
    raw_ause = _finite_metric(raw_metrics, "ause")
    percentile_auroc = _finite_metric(percentile_metrics, "auroc")
    percentile_auprc = _finite_metric(percentile_metrics, "auprc")
    percentile_aurc = _finite_metric(percentile_metrics, "aurc")
    percentile_ause = _finite_metric(percentile_metrics, "ause")

    sequence_audit = audit.get("sequences")
    if not isinstance(sequence_audit, list) or not sequence_audit:
        raise ValueError("validation audit requires sequence rows")
    medians = np.asarray([float(item["raw_p50"]) for item in sequence_audit])
    iqrs = np.asarray([float(item["raw_iqr"]) for item in sequence_audit])
    bad_rates = np.asarray([float(item["bad_rate"]) for item in sequence_audit])
    if not np.isfinite(np.concatenate([medians, iqrs, bad_rates])).all():
        raise ValueError("sequence drift values must be finite")
    median_gap = float(np.max(medians) - np.min(medians))
    reference_iqr = float(np.median(iqrs))
    obvious_median_drift = median_gap > reference_iqr

    per_sequence_calibration: list[dict[str, object]] = []
    for sequence, sequence_table in validation.groupby("sequence", sort=True, observed=True):
        indices = sequence_table.index.to_numpy(dtype=np.int64)
        sequence_metrics = compute_calibration_metrics(
            labels[indices], pseudo_probability[indices], n_bins=15
        )
        per_sequence_calibration.append(
            {
                "sequence": str(sequence),
                "pixels": len(sequence_table),
                "ece": sequence_metrics.ece,
                "brier": sequence_metrics.brier,
                "bad_rate": float(sequence_table["bad_label"].mean()),
            }
        )

    ranking_informative = raw_auroc > 0.6
    probability_curve_deviates = calibration.ece >= 0.03
    if ranking_informative and probability_curve_deviates:
        decision = "CONTINUE_CALIBRATION"
    else:
        raise ValueError(
            "M2 evidence does not unambiguously trigger CONTINUE_CALIBRATION; "
            "SHIFT_ROBUSTNESS requires explicit stage-gate review"
        )
    max_bin_gap = max(
        abs(float(item["mean_probability"]) - float(item["fraction_positive"]))
        for item in calibration.bins
    )
    result: dict[str, object] = {
        "schema_version": 1,
        "milestone": "M2",
        "decision": decision,
        "used_splits": ["train", "validation"],
        "test_split_used": False,
        "validation": {
            "raw_risk": {
                "auroc": raw_auroc,
                "auprc": raw_auprc,
                "aurc": raw_aurc,
                "ause": raw_ause,
            },
            "raw_percentile": {
                "auroc": percentile_auroc,
                "auprc": percentile_auprc,
                "aurc": percentile_aurc,
                "ause": percentile_ause,
            },
            "prevalence": float(np.mean(labels, dtype=np.float64)),
        },
        "diagnostic_pseudo_probability": {
            "mapping": "clip((raw_risk - train_min) / (train_max - train_min), 0, 1)",
            "train_min": train_min,
            "train_max": train_max,
            "ece": calibration.ece,
            "brier": calibration.brier,
            "max_absolute_bin_gap": max_bin_gap,
            "bins": calibration.bins,
            "per_sequence": per_sequence_calibration,
            "formal_method": False,
        },
        "cross_sequence_drift": {
            "raw_median_gap": median_gap,
            "median_within_sequence_iqr": reference_iqr,
            "obvious_by_preregistered_median_vs_iqr_check": obvious_median_drift,
            "bad_rate_min": float(np.min(bad_rates)),
            "bad_rate_max": float(np.max(bad_rates)),
        },
        "decision_checks": {
            "raw_ranking_auroc_gt_0_6": ranking_informative,
            "diagnostic_pseudo_ece_ge_0_03": probability_curve_deviates,
        },
        "figures": {"diagnostic_reliability": str(reliability_figure_path)},
    }
    _atomic_text(
        metrics_path,
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
    )
    report = f"""# M2 Problem Validation

## Decision

`{decision}`

## Evidence

| Check | Validation result | Interpretation |
|---|---:|---|
| Oriented raw-risk AUROC | {raw_auroc:.6f} | Above 0.6; raw confidence retains useful ordering information |
| Raw-percentile AUROC | {percentile_auroc:.6f} | Within-image ranking baseline |
| Oriented raw-risk AUSE | {raw_ause:.6f} | Nonzero gap from the oracle |
| Diagnostic pseudo-probability ECE | {calibration.ece:.6f} | At least 0.03; not an absolute calibrated probability |
| Diagnostic pseudo-probability Brier | {calibration.brier:.6f} | Diagnostic only |
| Maximum reliability-bin gap | {max_bin_gap:.6f} | Curve departs from the ideal diagonal |
| Validation bad-depth prevalence | {float(np.mean(labels)):.6f} | Context for AUROC/AUPRC |

The min-max score is explicitly a **diagnostic pseudo-probability**, fitted only
from the train raw-risk range. It is not a reported calibration method.

## Cross-sequence evidence

- Raw median gap: {median_gap:.6f}
- Median within-sequence IQR: {reference_iqr:.6f}
- Median-vs-IQR drift check: {obvious_median_drift}
- Bad-depth-rate range: {float(np.min(bad_rates)):.6f}–{float(np.max(bad_rates)):.6f}

## Why calibration continues

Raw confidence retains useful validation ranking (AUROC > 0.6), while its
train-range diagnostic probability has ECE >= 0.03 and a visibly non-ideal
reliability curve. This satisfies the preregistered `CONTINUE_CALIBRATION`
condition. The `SHIFT_ROBUSTNESS` branch is not triggered.

## Protocol integrity

- Used splits: train and validation only.
- Test split used: no.
- UniDepthV2 weights and predicted depth remain unchanged.
- Main bad-depth threshold remains `log(1.25)`.
- Negative and sequence-dependent results are retained.
"""
    _atomic_text(report_path, report)
    return result
