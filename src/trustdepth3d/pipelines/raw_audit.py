from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from trustdepth3d.metrics.detection import compute_detection_metrics
from trustdepth3d.metrics.selective import risk_coverage_curve
from trustdepth3d.pipelines.build_table import RAW_TABLE_COLUMNS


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


def _save_figure(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".png.tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, dpi=150, format="png")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
        plt.close(figure)


def _method_metrics(
    labels: np.ndarray, errors: np.ndarray, scores: np.ndarray
) -> dict[str, float | int]:
    detection = compute_detection_metrics(labels, scores)
    selective = risk_coverage_curve(errors, scores)
    return {
        "auroc": detection.auroc,
        "auprc": detection.auprc,
        "prevalence": detection.prevalence,
        "pixels": detection.pixels,
        "aurc": selective.aurc,
        "ause": selective.ause,
    }


def _equal_frequency_bins(
    values: np.ndarray, labels: np.ndarray, bins: int
) -> list[dict[str, float | int]]:
    partitions = np.array_split(np.argsort(values, kind="stable"), min(bins, len(values)))
    return [
        {
            "mean_score": float(np.mean(values[indices], dtype=np.float64)),
            "bad_rate": float(np.mean(labels[indices], dtype=np.float64)),
            "count": len(indices),
        }
        for indices in partitions
    ]


def _spearman(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    rho, p_value = stats.spearmanr(left, right)
    if not np.isfinite((rho, p_value)).all():
        raise ValueError("image-level Spearman correlation is undefined")
    return {"rho": float(rho), "p_value": float(p_value)}


def audit_raw_table(
    table_path: Path,
    report_path: Path,
    metrics_path: Path,
    figures_root: Path,
    *,
    split: str,
) -> dict[str, object]:
    """Audit single-image ordering and cross-image raw-score comparability."""
    table = pd.read_parquet(table_path)
    if tuple(table.columns) != RAW_TABLE_COLUMNS:
        raise ValueError("raw table schema mismatch")
    if table.empty or set(table["split"].astype(str).unique()) != {split}:
        raise ValueError("raw table split mismatch or empty table")
    numeric_columns = (
        "timestamp_s",
        "abs_log_error",
        "raw_confidence",
        "raw_risk",
        "raw_percentile",
    )
    if not np.isfinite(table.loc[:, numeric_columns].to_numpy(dtype=np.float64)).all():
        raise ValueError("raw audit table contains non-finite values")
    labels = table["bad_label"].to_numpy(dtype=np.bool_)
    errors = table["abs_log_error"].to_numpy(dtype=np.float64)
    raw_risk = table["raw_risk"].to_numpy(dtype=np.float64)
    percentile = table["raw_percentile"].to_numpy(dtype=np.float64)
    global_metrics = {
        "raw_risk": _method_metrics(labels, errors, raw_risk),
        "raw_percentile": _method_metrics(labels, errors, percentile),
    }

    percentile_bin_ids = np.clip(
        np.ceil(percentile * 10.0 - 1e-6).astype(np.int64), 1, 10
    )
    within_bins: list[dict[str, float | int]] = []
    for bin_number in range(1, 11):
        selected = percentile_bin_ids == bin_number
        if not np.any(selected):
            raise ValueError("one or more within-image percentile bins are empty")
        within_bins.append(
            {
                "bin": bin_number,
                "mean_percentile": float(np.mean(percentile[selected], dtype=np.float64)),
                "bad_rate": float(np.mean(labels[selected], dtype=np.float64)),
                "count": int(selected.sum()),
            }
        )
    raw_bins = _equal_frequency_bins(raw_risk, labels, 20)

    frame_rows: list[dict[str, object]] = []
    for (sequence, timestamp), frame in table.groupby(
        ["sequence", "timestamp_s"], sort=True, observed=True
    ):
        frame_raw = frame["raw_risk"].to_numpy(dtype=np.float64)
        frame_rows.append(
            {
                "sequence": str(sequence),
                "timestamp_s": float(timestamp),
                "raw_median": float(np.median(frame_raw)),
                "raw_p90": float(np.percentile(frame_raw, 90)),
                "bad_rate": float(frame["bad_label"].mean()),
                "mean_abs_log_error": float(frame["abs_log_error"].mean()),
            }
        )
    frame_table = pd.DataFrame(frame_rows)
    image_correlations = {
        "raw_median_vs_bad_rate": _spearman(
            frame_table["raw_median"].to_numpy(), frame_table["bad_rate"].to_numpy()
        ),
        "raw_p90_vs_bad_rate": _spearman(
            frame_table["raw_p90"].to_numpy(), frame_table["bad_rate"].to_numpy()
        ),
        "raw_median_vs_mean_error": _spearman(
            frame_table["raw_median"].to_numpy(),
            frame_table["mean_abs_log_error"].to_numpy(),
        ),
    }

    sequence_rows: list[dict[str, object]] = []
    for sequence, sequence_table in table.groupby("sequence", sort=True, observed=True):
        values = sequence_table["raw_risk"].to_numpy(dtype=np.float64)
        sequence_rows.append(
            {
                "sequence": str(sequence),
                "frames": int(sequence_table["timestamp_s"].nunique()),
                "pixels": len(sequence_table),
                "raw_p10": float(np.percentile(values, 10)),
                "raw_p50": float(np.percentile(values, 50)),
                "raw_p90": float(np.percentile(values, 90)),
                "raw_iqr": float(np.percentile(values, 75) - np.percentile(values, 25)),
                "bad_rate": float(sequence_table["bad_label"].mean()),
                "mean_abs_log_error": float(sequence_table["abs_log_error"].mean()),
            }
        )

    curve_figure, curve_axes = plt.subplots(1, 2, figsize=(11, 4))
    curve_axes[0].plot(
        [float(item["mean_percentile"]) for item in within_bins],
        [float(item["bad_rate"]) for item in within_bins],
        marker="o",
    )
    curve_axes[0].set(xlabel="within-image raw percentile", ylabel="bad-depth rate")
    curve_axes[0].set_title(f"{split}: single-image ranking")
    curve_axes[1].plot(
        [float(item["mean_score"]) for item in raw_bins],
        [float(item["bad_rate"]) for item in raw_bins],
        marker="o",
    )
    curve_axes[1].set(xlabel="cross-image raw risk", ylabel="bad-depth rate")
    curve_axes[1].set_title(f"{split}: cross-image comparability")
    curve_figure.tight_layout()
    _save_figure(curve_figure, figures_root / "raw-score-error-curves.png")

    labels_sequence = [str(item["sequence"]) for item in sequence_rows]
    drift_figure, drift_axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    medians = np.array([float(item["raw_p50"]) for item in sequence_rows])
    lower = medians - np.array([float(item["raw_p10"]) for item in sequence_rows])
    upper = np.array([float(item["raw_p90"]) for item in sequence_rows]) - medians
    drift_axes[0].errorbar(
        np.arange(len(sequence_rows)), medians, yerr=np.vstack([lower, upper]), fmt="o"
    )
    drift_axes[0].set_ylabel("raw risk P50 (P10–P90)")
    drift_axes[1].bar(
        np.arange(len(sequence_rows)),
        [float(item["bad_rate"]) for item in sequence_rows],
    )
    drift_axes[1].set_ylabel("bad-depth rate")
    drift_axes[1].set_xticks(np.arange(len(sequence_rows)), labels_sequence, rotation=20)
    drift_figure.tight_layout()
    _save_figure(drift_figure, figures_root / "raw-sequence-drift.png")

    result: dict[str, object] = {
        "schema_version": 1,
        "split": split,
        "rows": len(table),
        "frames": len(frame_table),
        "sequences": sequence_rows,
        "global": global_metrics,
        "within_image_percentile_bins": within_bins,
        "cross_image_raw_bins": raw_bins,
        "image_correlations": image_correlations,
        "figures": {
            "score_error_curves": str(figures_root / "raw-score-error-curves.png"),
            "sequence_drift": str(figures_root / "raw-sequence-drift.png"),
        },
    }
    _atomic_text(
        metrics_path,
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n",
    )
    report_lines = [
        "# Raw confidence cross-image audit",
        "",
        f"- Split: `{split}`",
        f"- Rows / frames: {len(table):,} / {len(frame_table)}",
        (
            "- single-image ranking (raw percentile): "
            f"AUROC {global_metrics['raw_percentile']['auroc']:.6f}, "
            f"AUSE {global_metrics['raw_percentile']['ause']:.6f}"
        ),
        (
            "- cross-image comparability (oriented raw risk): "
            f"AUROC {global_metrics['raw_risk']['auroc']:.6f}, "
            f"AUSE {global_metrics['raw_risk']['ause']:.6f}"
        ),
        "",
        "## Image-level correlations",
        "",
        "| comparison | Spearman rho | p-value |",
        "|---|---:|---:|",
    ]
    report_lines.extend(
        f"| {name} | {values['rho']:.6f} | {values['p_value']:.6g} |"
        for name, values in image_correlations.items()
    )
    report_lines.extend(
        [
            "",
            "## Cross-sequence distribution",
            "",
            "| sequence | frames | pixels | raw P10 | raw P50 | raw P90 | IQR | bad rate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    report_lines.extend(
        (
            f"| {item['sequence']} | {item['frames']} | {item['pixels']} | "
            f"{item['raw_p10']:.6f} | {item['raw_p50']:.6f} | {item['raw_p90']:.6f} | "
            f"{item['raw_iqr']:.6f} | {item['bad_rate']:.6f} |"
        )
        for item in sequence_rows
    )
    report_lines.extend(
        [
            "",
            "The percentile curve measures within-image ordering; the raw-risk curve and",
            "sequence distributions measure cross-image comparability. Neither is treated as",
            "a calibrated probability in this audit.",
            "",
        ]
    )
    _atomic_text(report_path, "\n".join(report_lines))
    return result
