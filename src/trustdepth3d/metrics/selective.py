from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from trustdepth3d.data.sampling import sample_valid_pixels
from trustdepth3d.metrics.detection import make_valid_mask, percentile_rank
from trustdepth3d.pipelines.infer import _load_index, build_cache_key, load_complete_cache
from trustdepth3d.viz.curves import save_sparsification_curve


@dataclass(frozen=True)
class SelectiveMetrics:
    aurc: float
    ause: float
    coverage: np.ndarray
    retained_risk: np.ndarray
    oracle_risk: np.ndarray


@dataclass(frozen=True)
class ConfidenceAuditResult:
    total: int
    succeeded: int
    failed: int
    exit_code: int


def _validated_vector(values: object, name: str, *, nonnegative: bool = False) -> np.ndarray:
    if not isinstance(values, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if values.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.number):
        raise TypeError(f"{name} must be real numeric")
    if np.issubdtype(values.dtype, np.complexfloating):
        raise TypeError(f"{name} must be real numeric")
    numeric = values.astype(np.float64, copy=False)
    if not np.isfinite(numeric).all():
        raise ValueError(f"{name} must be finite")
    if nonnegative and np.any(numeric < 0.0):
        raise ValueError(f"{name} must be non-negative")
    return numeric


def _prefix_mean(values: np.ndarray, order: np.ndarray) -> np.ndarray:
    return np.cumsum(values[order], dtype=np.float64) / np.arange(1, values.size + 1, dtype=np.float64)


def risk_coverage_curve(errors: np.ndarray, risk_scores: np.ndarray) -> SelectiveMetrics:
    """Measure retained absolute-log-depth error after stable low-risk prefix selection."""
    checked_errors = _validated_vector(errors, "errors", nonnegative=True)
    checked_scores = _validated_vector(risk_scores, "risk_scores")
    if checked_errors.shape != checked_scores.shape:
        raise ValueError("errors and risk_scores must have equal length")

    coverage = np.arange(1, checked_errors.size + 1, dtype=np.float64) / checked_errors.size
    retained_risk = _prefix_mean(checked_errors, np.argsort(checked_scores, kind="stable"))
    oracle_risk = _prefix_mean(checked_errors, np.argsort(checked_errors, kind="stable"))
    aurc = float(np.trapezoid(retained_risk, coverage))
    oracle_area = float(np.trapezoid(oracle_risk, coverage))
    ause = aurc - oracle_area
    if ause < -1e-12:
        raise ValueError("AUSE is negative; risk-coverage implementation is inconsistent")
    ause = max(ause, 0.0)
    return SelectiveMetrics(aurc, float(ause), coverage, retained_risk, oracle_risk)


def validate_confidence_artifact_paths(output_path: Path, figure_path: Path) -> None:
    """Reject aliases and stale report destinations before touching cache or configuration."""
    if output_path.resolve(strict=False) == figure_path.resolve(strict=False):
        raise ValueError("output and figure paths must differ")
    if output_path.exists() or output_path.is_symlink():
        raise ValueError("output path must be fresh")
    if figure_path.exists() or figure_path.is_symlink():
        raise ValueError("figure path must be fresh")


def _temporary_artifact_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.stem}.", suffix=f"{path.suffix}.tmp", dir=path.parent, delete=False
    ) as temporary:
        return Path(temporary.name)


def _atomic_write_text(path: Path, contents: str) -> None:
    temporary = _temporary_artifact_path(path)
    try:
        temporary.write_text(contents, encoding="utf-8")
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _downsample_curve(metrics: SelectiveMetrics) -> tuple[np.ndarray, np.ndarray]:
    size = metrics.coverage.size
    if size <= 1001:
        return metrics.coverage, metrics.retained_risk
    indices = np.unique(np.linspace(0, size - 1, 1001, dtype=np.int64))
    return metrics.coverage[indices], metrics.retained_risk[indices]


def audit_confidence_index(
    index_path: Path,
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    resolution_level: int,
    dtype: str,
    output_path: Path,
    figure_path: Path,
    split: str,
    min_depth_m: float,
    max_depth_m: float,
    log_error_threshold: float,
    seed: int,
    max_pixels_per_frame: int,
) -> ConfidenceAuditResult:
    """Audit cached raw confidence sparsification without inference, fit, or direction selection."""
    validate_confidence_artifact_paths(output_path, figure_path)
    rows = _load_index(index_path, split)
    if not (np.isfinite(min_depth_m) and np.isfinite(max_depth_m) and 0.0 < min_depth_m <= max_depth_m):
        raise ValueError("min_depth_m and max_depth_m must satisfy 0 < min <= max")
    if not np.isfinite(log_error_threshold) or log_error_threshold < 0.0:
        raise ValueError("log_error_threshold must be finite and non-negative")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be a non-boolean integer")
    if isinstance(max_pixels_per_frame, bool) or not isinstance(max_pixels_per_frame, int) or max_pixels_per_frame <= 0:
        raise ValueError("max_pixels_per_frame must be a positive integer")

    errors: list[np.ndarray] = []
    raw_scores: list[np.ndarray] = []
    percentile_scores: list[np.ndarray] = []
    failures: list[dict[str, object]] = []
    per_frame: list[dict[str, object]] = []
    for number, row in enumerate(rows):
        try:
            rgb_path = Path(str(row["rgb_path"]))
            intrinsics = np.asarray(row["intrinsics"], dtype=np.float32)
            identity = build_cache_key(rgb_path, intrinsics, upstream_sha, repo_id, resolution_level, dtype)
            cached = load_complete_cache(cache_root / "base" / identity.digest)
            if cached is None:
                raise ValueError("missing or invalid complete cache")
            if cached.metadata.get("cache_key") != identity.digest or cached.metadata.get("cache_identity") != identity.payload:
                raise ValueError("cache identity mismatch")
            raw_gt = cv2.imread(str(row["depth_path"]), cv2.IMREAD_UNCHANGED)
            if raw_gt is None or raw_gt.dtype != np.uint16:
                raise ValueError("TUM depth image must be uint16")
            gt_m = raw_gt.astype(np.float32) / 5000.0
            gt_m[raw_gt == 0] = np.nan
            if cached.depth_m.shape != gt_m.shape:
                raise ValueError("prediction/GT shape mismatch")
            valid_mask = make_valid_mask(cached.depth_m, gt_m, min_depth_m, max_depth_m)
            coordinates = sample_valid_pixels(
                valid_mask,
                max_pixels_per_frame,
                int(seed),
                f"{row['sequence']}:{float(row['timestamp_s']):.9f}",
            )
            if coordinates.size == 0:
                raise ValueError("zero valid sampled pixels")
            percentile = percentile_rank(cached.raw_confidence, valid_mask)
            y, x = coordinates[:, 0], coordinates[:, 1]
            selected_errors = np.abs(np.log(cached.depth_m[y, x]) - np.log(gt_m[y, x])).astype(np.float64)
            errors.append(selected_errors)
            raw_scores.append(cached.raw_confidence[y, x].astype(np.float64, copy=False))
            percentile_scores.append(percentile[y, x])
            per_frame.append(
                {
                    "frame_id": f"{number:04d}-{identity.digest[:12]}",
                    "cache_key": identity.digest,
                    "valid_pixels": int(valid_mask.sum()),
                    "sampled_pixels": int(coordinates.shape[0]),
                }
            )
        except Exception as exc:  # noqa: BLE001 - preserve every cache/GT failure in the audit payload.
            failures.append({"frame_index": number, "error": str(exc), "row": row})

    audit_failures: list[str] = []
    if not rows:
        audit_failures.append("sampled index is empty")
    if rows and not errors:
        audit_failures.append("zero sampled pixels")
    methods: dict[str, dict[str, float]] = {}
    figure_promoted = False
    if not failures and not audit_failures:
        pooled_errors = np.concatenate(errors)
        pooled_raw = np.concatenate(raw_scores)
        pooled_percentile = np.concatenate(percentile_scores)
        random_scores = np.random.default_rng(int(seed)).random(pooled_errors.size)
        computed = {
            "random": risk_coverage_curve(pooled_errors, random_scores),
            "raw": risk_coverage_curve(pooled_errors, pooled_raw),
            "percentile": risk_coverage_curve(pooled_errors, pooled_percentile),
            "oracle": risk_coverage_curve(pooled_errors, pooled_errors),
        }
        methods = {
            name: {"aurc": metric.aurc, **({} if name == "oracle" else {"ause": metric.ause})}
            for name, metric in computed.items()
        }
        plot_curves = {name: _downsample_curve(metric) for name, metric in computed.items()}
        save_sparsification_curve(plot_curves, figure_path, f"Risk-coverage sparsification — {split} only")
        figure_promoted = True

    payload = {
        "split": split,
        "cache_identity": {
            "upstream_sha": upstream_sha,
            "repo_id": repo_id,
            "resolution_level": resolution_level,
            "dtype": dtype,
        },
        "min_depth_m": float(min_depth_m),
        "max_depth_m": float(max_depth_m),
        "log_error_threshold": float(log_error_threshold),
        "score_orientation": "upstream_raw_unoriented",
        "direction_source": "train_only_rule_deferred_to_day13",
        "calibrator_fitted": False,
        "sampling": {"seed": int(seed), "max_pixels_per_frame": max_pixels_per_frame},
        "total_frames": len(rows),
        "succeeded_frames": len(per_frame),
        "failed_frames": len(failures),
        "sampled_pixels": int(sum(values.size for values in errors)),
        "per_frame": per_frame,
        "methods": methods,
        "failures": failures,
        "audit_failures": audit_failures,
    }
    try:
        _atomic_write_text(output_path, json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")
    except BaseException:
        if figure_promoted:
            figure_path.unlink(missing_ok=True)
        raise
    return ConfidenceAuditResult(len(rows), len(per_frame), len(failures), int(bool(failures) or bool(audit_failures)))
