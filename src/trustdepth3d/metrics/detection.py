from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

from trustdepth3d.pipelines.infer import _load_index, build_cache_key, load_complete_cache


@dataclass(frozen=True)
class DetectionMetrics:
    auroc: float
    auprc: float
    prevalence: float
    pixels: int


@dataclass(frozen=True)
class DetectionAuditResult:
    total: int
    succeeded: int
    failed: int
    exit_code: int


def _is_real_numeric_or_bool(dtype: np.dtype[object]) -> bool:
    return np.issubdtype(dtype, np.bool_) or (
        np.issubdtype(dtype, np.number) and not np.issubdtype(dtype, np.complexfloating)
    )


def percentile_rank(values: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Return image-internal average percentile ranks for finite valid raw scores."""
    if not isinstance(values, np.ndarray) or not isinstance(valid_mask, np.ndarray):
        raise TypeError("values and valid_mask must be NumPy arrays")
    if values.shape != valid_mask.shape:
        raise ValueError("values and valid_mask must have identical shapes")
    if valid_mask.dtype != np.bool_:
        raise TypeError("valid_mask must be boolean")
    if not _is_real_numeric_or_bool(values.dtype):
        raise TypeError("values must be real numeric or boolean")
    valid_values = values[valid_mask]
    if valid_values.size == 0:
        raise ValueError("at least one valid position required")
    try:
        finite = np.isfinite(valid_values)
    except TypeError as exc:
        raise TypeError("values at valid positions must be finite") from exc
    if not finite.all():
        raise ValueError("values at valid positions must be finite")
    ranks = np.full(values.shape, np.nan, dtype=np.float64)
    ranks[valid_mask] = stats.rankdata(valid_values, method="average") / valid_values.size
    return ranks


def compute_detection_metrics(labels: np.ndarray, scores: np.ndarray) -> DetectionMetrics:
    """Compute bad-depth detection metrics from finite binary labels and scores."""
    if not isinstance(labels, np.ndarray) or not isinstance(scores, np.ndarray):
        raise TypeError("labels and scores must be NumPy arrays")
    if labels.ndim != 1 or scores.ndim != 1:
        raise ValueError("labels and scores must be one-dimensional")
    if labels.shape != scores.shape or labels.size == 0:
        raise ValueError("labels and scores must have equal nonzero length")
    if not _is_real_numeric_or_bool(labels.dtype):
        raise TypeError("labels must be real numeric or boolean")
    if not _is_real_numeric_or_bool(scores.dtype):
        raise TypeError("scores must be real numeric or boolean")
    if not np.isfinite(labels).all() or not np.isfinite(scores).all():
        raise ValueError("labels and scores must be finite")
    if not np.all((labels == 0) | (labels == 1)):
        raise ValueError("labels must be boolean or numeric exact {0, 1}")
    binary_labels = labels.astype(np.float64, copy=False)
    if not (np.any(binary_labels == 0.0) and np.any(binary_labels == 1.0)):
        raise ValueError("both classes required")
    float_scores = scores.astype(np.float64, copy=False)
    auroc = float(roc_auc_score(binary_labels, float_scores))
    auprc = float(average_precision_score(binary_labels, float_scores))
    prevalence = float(np.mean(binary_labels, dtype=np.float64))
    if not np.isfinite((auroc, auprc, prevalence)).all():
        raise ValueError("detection metrics must be finite")
    return DetectionMetrics(auroc, auprc, prevalence, int(labels.size))


def _validate_detection_artifact_paths(output_path: Path, figure_path: Path) -> None:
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


def _write_detection_boxplot(path: Path, per_frame: list[dict[str, object]]) -> None:
    methods = ("raw", "percentile")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axis, metric_name in zip(axes, ("auroc", "auprc"), strict=True):
        distributions = [
            [float(frame[method][metric_name]) for frame in per_frame]  # type: ignore[index]
            for method in methods
        ]
        axis.boxplot(distributions, tick_labels=methods)
        axis.set_ylim(0.0, 1.0)
        axis.set_ylabel(metric_name.upper())
        axis.set_title(f"{metric_name.upper()} — debug only")
    temporary = _temporary_artifact_path(path)
    try:
        figure.tight_layout()
        figure.savefig(temporary, dpi=150, format=path.suffix.removeprefix("."))
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        plt.close(figure)


def audit_detection_index(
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
) -> DetectionAuditResult:
    """Evaluate unoriented upstream raw confidence and image-internal percentiles offline."""
    _validate_detection_artifact_paths(output_path, figure_path)
    rows = _load_index(index_path, split)
    minimum = _finite_real(min_depth_m, "min_depth_m")
    maximum = _finite_real(max_depth_m, "max_depth_m")
    if minimum <= 0 or minimum > maximum:
        raise ValueError("min_depth_m and max_depth_m must satisfy 0 < min <= max")
    threshold = _finite_real(log_error_threshold, "log_error_threshold", non_negative=True)
    per_frame: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    observed_valid_pixels = 0
    observed_validity_frames = 0
    for number, row in enumerate(rows):
        try:
            rgb_path = Path(str(row["rgb_path"]))
            intrinsics = np.asarray(row["intrinsics"], dtype=np.float32)
            identity = build_cache_key(
                rgb_path, intrinsics, upstream_sha, repo_id, resolution_level, dtype
            )
            cached = load_complete_cache(cache_root / "base" / identity.digest)
            if cached is None:
                raise ValueError("missing or invalid complete cache")
            if cached.metadata.get("cache_key") != identity.digest:
                raise ValueError("cache key mismatch")
            if cached.metadata.get("cache_identity") != identity.payload:
                raise ValueError("cache identity mismatch")
            raw_gt = cv2.imread(str(row["depth_path"]), cv2.IMREAD_UNCHANGED)
            if raw_gt is None or raw_gt.dtype != np.uint16:
                raise ValueError("TUM depth image must be uint16")
            gt_m = raw_gt.astype(np.float32) / 5000.0
            gt_m[raw_gt == 0] = np.nan
            if cached.depth_m.shape != gt_m.shape:
                raise ValueError("prediction/GT shape mismatch")
            valid_mask = make_valid_mask(cached.depth_m, gt_m, minimum, maximum)
            valid_pixels = int(valid_mask.sum())
            observed_valid_pixels += valid_pixels
            observed_validity_frames += 1
            labels = make_bad_depth_label(cached.depth_m, gt_m, valid_mask, threshold)
            raw_metrics = compute_detection_metrics(
                labels[valid_mask], cached.raw_confidence[valid_mask]
            )
            percentile = percentile_rank(cached.raw_confidence, valid_mask)
            percentile_metrics = compute_detection_metrics(
                labels[valid_mask], percentile[valid_mask]
            )
            per_frame.append(
                {
                    "sequence": row["sequence"],
                    "timestamp_s": float(row["timestamp_s"]),
                    "frame_id": f"{number:04d}-{identity.digest[:12]}",
                    "cache_key": identity.digest,
                    "valid_pixels": valid_pixels,
                    "prevalence": raw_metrics.prevalence,
                    "raw": {"auroc": raw_metrics.auroc, "auprc": raw_metrics.auprc},
                    "percentile": {
                        "auroc": percentile_metrics.auroc,
                        "auprc": percentile_metrics.auprc,
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001 - retain every frame-level audit failure.
            failures.append({"frame_index": number, "error": str(exc), "row": row})
    audit_failures: list[str] = []
    if not rows:
        audit_failures.append("sampled index is empty")
    if observed_validity_frames and observed_valid_pixels == 0:
        audit_failures.append("zero global valid pixels")
    figure_promoted = False
    if not failures and not audit_failures:
        _write_detection_boxplot(figure_path, per_frame)
        figure_promoted = True
    payload = {
        "split": split,
        "min_depth_m": minimum,
        "max_depth_m": maximum,
        "log_error_threshold": threshold,
        "cache_identity": {
            "upstream_sha": upstream_sha,
            "repo_id": repo_id,
            "resolution_level": resolution_level,
            "dtype": dtype,
        },
        "score_orientation": "upstream_raw_unoriented",
        "direction_source": "train_only_rule_deferred_to_day13",
        "calibrator_fitted": False,
        "total_frames": len(rows),
        "succeeded_frames": len(per_frame),
        "failed_frames": len(failures),
        "observed_valid_pixels": observed_valid_pixels,
        "per_frame": per_frame,
        "failures": failures,
        "audit_failures": audit_failures,
    }
    try:
        _atomic_write_text(
            output_path, json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
        )
    except BaseException:
        if figure_promoted:
            # Freshness was checked before processing, so this can only remove this invocation's PNG.
            figure_path.unlink(missing_ok=True)
        raise
    return DetectionAuditResult(
        len(rows), len(per_frame), len(failures), int(bool(failures) or bool(audit_failures))
    )


def _finite_real(value: object, name: str, *, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise TypeError(f"{name} must be a non-boolean finite real scalar")
    numeric = float(value)
    if non_negative and numeric < 0:
        raise ValueError(f"{name} must be non-negative")
    return numeric


def make_valid_mask(
    pred_m: np.ndarray,
    gt_m: np.ndarray,
    min_depth_m: float,
    max_depth_m: float,
) -> np.ndarray:
    """Return the frozen valid-pixel mask without changing either depth array."""
    if not isinstance(pred_m, np.ndarray) or not isinstance(gt_m, np.ndarray):
        raise TypeError("pred_m and gt_m must be NumPy arrays")
    if pred_m.shape != gt_m.shape:
        raise ValueError("pred_m and gt_m must have identical shapes")
    minimum = _finite_real(min_depth_m, "min_depth_m")
    maximum = _finite_real(max_depth_m, "max_depth_m")
    if minimum <= 0 or minimum > maximum:
        raise ValueError("min_depth_m and max_depth_m must satisfy 0 < min <= max")
    return (
        np.isfinite(gt_m)
        & (gt_m >= minimum)
        & (gt_m <= maximum)
        & np.isfinite(pred_m)
        & (pred_m > 0)
    )


def make_bad_depth_label(
    pred_m: np.ndarray,
    gt_m: np.ndarray,
    valid_mask: np.ndarray,
    log_error_threshold: float,
) -> np.ndarray:
    """Label valid pixels whose absolute log-depth error exceeds the frozen threshold."""
    if not all(isinstance(values, np.ndarray) for values in (pred_m, gt_m, valid_mask)):
        raise TypeError("pred_m, gt_m, and valid_mask must be NumPy arrays")
    if pred_m.shape != gt_m.shape or pred_m.shape != valid_mask.shape:
        raise ValueError("pred_m, gt_m, and valid_mask must have identical shapes")
    if valid_mask.dtype != np.bool_:
        raise TypeError("valid_mask must be boolean")
    threshold = _finite_real(log_error_threshold, "log_error_threshold", non_negative=True)
    labels = np.zeros(pred_m.shape, dtype=bool)
    if valid_mask.any():
        labels[valid_mask] = (
            np.abs(np.log(pred_m[valid_mask]) - np.log(gt_m[valid_mask])) > threshold
        )
    return labels


@dataclass(frozen=True)
class LabelAuditResult:
    total: int
    succeeded: int
    failed: int
    exit_code: int


_LABEL_SEMANTICS = {
    "invalid": {"color_rgb": [128, 128, 128], "meaning": "invalid"},
    "valid_good": {"color_rgb": [0, 0, 0], "meaning": "valid good"},
    "valid_bad": {"color_rgb": [255, 0, 0], "meaning": "valid bad"},
}


def _write_label_figure(path: Path, valid_mask: np.ndarray, bad_label: np.ndarray) -> None:
    field = np.full((*valid_mask.shape, 3), (128, 128, 128), dtype=np.uint8)
    field[valid_mask] = (0, 0, 0)
    field[bad_label] = (255, 0, 0)
    image = Image.fromarray(field, mode="RGB")
    canvas = Image.new("RGB", (max(image.width, 220), image.height + 72), "white")
    canvas.paste(image, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for index, (name, color) in enumerate(
        (("invalid", (128, 128, 128)), ("valid good", (0, 0, 0)), ("valid bad", (255, 0, 0)))
    ):
        x = 8 + index * 70
        draw.rectangle((x, image.height + 10, x + 14, image.height + 24), fill=color)
        draw.text((x, image.height + 32), name, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def audit_labels_index(
    index_path: Path,
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    resolution_level: int,
    dtype: str,
    output_path: Path,
    figures_root: Path,
    split: str,
    min_depth_m: float,
    max_depth_m: float,
    log_error_threshold: float,
) -> LabelAuditResult:
    """Audit frozen base-cache labels against TUM uint16 depth without inference."""
    rows = _load_index(index_path, split)
    minimum = _finite_real(min_depth_m, "min_depth_m")
    maximum = _finite_real(max_depth_m, "max_depth_m")
    if minimum <= 0 or minimum > maximum:
        raise ValueError("min_depth_m and max_depth_m must satisfy 0 < min <= max")
    threshold = _finite_real(log_error_threshold, "log_error_threshold", non_negative=True)
    per_frame: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    audit_failures: list[str] = []
    successes: list[tuple[str, np.ndarray, np.ndarray]] = []
    total_valid = 0
    total_bad = 0
    for number, row in enumerate(rows):
        try:
            rgb_path = Path(str(row["rgb_path"]))
            intrinsics = np.asarray(row["intrinsics"], dtype=np.float32)
            identity = build_cache_key(rgb_path, intrinsics, upstream_sha, repo_id, resolution_level, dtype)
            cached = load_complete_cache(cache_root / "base" / identity.digest)
            if cached is None:
                raise ValueError("missing or invalid complete cache")
            if cached.metadata.get("cache_key") != identity.digest:
                raise ValueError("cache key mismatch")
            if cached.metadata.get("cache_identity") != identity.payload:
                raise ValueError("cache identity mismatch")
            raw_gt = cv2.imread(str(row["depth_path"]), cv2.IMREAD_UNCHANGED)
            if raw_gt is None or raw_gt.dtype != np.uint16:
                raise ValueError("TUM depth image must be uint16")
            gt_m = raw_gt.astype(np.float32) / 5000.0
            gt_m[raw_gt == 0] = np.nan
            if cached.depth_m.shape != gt_m.shape:
                raise ValueError("prediction/GT shape mismatch")
            valid_mask = make_valid_mask(cached.depth_m, gt_m, minimum, maximum)
            bad_label = make_bad_depth_label(cached.depth_m, gt_m, valid_mask, threshold)
            valid_pixels = int(valid_mask.sum())
            bad_pixels = int(bad_label.sum())
            frame_id = f"{number:04d}-{identity.digest[:12]}"
            per_frame.append(
                {
                    "frame_id": frame_id,
                    "cache_key": identity.digest,
                    "valid_pixels": valid_pixels,
                    "bad_pixels": bad_pixels,
                    "bad_fraction": bad_pixels / valid_pixels if valid_pixels else None,
                }
            )
            total_valid += valid_pixels
            total_bad += bad_pixels
            successes.append((frame_id, valid_mask, bad_label))
        except Exception as exc:  # noqa: BLE001 - preserve all per-frame audit failures.
            failures.append({"error": str(exc), "row": row})
    if not rows:
        audit_failures.append("sampled index is empty")
    if total_valid == 0:
        audit_failures.append("zero global valid pixels")
    if len(successes) < 3:
        audit_failures.append("fewer than three successful frames")
    selected = [0, len(successes) // 2, len(successes) - 1] if len(successes) >= 3 else []
    can_write_figures = not failures and not audit_failures
    expected_names = {
        f"{successes[index][0]}-labels.png" for index in selected
    } if can_write_figures else set()
    existing_names = {
        path.name for path in figures_root.glob("*-labels.png")
    } if figures_root.is_dir() else set()
    unexpected_names = sorted(existing_names - expected_names)
    if unexpected_names:
        audit_failures.append(f"unexpected label figures: {', '.join(unexpected_names)}")
    selected_ids: list[str] = []
    if not failures and not audit_failures:
        for index in selected:
            frame_id, valid_mask, bad_label = successes[index]
            _write_label_figure(figures_root / f"{frame_id}-labels.png", valid_mask, bad_label)
            selected_ids.append(frame_id)
        written_names = {
            path.name for path in figures_root.glob("*-labels.png")
        }
        if written_names != expected_names:
            audit_failures.append("label figure set does not contain exactly three expected files")
            selected_ids = []
    payload = {
        "split": split,
        "min_depth_m": minimum,
        "max_depth_m": maximum,
        "log_error_threshold": threshold,
        "total_frames": len(rows),
        "succeeded_frames": len(per_frame),
        "failed_frames": len(failures),
        "global": {
            "valid_pixels": total_valid,
            "bad_pixels": total_bad,
            "bad_fraction": total_bad / total_valid if total_valid else None,
        },
        "per_frame": per_frame,
        "failures": failures,
        "audit_failures": audit_failures,
        "selected_figure_frame_ids": selected_ids,
        "label_semantics": _LABEL_SEMANTICS,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return LabelAuditResult(
        len(rows), len(per_frame), len(failures), int(bool(failures) or bool(audit_failures))
    )
