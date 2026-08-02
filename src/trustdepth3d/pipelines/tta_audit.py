from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from trustdepth3d.features.pixel_features import FEATURE_NAMES, build_pixel_features
from trustdepth3d.features.tta import TTA_NAMES, TTA_PROTOCOL_VERSION, TTAPrediction
from trustdepth3d.metrics.detection import make_valid_mask
from trustdepth3d.pipelines.infer import (
    _load_index,
    build_tta_cache_key,
    load_complete_tta_cache,
)

FLIP_DIFFERENCE_MAX = float(np.log(1.5))
SCALE_SENSITIVITY_THRESHOLD = float(np.log(1.2))
FEATURE_DISPLAY_SCALES: dict[str, tuple[float, float]] = {
    "raw_risk": (0.0, 2.0),
    "raw_percentile": (0.0, 1.0),
    "tta_log_std": (0.0, FLIP_DIFFERENCE_MAX),
    "rgb_grad": (0.0, 2.0),
    "depth_log_grad": (0.0, 2.0),
    "log_depth": (float(np.log(0.3)), float(np.log(8.0))),
}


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
        figure.savefig(temporary, dpi=150, format="png", transparent=True)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
        plt.close(figure)


def _validate_aligned_depths(
    base_depth_m: np.ndarray,
    flip_depth_m: np.ndarray,
    valid_mask: np.ndarray,
) -> None:
    if (
        not isinstance(base_depth_m, np.ndarray)
        or base_depth_m.ndim != 2
        or flip_depth_m.shape != base_depth_m.shape
        or valid_mask.shape != base_depth_m.shape
        or valid_mask.dtype != np.bool_
        or not np.any(valid_mask)
        or not np.isfinite(base_depth_m[valid_mask]).all()
        or not np.isfinite(flip_depth_m[valid_mask]).all()
        or not np.all(base_depth_m[valid_mask] > 0)
        or not np.all(flip_depth_m[valid_mask] > 0)
    ):
        raise ValueError("aligned positive depth and a non-empty boolean valid mask are required")


def compute_flip_audit(
    base_depth_m: np.ndarray,
    flip_depth_m: np.ndarray,
    valid_mask: np.ndarray,
) -> dict[str, float | int]:
    """Report aligned base/flip disagreement without excluding the 14-pixel borders."""
    _validate_aligned_depths(base_depth_m, flip_depth_m, valid_mask)
    width = base_depth_m.shape[1]
    if width <= 28:
        raise ValueError("image width must leave a middle region outside two 14-pixel borders")
    difference = np.abs(
        np.log(base_depth_m.astype(np.float64)) - np.log(flip_depth_m.astype(np.float64))
    )
    regions = {
        "left": np.s_[:, :14],
        "middle": np.s_[:, 14:-14],
        "right": np.s_[:, -14:],
    }
    result: dict[str, float | int] = {"valid_pixels": int(valid_mask.sum())}
    for name, region in regions.items():
        selected = valid_mask[region]
        if not np.any(selected):
            raise ValueError(f"{name} audit region has no valid pixels")
        result[f"{name}_mean_abs_log_difference"] = float(
            np.mean(difference[region][selected], dtype=np.float64)
        )
    return result


def compute_scale_shifts(
    predictions: dict[str, TTAPrediction], valid_mask: np.ndarray
) -> dict[str, dict[str, float | bool]]:
    """Compute each frozen variant's median log-depth shift relative to base."""
    if not isinstance(predictions, dict) or set(predictions) != set(TTA_NAMES):
        raise ValueError("predictions must contain exactly the frozen TTA names")
    base = predictions["base_l5"].depth_m
    if valid_mask.dtype != np.bool_ or valid_mask.shape != base.shape or not np.any(valid_mask):
        raise ValueError("valid_mask must be a non-empty boolean array aligned to predictions")
    if not np.isfinite(base[valid_mask]).all() or not np.all(base[valid_mask] > 0):
        raise ValueError("base depth must be finite and positive in the valid mask")
    base_log = np.log(base[valid_mask].astype(np.float64))
    result: dict[str, dict[str, float | bool]] = {}
    for name in TTA_NAMES:
        depth = predictions[name].depth_m
        if depth.shape != base.shape or not np.isfinite(depth[valid_mask]).all():
            raise ValueError("TTA depths must be finite and aligned")
        shift = float(np.median(np.log(depth[valid_mask].astype(np.float64)) - base_log))
        result[name] = {
            "median_log_depth_shift": shift,
            "sensitive": bool(abs(shift) > SCALE_SENSITIVITY_THRESHOLD + 1e-7),
        }
    return result


def summarize_features(
    features: np.ndarray, valid_mask: np.ndarray
) -> dict[str, object]:
    """Summarize all six channels and enforce finite values on every valid pixel."""
    if (
        not isinstance(features, np.ndarray)
        or features.dtype != np.float32
        or features.ndim != 3
        or features.shape[2] != len(FEATURE_NAMES)
        or valid_mask.dtype != np.bool_
        or valid_mask.shape != features.shape[:2]
        or not np.any(valid_mask)
    ):
        raise ValueError("features and valid mask must be aligned non-empty frozen arrays")
    valid_ratio = float(np.mean(valid_mask, dtype=np.float64))
    channels: dict[str, dict[str, float | int]] = {}
    for index, name in enumerate(FEATURE_NAMES):
        values = features[:, :, index]
        finite = np.isfinite(values)
        finite_ratio = float(np.mean(finite, dtype=np.float64))
        if finite_ratio + 1e-12 < valid_ratio or not finite[valid_mask].all():
            raise ValueError(f"{name} finite ratio is below the valid mask ratio")
        selected = values[finite].astype(np.float64)
        channels[name] = {
            "count": int(selected.size),
            "finite_ratio": finite_ratio,
            "p1": float(np.percentile(selected, 1)),
            "p50": float(np.percentile(selected, 50)),
            "p99": float(np.percentile(selected, 99)),
        }
    return {"valid_mask_ratio": valid_ratio, "channels": channels}


def _masked_colormap(name: str = "viridis") -> object:
    return plt.get_cmap(name).with_extremes(bad=(0.0, 0.0, 0.0, 0.0))


def _plot_flip_difference(
    base_depth_m: np.ndarray,
    flip_depth_m: np.ndarray,
    valid_mask: np.ndarray,
    path: Path,
) -> None:
    difference = np.abs(
        np.log(base_depth_m.astype(np.float64)) - np.log(flip_depth_m.astype(np.float64))
    )
    masked = np.ma.masked_where(~valid_mask, difference)
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(masked, cmap=_masked_colormap("magma"), vmin=0.0, vmax=FLIP_DIFFERENCE_MAX)
    axis.set_title("base vs aligned flip: absolute log-depth difference")
    axis.axis("off")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    _save_figure(figure, path)


def _plot_features(features: np.ndarray, valid_mask: np.ndarray, path: Path) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    for index, (axis, name) in enumerate(zip(axes.flat, FEATURE_NAMES, strict=True)):
        low, high = FEATURE_DISPLAY_SCALES[name]
        values = np.ma.masked_where(~valid_mask, features[:, :, index])
        image = axis.imshow(values, cmap=_masked_colormap(), vmin=low, vmax=high)
        axis.set_title(name)
        axis.axis("off")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    _save_figure(figure, path)


def _load_direction_multiplier(path: Path) -> int:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("direction artifact must be a JSON object")
    multiplier = payload.get("direction_multiplier")
    if multiplier not in (-1, 1) or isinstance(multiplier, bool):
        raise ValueError("direction multiplier must be -1 or +1")
    return int(multiplier)


def audit_tta_index(
    index_path: Path,
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    dtype: str,
    direction_path: Path,
    output_path: Path,
    figures_root: Path,
    *,
    split: str,
    min_depth_m: float,
    max_depth_m: float,
    limit: int = 3,
) -> dict[str, object]:
    """Audit the leading debug frames from exact frozen TTA cache without fitting."""
    if split != "debug":
        raise ValueError("Day 15-17 TTA audit is restricted to the debug split")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    rows = _load_index(index_path, split)[:limit]
    if len(rows) != limit:
        raise ValueError("sampled debug index has fewer rows than the audit limit")
    direction = _load_direction_multiplier(direction_path)
    frame_results: list[dict[str, object]] = []
    feature_arrays: list[np.ndarray] = []
    valid_masks: list[np.ndarray] = []
    figures_root.mkdir(parents=True, exist_ok=True)
    for row in rows:
        rgb_path = Path(str(row["rgb_path"]))
        intrinsics = np.asarray(row["intrinsics"], dtype=np.float32)
        identity = build_tta_cache_key(rgb_path, intrinsics, upstream_sha, repo_id, dtype)
        cached = load_complete_tta_cache(cache_root / "tta-v1" / identity.digest)
        if (
            cached is None
            or cached.metadata.get("cache_key") != identity.digest
            or cached.metadata.get("cache_identity") != identity.payload
        ):
            raise ValueError(f"missing or invalid exact TTA cache for {row['sequence']}")
        raw_gt = cv2.imread(str(row["depth_path"]), cv2.IMREAD_UNCHANGED)
        if raw_gt is None or raw_gt.dtype != np.uint16:
            raise ValueError("TUM depth image must be uint16")
        gt_depth_m = raw_gt.astype(np.float32) / 5000.0
        gt_depth_m[raw_gt == 0] = np.nan
        with Image.open(rgb_path) as opened:
            rgb_uint8 = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        base = cached.predictions["base_l5"].depth_m
        valid_mask = make_valid_mask(base, gt_depth_m, min_depth_m, max_depth_m)
        flip_depth = cached.predictions["flip_l5"].depth_m
        prediction_valid_mask = (
            np.isfinite(base)
            & (base > 0)
            & np.isfinite(flip_depth)
            & (flip_depth > 0)
        )
        features = build_pixel_features(rgb_uint8, cached.predictions, direction, valid_mask)
        feature_arrays.append(features)
        valid_masks.append(valid_mask)
        sequence = str(row["sequence"])
        timestamp = float(row["timestamp_s"])
        stem = f"{sequence}-{timestamp:.6f}"
        flip_path = figures_root / f"{stem}-flip-log-difference.png"
        features_path = figures_root / f"{stem}-features.png"
        _plot_flip_difference(base, flip_depth, prediction_valid_mask, flip_path)
        _plot_features(features, valid_mask, features_path)
        frame_results.append(
            {
                "sequence": sequence,
                "timestamp_s": timestamp,
                "cache_key": identity.digest,
                "flip": compute_flip_audit(base, flip_depth, prediction_valid_mask),
                "scale_shifts": compute_scale_shifts(
                    cached.predictions, prediction_valid_mask
                ),
                "figures": {"flip_difference": str(flip_path), "features": str(features_path)},
            }
        )
    stacked_features = np.concatenate(feature_arrays, axis=0)
    stacked_masks = np.concatenate(valid_masks, axis=0)
    result: dict[str, object] = {
        "schema_version": 1,
        "split": split,
        "frames": len(frame_results),
        "tta_protocol": TTA_PROTOCOL_VERSION,
        "test_split_used": False,
        "scale_sensitivity_threshold": SCALE_SENSITIVITY_THRESHOLD,
        "display_scales": {
            "flip_abs_log_difference": [0.0, FLIP_DIFFERENCE_MAX],
            "features": {name: list(FEATURE_DISPLAY_SCALES[name]) for name in FEATURE_NAMES},
        },
        "feature_summary": summarize_features(stacked_features, stacked_masks),
        "per_frame": frame_results,
    }
    _atomic_text(output_path, json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return result
