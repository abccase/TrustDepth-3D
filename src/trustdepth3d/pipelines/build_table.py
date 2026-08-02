from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from trustdepth3d.calibration.direction import RiskDirection, infer_risk_direction
from trustdepth3d.data.sampling import sample_valid_pixels
from trustdepth3d.features.pixel_features import FEATURE_NAMES, build_pixel_features
from trustdepth3d.features.tta import TTAPrediction
from trustdepth3d.metrics.detection import (
    make_bad_depth_label,
    make_valid_mask,
    percentile_rank,
)
from trustdepth3d.pipelines.infer import (
    _load_index,
    build_cache_key,
    build_tta_cache_key,
    load_complete_cache,
    load_complete_tta_cache,
)

RAW_TABLE_COLUMNS = (
    "sequence",
    "split",
    "timestamp_s",
    "pixel_y",
    "pixel_x",
    "pred_depth_m",
    "gt_depth_m",
    "abs_log_error",
    "bad_label",
    "raw_confidence",
    "raw_risk",
    "raw_percentile",
)

FEATURE_TABLE_COLUMNS = (
    "sequence",
    "split",
    "timestamp_s",
    "pixel_y",
    "pixel_x",
    *FEATURE_NAMES,
    "bad_label",
    "sample_weight",
)
ERROR_TABLE_COLUMNS = (
    "sequence",
    "split",
    "timestamp_s",
    "pixel_y",
    "pixel_x",
    "abs_log_error",
)


@dataclass(frozen=True)
class RawTableBuildResult:
    frames: int
    rows: int
    direction_multiplier: int
    spearman_rho: float
    p_value: float
    weak_direction: bool


@dataclass(frozen=True)
class FeatureTableBuildResult:
    frames: int
    rows: int
    sequences: int
    direction_multiplier: int


def add_equal_sequence_weights(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy whose per-sequence weight totals are equal and mean weight is one."""
    if not isinstance(table, pd.DataFrame) or table.empty or "sequence" not in table:
        raise ValueError("feature table must contain non-empty sequence values")
    sequences = table["sequence"].astype("string")
    if sequences.isna().any() or (sequences.str.len() == 0).any():
        raise ValueError("feature table sequence values must be non-empty")
    counts = sequences.groupby(sequences, observed=True).transform("size").to_numpy(
        dtype=np.float64
    )
    weights = 1.0 / counts
    weights *= len(weights) / np.sum(weights, dtype=np.float64)
    weighted = table.copy()
    weighted["sample_weight"] = weights.astype(np.float64)
    return weighted


def select_feature_matrix(table: pd.DataFrame) -> pd.DataFrame:
    """Select only the frozen deploy features, excluding labels and GT diagnostics."""
    if not isinstance(table, pd.DataFrame) or any(name not in table for name in FEATURE_NAMES):
        raise ValueError(f"table must contain deploy features in order: {FEATURE_NAMES}")
    matrix = table.loc[:, list(FEATURE_NAMES)].astype(np.float32, copy=True)
    if matrix.empty or not np.isfinite(matrix.to_numpy(dtype=np.float32)).all():
        raise ValueError("deploy feature matrix must be non-empty and finite")
    return matrix


def build_feature_frame_table(
    rgb_uint8: np.ndarray,
    predictions: dict[str, TTAPrediction],
    gt_depth_m: np.ndarray,
    *,
    sequence: str,
    split: str,
    timestamp_s: float,
    raw_direction: int,
    min_depth_m: float,
    max_depth_m: float,
    log_error_threshold: float,
    max_pixels: int,
    seed: int,
    frame_key: str,
) -> pd.DataFrame:
    """Build one capped training/evaluation table without placing GT in deploy features."""
    if not isinstance(sequence, str) or not sequence or not isinstance(split, str) or not split:
        raise ValueError("sequence and split must be non-empty strings")
    if not isinstance(timestamp_s, (int, float)) or isinstance(timestamp_s, bool):
        raise TypeError("timestamp_s must be finite")
    if not math.isfinite(timestamp_s):
        raise ValueError("timestamp_s must be finite")
    gt = np.asarray(gt_depth_m)
    base_depth = predictions.get("base_l5")
    if base_depth is None or gt.shape != base_depth.depth_m.shape:
        raise ValueError("ground truth and aligned base prediction must share shape")
    valid_mask = make_valid_mask(base_depth.depth_m, gt, min_depth_m, max_depth_m)
    labels = make_bad_depth_label(
        base_depth.depth_m, gt, valid_mask, log_error_threshold
    )
    features = build_pixel_features(rgb_uint8, predictions, raw_direction, valid_mask)
    coordinates = sample_valid_pixels(valid_mask, max_pixels, seed, frame_key)
    if coordinates.size == 0:
        raise ValueError("no valid pixels for feature table")
    pixel_y = coordinates[:, 0]
    pixel_x = coordinates[:, 1]
    selected = features[pixel_y, pixel_x]
    row_count = len(coordinates)
    values: dict[str, object] = {
        "sequence": pd.array([sequence] * row_count, dtype="string"),
        "split": pd.array([split] * row_count, dtype="string"),
        "timestamp_s": np.full(row_count, float(timestamp_s), dtype=np.float64),
        "pixel_y": pixel_y.astype(np.int32, copy=False),
        "pixel_x": pixel_x.astype(np.int32, copy=False),
        "bad_label": labels[pixel_y, pixel_x].astype(np.bool_, copy=False),
        "sample_weight": np.ones(row_count, dtype=np.float64),
    }
    for feature_index, name in enumerate(FEATURE_NAMES):
        values[name] = selected[:, feature_index].astype(np.float32, copy=False)
    return pd.DataFrame(values, columns=FEATURE_TABLE_COLUMNS)


def build_feature_error_frame_table(
    feature_table: pd.DataFrame,
    pred_depth_m: np.ndarray,
    gt_depth_m: np.ndarray,
) -> pd.DataFrame:
    """Build an aligned continuous-error sidecar without changing deploy features."""
    if (
        not isinstance(feature_table, pd.DataFrame)
        or feature_table.empty
        or any(name not in feature_table for name in ERROR_TABLE_COLUMNS[:-1])
    ):
        raise ValueError("feature identity table is missing required columns")
    pred = np.asarray(pred_depth_m)
    gt = np.asarray(gt_depth_m)
    if pred.ndim != 2 or pred.shape != gt.shape:
        raise ValueError("prediction and ground truth must share a 2D shape")
    pixel_y = feature_table["pixel_y"].to_numpy(dtype=np.int32)
    pixel_x = feature_table["pixel_x"].to_numpy(dtype=np.int32)
    if np.any(pixel_y < 0) or np.any(pixel_y >= pred.shape[0]):
        raise ValueError("feature pixel_y is outside the depth image")
    if np.any(pixel_x < 0) or np.any(pixel_x >= pred.shape[1]):
        raise ValueError("feature pixel_x is outside the depth image")
    selected_pred = pred[pixel_y, pixel_x].astype(np.float64, copy=False)
    selected_gt = gt[pixel_y, pixel_x].astype(np.float64, copy=False)
    if (
        not np.isfinite(selected_pred).all()
        or not np.isfinite(selected_gt).all()
        or np.any(selected_pred <= 0)
        or np.any(selected_gt <= 0)
    ):
        raise ValueError("selected prediction and ground truth must be finite and positive")
    errors = np.abs(np.log(selected_pred) - np.log(selected_gt)).astype(np.float32)
    sidecar = feature_table.loc[:, list(ERROR_TABLE_COLUMNS[:-1])].copy()
    sidecar["abs_log_error"] = errors
    return sidecar.loc[:, list(ERROR_TABLE_COLUMNS)]


def _atomic_parquet(table: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.", suffix=".parquet.tmp", dir=output_path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        table.to_parquet(temporary, index=False)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)


def build_feature_table_from_cache(
    index_path: Path,
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    dtype: str,
    output_path: Path,
    direction_path: Path,
    *,
    split: str,
    min_depth_m: float,
    max_depth_m: float,
    log_error_threshold: float,
    max_pixels: int,
    seed: int,
) -> FeatureTableBuildResult:
    """Build a deterministic six-feature table from exact frozen TTA cache."""
    if split not in {"train", "validation", "test"}:
        raise ValueError("feature table split must be train, validation, or test")
    rows = _load_index(index_path, split)
    if not rows:
        raise ValueError("sampled index is empty")
    direction = _load_frozen_direction(direction_path)
    frame_tables: list[pd.DataFrame] = []
    error_tables: list[pd.DataFrame] = []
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
        gt_m = raw_gt.astype(np.float32) / 5000.0
        gt_m[raw_gt == 0] = np.nan
        with Image.open(rgb_path) as opened:
            rgb_uint8 = np.asarray(opened.convert("RGB"), dtype=np.uint8)
        frame_table = build_feature_frame_table(
            rgb_uint8,
            cached.predictions,
            gt_m,
            sequence=str(row["sequence"]),
            split=split,
            timestamp_s=float(row["timestamp_s"]),
            raw_direction=direction.multiplier,
            min_depth_m=min_depth_m,
            max_depth_m=max_depth_m,
            log_error_threshold=log_error_threshold,
            max_pixels=max_pixels,
            seed=seed,
            frame_key=f"{row['sequence']}/{float(row['timestamp_s']):.9f}",
        )
        frame_tables.append(frame_table)
        if split == "test":
            error_tables.append(
                build_feature_error_frame_table(
                    frame_table, cached.predictions["base_l5"].depth_m, gt_m
                )
            )
    table = add_equal_sequence_weights(pd.concat(frame_tables, ignore_index=True))
    _atomic_parquet(table, output_path)
    if split == "test":
        _atomic_parquet(
            pd.concat(error_tables, ignore_index=True),
            output_path.with_name("test-errors.parquet"),
        )
    return FeatureTableBuildResult(
        frames=len(frame_tables),
        rows=len(table),
        sequences=int(table["sequence"].nunique()),
        direction_multiplier=direction.multiplier,
    )


def check_feature_table(table_path: Path) -> dict[str, object]:
    """Apply the frozen Day 18 health gate to a feature Parquet."""
    table = pd.read_parquet(table_path)
    if tuple(table.columns) != FEATURE_TABLE_COLUMNS or table.empty:
        raise ValueError("feature table schema mismatch or empty table")
    expected_dtypes: dict[str, object] = {
        "sequence": pd.StringDtype(),
        "split": pd.StringDtype(),
        "timestamp_s": np.dtype("float64"),
        "pixel_y": np.dtype("int32"),
        "pixel_x": np.dtype("int32"),
        **{name: np.dtype("float32") for name in FEATURE_NAMES},
        "bad_label": np.dtype("bool"),
        "sample_weight": np.dtype("float64"),
    }
    if table.dtypes.to_dict() != expected_dtypes:
        raise ValueError("feature table dtype mismatch")
    feature_values = table.loc[:, list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    if not np.isfinite(feature_values).all() or not np.isfinite(table["sample_weight"]).all():
        raise ValueError("feature table contains NaN or infinite values")
    labels = table["bad_label"].to_numpy(dtype=np.bool_)
    if not np.any(labels) or not np.any(~labels):
        raise ValueError("feature table must contain both label classes")
    counts = table.groupby("sequence", observed=True).size()
    minimum_rows = int(counts.min())
    if minimum_rows < 10_000:
        raise ValueError("every sequence must contain at least 10000 feature rows")
    y = table["pixel_y"].to_numpy(dtype=np.int32)
    x = table["pixel_x"].to_numpy(dtype=np.int32)
    coordinates_in_bounds = bool(
        np.all((0 <= y) & (y < 480)) and np.all((0 <= x) & (x < 640))
    )
    if not coordinates_in_bounds:
        raise ValueError("feature table contains out-of-bounds TUM pixel coordinates")
    return {
        "rows": len(table),
        "sequences": int(table["sequence"].nunique()),
        "positive_labels": int(labels.sum()),
        "negative_labels": int((~labels).sum()),
        "finite_features": True,
        "coordinates_in_bounds": coordinates_in_bounds,
        "minimum_rows_per_sequence": minimum_rows,
    }


def build_raw_frame_table(
    pred_depth_m: np.ndarray,
    gt_depth_m: np.ndarray,
    raw_confidence: np.ndarray,
    *,
    sequence: str,
    split: str,
    timestamp_s: float,
    min_depth_m: float,
    max_depth_m: float,
    log_error_threshold: float,
    max_pixels: int,
    seed: int,
    frame_key: str,
    direction_multiplier: int,
) -> pd.DataFrame:
    """Build one deterministic, capped raw-feature table in frozen column order."""
    pred = np.asarray(pred_depth_m)
    gt = np.asarray(gt_depth_m)
    raw = np.asarray(raw_confidence)
    if pred.shape != gt.shape or pred.shape != raw.shape or pred.ndim != 2:
        raise ValueError("prediction, ground truth, and confidence must share a 2D shape")
    if not isinstance(sequence, str) or not sequence or not isinstance(split, str) or not split:
        raise ValueError("sequence and split must be non-empty strings")
    if not isinstance(timestamp_s, (int, float)) or isinstance(timestamp_s, bool):
        raise TypeError("timestamp_s must be finite")
    if not math.isfinite(timestamp_s):
        raise ValueError("timestamp_s must be finite")
    if direction_multiplier not in (-1, 1) or isinstance(direction_multiplier, bool):
        raise ValueError("direction_multiplier must be -1 or +1")
    valid_mask = make_valid_mask(pred, gt, min_depth_m, max_depth_m)
    if not np.isfinite(raw[valid_mask]).all():
        raise ValueError("raw confidence must be finite at valid pixels")
    coordinates = sample_valid_pixels(valid_mask, max_pixels, seed, frame_key)
    if coordinates.size == 0:
        raise ValueError("no valid pixels for raw table")
    pixel_y = coordinates[:, 0]
    pixel_x = coordinates[:, 1]
    labels = make_bad_depth_label(pred, gt, valid_mask, log_error_threshold)
    percentiles = percentile_rank(raw, valid_mask)
    selected_pred = pred[pixel_y, pixel_x].astype(np.float32, copy=False)
    selected_gt = gt[pixel_y, pixel_x].astype(np.float32, copy=False)
    selected_raw = raw[pixel_y, pixel_x].astype(np.float32, copy=False)
    errors = np.abs(
        np.log(selected_pred.astype(np.float64)) - np.log(selected_gt.astype(np.float64))
    ).astype(np.float32)
    rows = len(coordinates)
    table = pd.DataFrame(
        {
            "sequence": pd.array([sequence] * rows, dtype="string"),
            "split": pd.array([split] * rows, dtype="string"),
            "timestamp_s": np.full(rows, float(timestamp_s), dtype=np.float64),
            "pixel_y": pixel_y.astype(np.int32, copy=False),
            "pixel_x": pixel_x.astype(np.int32, copy=False),
            "pred_depth_m": selected_pred,
            "gt_depth_m": selected_gt,
            "abs_log_error": errors,
            "bad_label": labels[pixel_y, pixel_x].astype(np.bool_, copy=False),
            "raw_confidence": selected_raw,
            "raw_risk": (selected_raw * direction_multiplier).astype(np.float32, copy=False),
            "raw_percentile": percentiles[pixel_y, pixel_x].astype(np.float32, copy=False),
        },
        columns=RAW_TABLE_COLUMNS,
    )
    return table


def _atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.tmp-", dir=path.parent)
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


def _load_frozen_direction(path: Path) -> RiskDirection:
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "split",
        "direction_multiplier",
        "spearman_rho",
        "p_value",
        "samples",
        "weak_direction",
    }
    if not isinstance(payload, dict) or set(payload) != required or payload.get("split") != "train":
        raise ValueError("direction artifact must be a strict train-only artifact")
    multiplier = payload["direction_multiplier"]
    samples = payload["samples"]
    weak = payload["weak_direction"]
    if multiplier not in (-1, 1) or isinstance(multiplier, bool):
        raise ValueError("direction artifact multiplier must be -1 or +1")
    if not isinstance(samples, int) or isinstance(samples, bool) or samples <= 0:
        raise ValueError("direction artifact samples must be a positive integer")
    if not isinstance(weak, bool):
        raise TypeError("direction artifact weak_direction must be boolean")
    rho = float(payload["spearman_rho"])
    p_value = float(payload["p_value"])
    if not np.isfinite((rho, p_value)).all():
        raise ValueError("direction artifact correlation values must be finite")
    return RiskDirection(multiplier, rho, p_value, samples, weak)


def build_raw_table_from_cache(
    index_path: Path,
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    resolution_level: int,
    dtype: str,
    output_path: Path,
    direction_path: Path,
    *,
    split: str,
    min_depth_m: float,
    max_depth_m: float,
    log_error_threshold: float,
    max_pixels: int,
    seed: int,
) -> RawTableBuildResult:
    """Build a deterministic raw-feature Parquet and fit direction only for train."""
    if split not in {"train", "validation"}:
        raise ValueError("raw table split must be train or validation")
    rows = _load_index(index_path, split)
    if not rows:
        raise ValueError("sampled index is empty")
    frozen_direction = None if split == "train" else _load_frozen_direction(direction_path)
    frame_tables: list[pd.DataFrame] = []
    for row in rows:
        rgb_path = Path(str(row["rgb_path"]))
        intrinsics = np.asarray(row["intrinsics"], dtype=np.float32)
        identity = build_cache_key(
            rgb_path, intrinsics, upstream_sha, repo_id, resolution_level, dtype
        )
        cached = load_complete_cache(cache_root / "base" / identity.digest)
        if (
            cached is None
            or cached.metadata.get("cache_key") != identity.digest
            or cached.metadata.get("cache_identity") != identity.payload
        ):
            raise ValueError(f"missing or invalid exact cache for {row['sequence']}")
        raw_gt = cv2.imread(str(row["depth_path"]), cv2.IMREAD_UNCHANGED)
        if raw_gt is None or raw_gt.dtype != np.uint16:
            raise ValueError("TUM depth image must be uint16")
        gt_m = raw_gt.astype(np.float32) / 5000.0
        gt_m[raw_gt == 0] = np.nan
        multiplier = frozen_direction.multiplier if frozen_direction is not None else 1
        frame_tables.append(
            build_raw_frame_table(
                cached.depth_m,
                gt_m,
                cached.raw_confidence,
                sequence=str(row["sequence"]),
                split=split,
                timestamp_s=float(row["timestamp_s"]),
                min_depth_m=min_depth_m,
                max_depth_m=max_depth_m,
                log_error_threshold=log_error_threshold,
                max_pixels=max_pixels,
                seed=seed,
                frame_key=f"{row['sequence']}/{float(row['timestamp_s']):.9f}",
                direction_multiplier=multiplier,
            )
        )
    table = pd.concat(frame_tables, ignore_index=True)
    if split == "train":
        direction = infer_risk_direction(
            table["raw_confidence"].to_numpy(dtype=np.float64),
            table["abs_log_error"].to_numpy(dtype=np.float64),
            split_name="train",
        )
        table["raw_risk"] = (
            table["raw_confidence"].to_numpy(dtype=np.float32) * direction.multiplier
        ).astype(np.float32)
        _atomic_json(
            direction_path,
            {
                "split": "train",
                "direction_multiplier": direction.multiplier,
                "spearman_rho": direction.spearman_rho,
                "p_value": direction.p_value,
                "samples": direction.samples,
                "weak_direction": direction.weak_direction,
            },
        )
    else:
        assert frozen_direction is not None
        direction = frozen_direction
    _atomic_parquet(table, output_path)
    return RawTableBuildResult(
        frames=len(frame_tables),
        rows=len(table),
        direction_multiplier=direction.multiplier,
        spearman_rho=direction.spearman_rho,
        p_value=direction.p_value,
        weak_direction=direction.weak_direction,
    )
