from __future__ import annotations

import hashlib
import os
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from trustdepth3d.features.pixel_features import FEATURE_NAMES, build_pixel_features
from trustdepth3d.features.tta import collect_tta_predictions_with_performance
from trustdepth3d.metrics.detection import make_valid_mask
from trustdepth3d.metrics.selective import risk_coverage_curve
from trustdepth3d.pipelines.infer import build_tta_cache_key, load_complete_tta_cache

RUNTIME_COLUMNS = (
    "sequence",
    "frame",
    "variant",
    "resolution_level",
    "latency_ms",
    "peak_vram_mb",
    "cache_hit",
    "status",
)
RUNTIME_CORE_VARIANTS = ("base-l3", "base-l5", "base-l7", "tta-v1")
FAILURE_PANEL_KEYS = (
    "rgb",
    "gt_depth",
    "pred_depth",
    "raw_risk",
    "tta_std",
    "p_bad",
    "abs_log_error",
    "reliable_mask",
)
FAILURE_DIAGNOSTIC_LABELS = frozenset(
    {
        "reflective/transparent",
        "depth boundary",
        "textureless",
        "motion blur",
        "very near/far",
        "TTA pseudo-consistency",
        "raw-confidence direction anomaly",
    }
)


def _validated_benchmark_rows(
    rows: list[Mapping[str, object]],
) -> list[Mapping[str, object]]:
    if len(rows) < 55:
        raise ValueError("runtime benchmark requires five warm-up and 50 measured frames")
    selected = rows[:55]
    identities: set[tuple[str, float]] = set()
    for row in selected:
        sequence = row.get("sequence")
        timestamp = row.get("timestamp_s")
        rgb_path = row.get("rgb_path")
        intrinsics = np.asarray(row.get("intrinsics"), dtype=np.float32)
        if (
            not isinstance(sequence, str)
            or not sequence
            or isinstance(timestamp, bool)
            or not isinstance(timestamp, (int, float))
            or not np.isfinite(timestamp)
            or not isinstance(rgb_path, str)
            or not rgb_path
            or intrinsics.shape != (3, 3)
            or not np.isfinite(intrinsics).all()
        ):
            raise ValueError("runtime benchmark row schema mismatch")
        identity = (sequence, float(timestamp))
        if identity in identities:
            raise ValueError("runtime benchmark frames must be unique")
        identities.add(identity)
    return selected


def _runtime_row(
    row: Mapping[str, object],
    *,
    variant: str,
    resolution_level: int,
    latency_ms: float,
    peak_vram_mb: float,
) -> dict[str, object]:
    if not np.isfinite((latency_ms, peak_vram_mb)).all() or min(
        latency_ms, peak_vram_mb
    ) < 0:
        raise ValueError("runtime measurements must be finite and non-negative")
    return {
        "sequence": str(row["sequence"]),
        "frame": f"{float(row['timestamp_s']):.9f}",
        "variant": variant,
        "resolution_level": resolution_level,
        "latency_ms": float(latency_ms),
        "peak_vram_mb": float(peak_vram_mb),
        "cache_hit": False,
        "status": "ok",
    }


def benchmark_runtime(
    rows: list[Mapping[str, object]],
    *,
    adapter_factory: Callable[[], Any],
    rgb_loader: Callable[[Path], np.ndarray],
    variant: str,
    resolution_level: int,
    proposed_scorer: Any | None = None,
    raw_direction: int = 1,
) -> pd.DataFrame:
    """Benchmark five unrecorded warm-ups followed by the same fixed 50 frames.

    The caller is expected to invoke one configuration per fresh process. This
    function never reads, writes, or deletes prediction caches.
    """
    if variant not in RUNTIME_CORE_VARIANTS:
        raise ValueError(f"unsupported runtime variant: {variant}")
    expected_level = int(variant[-1]) if variant.startswith("base-l") else 5
    if (
        isinstance(resolution_level, bool)
        or not isinstance(resolution_level, int)
        or resolution_level != expected_level
    ):
        raise ValueError(f"{variant} requires resolution level {expected_level}")
    if raw_direction not in (-1, 1):
        raise ValueError("raw_direction must be -1 or +1")
    selected = _validated_benchmark_rows(rows)
    adapter = adapter_factory()
    records: list[dict[str, object]] = []
    for number, row in enumerate(selected):
        rgb = rgb_loader(Path(str(row["rgb_path"])))
        intrinsics = np.asarray(row["intrinsics"], dtype=np.float32)
        if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8:
            raise ValueError("runtime RGB loader must return uint8")
        if variant != "tta-v1":
            prediction = adapter.predict(rgb, intrinsics, resolution_level)
            if number >= 5:
                records.append(
                    _runtime_row(
                        row,
                        variant=variant,
                        resolution_level=resolution_level,
                        latency_ms=float(prediction.latency_ms),
                        peak_vram_mb=float(prediction.peak_vram_mb),
                    )
                )
            continue

        predictions, performance = collect_tta_predictions_with_performance(
            adapter, rgb, intrinsics
        )
        if number < 5:
            continue
        total_latency = sum(float(item["latency_ms"]) for item in performance.values())
        peak_vram = max(float(item["peak_vram_mb"]) for item in performance.values())
        records.append(
            _runtime_row(
                row,
                variant="tta-v1",
                resolution_level=5,
                latency_ms=total_latency,
                peak_vram_mb=peak_vram,
            )
        )
        if proposed_scorer is None:
            continue
        valid_mask = np.isfinite(predictions["base_l5"].depth_m) & (
            predictions["base_l5"].depth_m > 0
        )
        feature_started = time.perf_counter()
        feature_image = build_pixel_features(
            rgb, predictions, raw_direction, valid_mask
        )
        feature_ms = (time.perf_counter() - feature_started) * 1000.0
        features = pd.DataFrame(
            feature_image.reshape(-1, len(FEATURE_NAMES)), columns=FEATURE_NAMES
        )
        calibrator_started = time.perf_counter()
        probabilities = proposed_scorer.predict_bad_probability(features)
        calibrator_ms = (time.perf_counter() - calibrator_started) * 1000.0
        if np.asarray(probabilities).shape != (rgb.shape[0] * rgb.shape[1],):
            raise ValueError("calibrator returned an invalid full-frame shape")
        records.extend(
            (
                _runtime_row(
                    row,
                    variant="tta-v1-feature-cpu",
                    resolution_level=5,
                    latency_ms=feature_ms,
                    peak_vram_mb=0.0,
                ),
                _runtime_row(
                    row,
                    variant="tta-v1-calibrator-cpu",
                    resolution_level=5,
                    latency_ms=calibrator_ms,
                    peak_vram_mb=0.0,
                ),
            )
        )
    return pd.DataFrame(records, columns=RUNTIME_COLUMNS)


def summarize_runtime(table: pd.DataFrame) -> pd.DataFrame:
    """Summarize mean/P50/P95 and measured serial FPS for runtime rows."""
    if not isinstance(table, pd.DataFrame) or tuple(table.columns) != RUNTIME_COLUMNS:
        raise ValueError("runtime table schema mismatch")
    if table.empty:
        raise ValueError("runtime table is empty")
    core = table.loc[table["variant"].isin(RUNTIME_CORE_VARIANTS)]
    if set(core["variant"]) != set(RUNTIME_CORE_VARIANTS):
        raise ValueError("runtime table is missing a core variant")
    expected: set[tuple[str, str]] | None = None
    for variant in RUNTIME_CORE_VARIANTS:
        rows = core.loc[core["variant"] == variant]
        identities = set(zip(rows["sequence"], rows["frame"], strict=True))
        if len(rows) != 50 or len(identities) != 50:
            raise ValueError("runtime variants must use the same fixed 50 frames")
        if expected is None:
            expected = identities
        elif identities != expected:
            raise ValueError("runtime variants must use the same fixed 50 frames")
    if table["cache_hit"].astype(bool).any() or set(table["status"]) != {"ok"}:
        raise ValueError("runtime benchmark must contain only uncached successful rows")
    numeric = table[["latency_ms", "peak_vram_mb"]].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all() or np.any(numeric < 0):
        raise ValueError("runtime values must be finite and non-negative")
    summaries: list[dict[str, object]] = []
    for (variant, level), rows in table.groupby(
        ["variant", "resolution_level"], sort=False
    ):
        latency = rows["latency_ms"].to_numpy(dtype=np.float64)
        summaries.append(
            {
                "variant": variant,
                "resolution_level": int(level),
                "frames": len(rows),
                "mean_latency_ms": float(np.mean(latency)),
                "p50_latency_ms": float(np.percentile(latency, 50)),
                "p95_latency_ms": float(np.percentile(latency, 95)),
                "max_peak_vram_mb": float(rows["peak_vram_mb"].max()),
                "serial_fps": float(1000.0 * len(latency) / np.sum(latency)),
            }
        )
    return pd.DataFrame(summaries)


def select_failure_cases(frame_metrics: pd.DataFrame) -> pd.DataFrame:
    """Select 3 best, 2 closest-to-tie, and 3 worst frames by AUSE delta."""
    required = {"sequence", "frame", "raw_ause", "proposed_ause"}
    if (
        not isinstance(frame_metrics, pd.DataFrame)
        or frame_metrics.empty
        or required - set(frame_metrics.columns)
        or len(frame_metrics) < 8
    ):
        raise ValueError("frame metrics require at least eight valid rows")
    ranked = frame_metrics.copy()
    values = ranked[["raw_ause", "proposed_ause"]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("frame AUSE values must be finite and non-negative")
    ranked["delta_ause"] = ranked["proposed_ause"] - ranked["raw_ause"]
    ranked = ranked.sort_values(
        ["delta_ause", "sequence", "frame"], kind="stable"
    )
    improvement = ranked.head(3).copy()
    regression = ranked.tail(3).copy()
    remaining = ranked.drop(index=[*improvement.index, *regression.index])
    near = (
        remaining.assign(abs_delta=remaining["delta_ause"].abs())
        .sort_values(["abs_delta", "delta_ause", "sequence", "frame"], kind="stable")
        .head(2)
        .drop(columns="abs_delta")
    )
    improvement["category"] = "improvement"
    near["category"] = "near_tie"
    regression["category"] = "regression"
    selected = pd.concat((improvement, near, regression), ignore_index=True)
    return selected.sort_values(
        ["delta_ause", "sequence", "frame"], kind="stable"
    ).reset_index(drop=True)


def compute_frame_ause_table(
    feature_table: pd.DataFrame,
    error_table: pd.DataFrame,
    proposed_scorer: Any,
) -> pd.DataFrame:
    """Compute raw/proposed AUSE per frame after exact sampled-row alignment."""
    identity = ("sequence", "split", "timestamp_s", "pixel_y", "pixel_x")
    required_features = {*identity, "raw_risk"}
    if (
        not isinstance(feature_table, pd.DataFrame)
        or feature_table.empty
        or required_features - set(feature_table.columns)
        or not isinstance(error_table, pd.DataFrame)
        or len(error_table) != len(feature_table)
        or {*identity, "abs_log_error"} - set(error_table.columns)
    ):
        raise ValueError("feature/error frame table schema mismatch")
    for name in identity:
        if not np.array_equal(
            feature_table[name].to_numpy(), error_table[name].to_numpy()
        ):
            raise ValueError(f"feature/error identity mismatch: {name}")
    if set(feature_table["split"]) != {"test"}:
        raise ValueError("failure-case ranking requires only the test split")
    errors = error_table["abs_log_error"].to_numpy(dtype=np.float64)
    raw_scores = feature_table["raw_risk"].to_numpy(dtype=np.float64)
    proposed_scores = np.asarray(
        proposed_scorer.predict_bad_probability(feature_table), dtype=np.float64
    )
    if (
        proposed_scores.shape != errors.shape
        or not np.isfinite(errors).all()
        or not np.isfinite(raw_scores).all()
        or not np.isfinite(proposed_scores).all()
        or np.any(errors < 0)
    ):
        raise ValueError("frame ranking values must align and be finite")
    rows: list[dict[str, object]] = []
    groups = feature_table.groupby(["sequence", "timestamp_s"], sort=False).indices
    for (sequence, timestamp), positions in groups.items():
        selected = np.asarray(positions, dtype=np.int64)
        raw_ause = risk_coverage_curve(errors[selected], raw_scores[selected]).ause
        proposed_ause = risk_coverage_curve(
            errors[selected], proposed_scores[selected]
        ).ause
        rows.append(
            {
                "sequence": str(sequence),
                "frame": f"{float(timestamp):.9f}",
                "pixels": len(selected),
                "raw_ause": raw_ause,
                "proposed_ause": proposed_ause,
                "delta_ause": proposed_ause - raw_ause,
            }
        )
    return pd.DataFrame(
        rows,
        columns=(
            "sequence",
            "frame",
            "pixels",
            "raw_ause",
            "proposed_ause",
            "delta_ause",
        ),
    )


def validate_main_report_inputs(required: Mapping[str, Path]) -> None:
    """Fail once with every absent or empty main report input listed."""
    if not required:
        raise ValueError("main report input registry is empty")
    missing = [str(path) for path in required.values() if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise ValueError("missing main report inputs: " + ", ".join(missing))


def write_engineering_report(required: Mapping[str, Path], output_path: Path) -> Path:
    """Validate the main metric set and write a compact engineering report."""
    validate_main_report_inputs(required)
    runtime_path = required.get("runtime")
    failure_path = required.get("failure cases")
    if runtime_path is None or failure_path is None:
        raise ValueError("main report registry must name runtime and failure-case inputs")
    runtime = pd.read_csv(
        runtime_path,
        dtype={
            "sequence": "string",
            "frame": "string",
            "variant": "string",
            "status": "string",
        },
    )
    summary = summarize_runtime(runtime)
    mean_latency = summary.set_index("variant")["mean_latency_ms"].to_dict()
    inference_ratio = mean_latency["tta-v1"] / mean_latency["base-l5"]
    end_to_end_ratio = (
        mean_latency["tta-v1"]
        + mean_latency.get("tta-v1-feature-cpu", 0.0)
        + mean_latency.get("tta-v1-calibrator-cpu", 0.0)
    ) / mean_latency["base-l5"]
    failures = pd.read_csv(
        failure_path,
        dtype={
            "category": "string",
            "sequence": "string",
            "frame": "string",
            "diagnostic_labels": "string",
            "panel_path": "string",
        },
    )
    failure_columns = {
        "category",
        "sequence",
        "frame",
        "delta_ause",
        "diagnostic_labels",
        "panel_path",
    }
    if (
        len(failures) != 8
        or failure_columns - set(failures.columns)
        or failures.groupby("category").size().to_dict()
        != {"improvement": 3, "near_tie": 2, "regression": 3}
    ):
        raise ValueError("failure-case report requires ranked best3/near2/worst3 rows")
    deltas = failures["delta_ause"].to_numpy(dtype=np.float64)
    if not np.isfinite(deltas).all():
        raise ValueError("failure-case AUSE deltas must be finite")
    for labels in failures["diagnostic_labels"]:
        parsed = {label.strip() for label in str(labels).split(";")}
        if not parsed or not parsed <= FAILURE_DIAGNOSTIC_LABELS:
            raise ValueError("failure-case diagnostic label is outside the allowed taxonomy")
    lines = [
        "# Engineering performance, failure cases, and limitations",
        "",
        "## Runtime",
        "",
        (
            "All configurations use the same fixed 50 frames after five unrecorded "
            "warm-ups. Serial FPS is measured as frames divided by summed serial "
            "latency; it is not computed as the reciprocal of a rounded mean."
        ),
        "",
        "| Variant | Level | Frames | Mean ms | P50 ms | P95 ms | Peak VRAM MiB | Serial FPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.variant} | {row.resolution_level} | {row.frames} | "
            f"{row.mean_latency_ms:.3f} | {row.p50_latency_ms:.3f} | "
            f"{row.p95_latency_ms:.3f} | {row.max_peak_vram_mb:.3f} | "
            f"{row.serial_fps:.3f} |"
        )
    lines.extend(
        (
            "",
            (
                f"Relative to base level 5, TTA inference-only overhead is "
                f"`{inference_ratio:.3f}×`; including measured feature and calibrator "
                f"CPU time, end-to-end overhead is `{end_to_end_ratio:.3f}×`."
            ),
            "",
            "## Failure-case selection",
            "",
            (
                "Frames are ranked by `AUSE(proposed) - AUSE(raw)`: three strongest "
                "improvements, two nearest ties, and three strongest regressions. "
                "The worst ranked frames are retained rather than visually cherry-picked."
            ),
        )
    )
    lines.extend(
        (
            "",
            "| Category | Sequence | Frame | ΔAUSE | Visual diagnostic labels | Panel |",
            "|---|---|---|---:|---|---|",
        )
    )
    for row in failures.itertuples(index=False):
        panel_path = Path(str(row.panel_path))
        relative_panel = Path(
            os.path.relpath(panel_path, start=output_path.parent)
        ).as_posix()
        lines.append(
            f"| {row.category} | {row.sequence} | {row.frame} | "
            f"{float(row.delta_ause):+.6f} | {row.diagnostic_labels} | "
            f"[{panel_path.name}]({relative_panel}) |"
        )
    lines.extend(
        (
            "",
            (
                "The diagnostic labels describe visible co-occurrence only; they are "
                "not causal annotations. The three highest positive ΔAUSE rows are "
                "reported as regressions and are not removed."
            ),
            "",
            "## Limitations",
            "",
            "- Quantitative evaluation is limited to indoor TUM RGB-D sequences.",
            "- 3D reconstruction uses ground-truth camera intrinsics and poses.",
            "- TTA requires four UniDepth inference passes per frame plus CPU feature and calibration work.",
            "- The calibrator may degrade under domain shift.",
            "- Dynamic World 2 (DW2) has no ground-truth depth in this project and is not quantitatively evaluated.",
            "",
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.tmp-", suffix=".md", dir=output_path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        temporary.write_text("\n".join(lines), encoding="utf-8")
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path


def render_failure_case_panel(
    arrays: Mapping[str, np.ndarray], output_path: Path, *, title: str
) -> Path:
    """Render the eight required diagnostic views for one ranked frame."""
    missing = [name for name in FAILURE_PANEL_KEYS if name not in arrays]
    if missing:
        raise ValueError("missing failure panel arrays: " + ", ".join(missing))
    rgb = np.asarray(arrays["rgb"])
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("failure panel rgb must be uint8 HxWx3")
    shape = rgb.shape[:2]
    for name in FAILURE_PANEL_KEYS[1:]:
        value = np.asarray(arrays[name])
        if value.shape != shape:
            raise ValueError(f"failure panel {name} shape mismatch")
        if name == "reliable_mask":
            if value.dtype != np.bool_:
                raise ValueError("failure panel reliable_mask must be boolean")
        elif not np.isfinite(value).all():
            raise ValueError(f"failure panel {name} must be finite")

    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 4, figsize=(16, 7.4))
    specifications = (
        ("rgb", "RGB", None),
        ("gt_depth", "GT depth", "viridis"),
        ("pred_depth", "Pred depth", "viridis"),
        ("raw_risk", "Raw risk", "magma"),
        ("tta_std", "TTA log std", "magma"),
        ("p_bad", "Calibrated p_bad", "magma"),
        ("abs_log_error", "Absolute log error", "inferno"),
        ("reliable_mask", "Reliable mask", "gray"),
    )
    for axis, (name, label, color_map) in zip(axes.flat, specifications, strict=True):
        image = axis.imshow(arrays[name], cmap=color_map)
        axis.set_title(label)
        axis.axis("off")
        if name != "rgb" and name != "reliable_mask":
            figure.colorbar(image, ax=axis, fraction=0.046, pad=0.02)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.tmp-", suffix=".png", dir=output_path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, dpi=140)
        os.replace(temporary, output_path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)
    return output_path


def generate_ranked_failure_panels(
    index_rows: list[Mapping[str, object]],
    selected_cases: pd.DataFrame,
    *,
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    dtype: str,
    raw_direction: int,
    proposed_scorer: Any,
    min_depth_m: float,
    max_depth_m: float,
    output_dir: Path,
    reliable_coverage: float = 0.8,
) -> pd.DataFrame:
    """Render all eight deterministically ranked test cases from frozen TTA cache."""
    required = {
        "sequence",
        "frame",
        "pixels",
        "raw_ause",
        "proposed_ause",
        "delta_ause",
        "category",
    }
    if (
        not isinstance(selected_cases, pd.DataFrame)
        or len(selected_cases) != 8
        or required - set(selected_cases.columns)
    ):
        raise ValueError("selected failure cases must contain the exact ranked eight")
    if set(selected_cases["category"]) != {
        "improvement",
        "near_tie",
        "regression",
    }:
        raise ValueError("selected failure categories are incomplete")
    if raw_direction not in (-1, 1):
        raise ValueError("raw_direction must be -1 or +1")
    if not 0.0 < reliable_coverage <= 1.0:
        raise ValueError("reliable coverage must be in (0, 1]")
    lookup: dict[tuple[str, str], Mapping[str, object]] = {}
    for row in index_rows:
        key = (str(row.get("sequence")), f"{float(row.get('timestamp_s')):.9f}")
        if key in lookup:
            raise ValueError("sampled index contains duplicate failure-frame identity")
        lookup[key] = row
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, object]] = []
    for rank, case in enumerate(selected_cases.itertuples(index=False), start=1):
        key = (str(case.sequence), str(case.frame))
        row = lookup.get(key)
        if row is None:
            raise ValueError(f"ranked failure frame is absent from sampled index: {key}")
        rgb_path = Path(str(row["rgb_path"]))
        intrinsics = np.asarray(row["intrinsics"], dtype=np.float32)
        identity = build_tta_cache_key(
            rgb_path, intrinsics, upstream_sha, repo_id, dtype
        )
        cached = load_complete_tta_cache(cache_root / "tta-v1" / identity.digest)
        if cached is None or cached.metadata.get("cache_identity") != identity.payload:
            raise ValueError(f"missing or invalid frozen TTA cache: {key}")
        rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        raw_depth = cv2.imread(str(row["depth_path"]), cv2.IMREAD_UNCHANGED)
        if raw_depth is None or raw_depth.dtype != np.uint16:
            raise ValueError(f"invalid TUM depth for ranked frame: {key}")
        gt_depth = raw_depth.astype(np.float32) / 5000.0
        gt_depth[raw_depth == 0] = np.nan
        base_depth = cached.predictions["base_l5"].depth_m
        valid = make_valid_mask(base_depth, gt_depth, min_depth_m, max_depth_m)
        if not valid.any():
            raise ValueError(f"ranked failure frame has no valid pixels: {key}")
        features = build_pixel_features(
            rgb, cached.predictions, raw_direction, valid
        )
        valid_features = pd.DataFrame(features[valid], columns=FEATURE_NAMES)
        probabilities = np.asarray(
            proposed_scorer.predict_bad_probability(valid_features), dtype=np.float64
        )
        if probabilities.shape != (int(valid.sum()),):
            raise ValueError("ranked-frame calibrator output shape mismatch")
        p_bad = np.zeros(valid.shape, dtype=np.float32)
        p_bad[valid] = probabilities.astype(np.float32)
        keep_count = int(np.ceil(reliable_coverage * int(valid.sum())))
        valid_flat = np.flatnonzero(valid.ravel())
        keep = np.argsort(probabilities, kind="stable")[:keep_count]
        reliable = np.zeros(valid.size, dtype=np.bool_)
        reliable[valid_flat[keep]] = True
        reliable = reliable.reshape(valid.shape)
        error = np.zeros(valid.shape, dtype=np.float32)
        error[valid] = np.abs(
            np.log(base_depth[valid].astype(np.float64))
            - np.log(gt_depth[valid].astype(np.float64))
        ).astype(np.float32)
        safe_gt = np.where(valid, gt_depth, 0.0).astype(np.float32)
        safe_pred = np.where(valid, base_depth, 0.0).astype(np.float32)
        raw_risk = (
            raw_direction * cached.predictions["base_l5"].raw_confidence
        ).astype(np.float32)
        tta_std = np.where(valid, features[..., 2], 0.0).astype(np.float32)
        panel_name = f"{rank:02d}-{case.category}-{case.sequence}-{case.frame}.png"
        panel_path = output_dir / panel_name
        render_failure_case_panel(
            {
                "rgb": rgb,
                "gt_depth": safe_gt,
                "pred_depth": safe_pred,
                "raw_risk": raw_risk,
                "tta_std": tta_std,
                "p_bad": p_bad,
                "abs_log_error": error,
                "reliable_mask": reliable,
            },
            panel_path,
            title=(
                f"{case.category} | {case.sequence} | {case.frame} | "
                f"ΔAUSE={float(case.delta_ause):+.6f}"
            ),
        )
        manifest_rows.append(
            {
                **case._asdict(),
                "valid_pixels": int(valid.sum()),
                "reliable_pixels": int(reliable.sum()),
                "panel_path": panel_path.as_posix(),
                "panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
            }
        )
    return pd.DataFrame(manifest_rows)


def save_runtime_table(table: pd.DataFrame, output_path: Path) -> Path:
    """Atomically save an exact-schema runtime shard or combined table."""
    if not isinstance(table, pd.DataFrame) or tuple(table.columns) != RUNTIME_COLUMNS:
        raise ValueError("runtime table schema mismatch")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.tmp-", suffix=".csv", dir=output_path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        table.to_csv(temporary, index=False)
        os.replace(temporary, output_path)
    finally:
        temporary.unlink(missing_ok=True)
    return output_path
