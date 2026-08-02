from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from trustdepth3d.features.pixel_features import FEATURE_NAMES, build_pixel_features
from trustdepth3d.geometry.fusion import ColoredPointFrame, fuse_sequence
from trustdepth3d.geometry.poses import transform_points, tum_pose_to_matrix
from trustdepth3d.geometry.unproject import unproject_depth
from trustdepth3d.metrics.detection import make_valid_mask
from trustdepth3d.metrics.pointcloud import pointcloud_metrics
from trustdepth3d.pipelines.evaluate import (
    load_frozen_scorer_registry,
    write_json_artifact,
)
from trustdepth3d.pipelines.infer import (
    build_cache_key,
    build_tta_cache_key,
    load_complete_cache,
    load_complete_tta_cache,
)


@dataclass(frozen=True)
class ReconstructionSummary:
    frames: int
    input_points: int
    fused_points: int
    bounds_min: np.ndarray
    bounds_max: np.ndarray


@dataclass(frozen=True)
class RiskReconstructionSummary:
    frames: int
    valid_points: int
    retained_points: int
    realized_coverage: float
    fused_points: int
    bounds_min: np.ndarray
    bounds_max: np.ndarray


@dataclass(frozen=True)
class ReconstructionJob:
    sequence: str
    method: str
    coverage: float


EXPECTED_RECONSTRUCTION_METHODS = (
    "all-points",
    "raw-confidence",
    "raw-percentile",
    "tta-only",
    "isotonic-raw",
    "proposed-logistic",
)


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.tmp-", suffix=".ply", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def plan_reconstruction_jobs(
    sequences: tuple[str, ...],
    methods: tuple[str, ...],
    coverages: tuple[float, ...],
) -> tuple[ReconstructionJob, ...]:
    """Return the frozen reconstruction matrix in deterministic order."""
    if not sequences or len(sequences) != len(set(sequences)):
        raise ValueError("sequences must be non-empty and unique")
    if methods != EXPECTED_RECONSTRUCTION_METHODS:
        raise ValueError("methods must match the frozen reconstruction registry")
    if (
        not coverages
        or len(coverages) != len(set(coverages))
        or any(not np.isfinite(value) or value <= 0 or value > 1 for value in coverages)
        or 1.0 not in coverages
    ):
        raise ValueError("coverages must be unique values in (0,1] including 1.0")
    jobs: list[ReconstructionJob] = []
    for sequence in sequences:
        jobs.append(ReconstructionJob(sequence, "ground-truth", 1.0))
        jobs.append(ReconstructionJob(sequence, "all-points", 1.0))
        for method in methods[1:]:
            jobs.extend(
                ReconstructionJob(sequence, method, coverage)
                for coverage in coverages
            )
    return tuple(jobs)


class RiskScorer(Protocol):
    name: str

    def predict_bad_probability(self, features: pd.DataFrame) -> np.ndarray: ...


def retain_lowest_risk(scores: np.ndarray, coverage: float) -> np.ndarray:
    """Keep ``ceil(coverage*N)`` lowest scores with stable pixel-order ties."""
    risks = np.asarray(scores)
    if (
        risks.ndim != 1
        or risks.size == 0
        or not np.issubdtype(risks.dtype, np.number)
        or not np.isfinite(risks).all()
    ):
        raise ValueError("scores must be a non-empty finite numeric vector")
    if (
        isinstance(coverage, bool)
        or not isinstance(coverage, (int, float))
        or not np.isfinite(coverage)
        or coverage <= 0
        or coverage > 1
    ):
        raise ValueError("coverage must be finite and in (0, 1]")
    retained = math.ceil(float(coverage) * risks.size)
    keep = np.zeros(risks.size, dtype=np.bool_)
    keep[np.argsort(risks, kind="stable")[:retained]] = True
    return keep


def _write_binary_ply(path: Path, points: np.ndarray, colors: np.ndarray) -> None:
    rounded_colors = np.clip(np.rint(colors), 0, 255).astype(np.uint8)
    record_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
        align=False,
    )
    if record_dtype.itemsize != 15:
        raise RuntimeError("unexpected packed PLY record size")
    records = np.empty(points.shape[0], dtype=record_dtype)
    records["x"], records["y"], records["z"] = points[:, 0], points[:, 1], points[:, 2]
    records["red"], records["green"], records["blue"] = (
        rounded_colors[:, 0],
        rounded_colors[:, 1],
        rounded_colors[:, 2],
    )
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment TrustDepth-3D world coordinates\n"
        f"element vertex {points.shape[0]}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-", suffix=".ply", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(header)
            output.write(records.tobytes(order="C"))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def reconstruct_sequence_from_index(
    index_path: Path,
    *,
    sequence: str,
    method: str,
    coverage: float,
    output_path: Path,
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    resolution_level: int,
    dtype: str,
    min_depth_m: float,
    max_depth_m: float,
    voxel_size_m: float,
    allow_replace: bool = False,
) -> ReconstructionSummary:
    """Fuse one sampled sequence with common GT/base validity and TUM poses."""
    if method not in {"ground-truth", "base"}:
        raise ValueError("method must be ground-truth or base")
    if coverage != 1.0:
        raise ValueError("Day 24 ground-truth/base reconstruction requires coverage 1.0")
    if output_path.exists() and not allow_replace:
        raise ValueError("reconstruction output path must be fresh")
    rows = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    selected = [row for row in rows if row.get("sequence") == sequence]
    if not selected:
        raise ValueError(f"sequence has no sampled frames: {sequence}")

    counters = {"frames": 0, "input_points": 0}

    def colored_frames():
        for row in selected:
            if row.get("split") not in {"debug", "train", "validation", "test"}:
                raise ValueError("sampled index row has invalid split")
            rgb_path = Path(str(row["rgb_path"]))
            depth_path = Path(str(row["depth_path"]))
            intrinsics = np.asarray(row["intrinsics"], dtype=np.float32)
            pose = np.asarray(row["pose_t_xyz_q_xyzw"], dtype=np.float64)
            identity = build_cache_key(
                rgb_path,
                intrinsics,
                upstream_sha,
                repo_id,
                resolution_level,
                dtype,
            )
            cached = load_complete_cache(cache_root / "base" / identity.digest)
            if cached is not None and cached.metadata["cache_key"] == identity.digest:
                base_depth = cached.depth_m
            else:
                tta_identity = build_tta_cache_key(
                    rgb_path, intrinsics, upstream_sha, repo_id, dtype
                )
                cached_tta = load_complete_tta_cache(
                    cache_root / "tta-v1" / tta_identity.digest
                )
                if (
                    cached_tta is None
                    or cached_tta.metadata["cache_key"] != tta_identity.digest
                ):
                    raise ValueError(f"missing strict base or TTA cache for {rgb_path}")
                base_depth = cached_tta.predictions["base_l5"].depth_m
            raw_depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if raw_depth is None or raw_depth.dtype != np.uint16:
                raise ValueError(f"invalid TUM depth image: {depth_path}")
            ground_truth = raw_depth.astype(np.float32) / 5000.0
            rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
            if (
                rgb.shape[:2] != ground_truth.shape
                or base_depth.shape != ground_truth.shape
            ):
                raise ValueError("RGB, ground truth and prediction shapes do not align")
            valid = make_valid_mask(
                base_depth, ground_truth, min_depth_m, max_depth_m
            )
            depth = ground_truth if method == "ground-truth" else base_depth
            points_camera, pixels = unproject_depth(depth, intrinsics, valid)
            points_world = transform_points(
                points_camera, tum_pose_to_matrix(pose)
            )
            colors = rgb[pixels[:, 0], pixels[:, 1]]
            counters["frames"] += 1
            counters["input_points"] += int(points_world.shape[0])
            yield ColoredPointFrame(points_world, colors)

    fused_points, fused_colors = fuse_sequence(colored_frames(), voxel_size_m)
    bounds_min = fused_points.min(axis=0)
    bounds_max = fused_points.max(axis=0)
    if np.any(bounds_max - bounds_min > 50.0):
        raise ValueError("reconstruction bounding-box axis span exceeds 50 metres")
    _write_binary_ply(output_path, fused_points, fused_colors)
    return ReconstructionSummary(
        frames=counters["frames"],
        input_points=counters["input_points"],
        fused_points=int(fused_points.shape[0]),
        bounds_min=bounds_min,
        bounds_max=bounds_max,
    )


def reconstruct_risk_sequence_from_index(
    index_path: Path,
    *,
    sequence: str,
    method: str,
    coverage: float,
    output_path: Path,
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    dtype: str,
    min_depth_m: float,
    max_depth_m: float,
    voxel_size_m: float,
    raw_direction: int,
    scorer: RiskScorer | None,
    allow_replace: bool = False,
) -> RiskReconstructionSummary:
    """Fuse one frozen risk method after per-frame stable coverage selection."""
    if not isinstance(method, str) or not method:
        raise ValueError("method must be a non-empty string")
    if method == "all-points":
        if scorer is not None or coverage != 1.0:
            raise ValueError("all-points requires no scorer and coverage 1.0")
    elif scorer is None or scorer.name != method:
        raise ValueError("risk method requires a matching scorer")
    if output_path.exists() and not allow_replace:
        raise ValueError("reconstruction output path must be fresh")
    rows = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    selected = [row for row in rows if row.get("sequence") == sequence]
    if not selected:
        raise ValueError(f"sequence has no sampled frames: {sequence}")

    counters = {"valid": 0, "retained": 0, "frames": 0}

    def colored_frames():
        for row in selected:
            rgb_path = Path(str(row["rgb_path"]))
            depth_path = Path(str(row["depth_path"]))
            intrinsics = np.asarray(row["intrinsics"], dtype=np.float32)
            pose = np.asarray(row["pose_t_xyz_q_xyzw"], dtype=np.float64)
            identity = build_tta_cache_key(
                rgb_path, intrinsics, upstream_sha, repo_id, dtype
            )
            cached = load_complete_tta_cache(cache_root / "tta-v1" / identity.digest)
            if cached is None or cached.metadata["cache_key"] != identity.digest:
                raise ValueError(f"missing strict TTA cache for {rgb_path}")
            predictions = cached.predictions
            base_depth = predictions["base_l5"].depth_m
            raw_depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if raw_depth is None or raw_depth.dtype != np.uint16:
                raise ValueError(f"invalid TUM depth image: {depth_path}")
            ground_truth = raw_depth.astype(np.float32) / 5000.0
            rgb = np.asarray(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
            if rgb.shape[:2] != ground_truth.shape or base_depth.shape != ground_truth.shape:
                raise ValueError("RGB, ground truth and prediction shapes do not align")
            valid = make_valid_mask(
                base_depth, ground_truth, min_depth_m, max_depth_m
            )
            valid_pixels = np.argwhere(valid)
            if method == "all-points":
                keep = np.ones(valid_pixels.shape[0], dtype=np.bool_)
            else:
                assert scorer is not None
                feature_tensor = build_pixel_features(
                    rgb, predictions, raw_direction, valid
                )
                feature_values = feature_tensor[
                    valid_pixels[:, 0], valid_pixels[:, 1], :
                ]
                feature_table = pd.DataFrame(feature_values, columns=FEATURE_NAMES)
                scores = np.asarray(
                    scorer.predict_bad_probability(feature_table), dtype=np.float64
                )
                if scores.shape != (valid_pixels.shape[0],):
                    raise ValueError("risk scorer returned a shape-mismatched vector")
                keep = retain_lowest_risk(scores, coverage)
            retained_mask = np.zeros(valid.shape, dtype=np.bool_)
            retained_pixels = valid_pixels[keep]
            retained_mask[retained_pixels[:, 0], retained_pixels[:, 1]] = True
            points_camera, pixels = unproject_depth(
                base_depth, intrinsics, retained_mask
            )
            points_world = transform_points(
                points_camera, tum_pose_to_matrix(pose)
            )
            colors = rgb[pixels[:, 0], pixels[:, 1]]
            counters["valid"] += int(valid_pixels.shape[0])
            counters["retained"] += int(points_world.shape[0])
            counters["frames"] += 1
            yield ColoredPointFrame(points_world, colors)

    fused_points, fused_colors = fuse_sequence(colored_frames(), voxel_size_m)
    bounds_min = fused_points.min(axis=0)
    bounds_max = fused_points.max(axis=0)
    if np.any(bounds_max - bounds_min > 50.0):
        raise ValueError("reconstruction bounding-box axis span exceeds 50 metres")
    _write_binary_ply(output_path, fused_points, fused_colors)
    return RiskReconstructionSummary(
        frames=counters["frames"],
        valid_points=counters["valid"],
        retained_points=counters["retained"],
        realized_coverage=counters["retained"] / counters["valid"],
        fused_points=int(fused_points.shape[0]),
        bounds_min=bounds_min,
        bounds_max=bounds_max,
    )


def reconstruct_split_from_index(
    index_path: Path,
    *,
    split: str,
    methods: tuple[str, ...],
    coverages: tuple[float, ...],
    output_dir: Path,
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    resolution_level: int,
    dtype: str,
    min_depth_m: float,
    max_depth_m: float,
    voxel_size_m: float,
    raw_direction: int,
    models_dir: Path,
    frozen_path: Path,
    root: Path,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Build or strictly reuse the frozen split reconstruction matrix."""
    root = root.absolute()

    def rooted(path: Path) -> Path:
        return path if path.is_absolute() else root / path

    index_path = rooted(index_path)
    output_dir = rooted(output_dir)
    cache_root = rooted(cache_root)
    models_dir = rooted(models_dir)
    frozen_path = rooted(frozen_path)
    rows = [
        json.loads(line)
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if not rows or any(row.get("split") != split for row in rows):
        raise ValueError("sampled index split mismatch")
    sequences = tuple(sorted({str(row["sequence"]) for row in rows}))
    jobs = plan_reconstruction_jobs(sequences, methods, coverages)
    scorers = load_frozen_scorer_registry(models_dir, frozen_path, root=root)
    if tuple(scorers) != methods[1:]:
        raise ValueError("frozen scorer registry does not match reconstruction methods")
    index_sha = _sha256_path(index_path)
    frozen_sha = _sha256_path(frozen_path)
    records: list[dict[str, object]] = []
    all_points_by_sequence: dict[str, dict[str, object]] = {}

    for number, job in enumerate(jobs, start=1):
        coverage_name = f"coverage-{job.coverage:.3f}"
        ply_path = output_dir / job.sequence / job.method / f"{coverage_name}.ply"
        done_path = ply_path.with_suffix(".json")
        expected = {
            "schema_version": 1,
            "split": split,
            "sequence": job.sequence,
            "method": job.method,
            "target_coverage": job.coverage,
            "index_sha256": index_sha,
            "frozen_method_sha256": frozen_sha,
            "upstream_sha": upstream_sha,
            "repo_id": repo_id,
            "dtype": dtype,
            "voxel_size_m": voxel_size_m,
        }
        reusable: dict[str, object] | None = None
        try:
            candidate = json.loads(done_path.read_text(encoding="utf-8"))
            if (
                isinstance(candidate, dict)
                and all(candidate.get(key) == value for key, value in expected.items())
                and candidate.get("ply_path") == ply_path.relative_to(root).as_posix()
                and isinstance(candidate.get("ply_sha256"), str)
                and ply_path.is_file()
                and _sha256_path(ply_path) == candidate["ply_sha256"]
            ):
                reusable = candidate
        except (OSError, ValueError, json.JSONDecodeError):
            reusable = None
        if reusable is not None:
            record = dict(reusable)
            record["reused"] = True
        else:
            if job.method == "ground-truth":
                summary = reconstruct_sequence_from_index(
                    index_path,
                    sequence=job.sequence,
                    method="ground-truth",
                    coverage=1.0,
                    output_path=ply_path,
                    cache_root=cache_root,
                    upstream_sha=upstream_sha,
                    repo_id=repo_id,
                    resolution_level=resolution_level,
                    dtype=dtype,
                    min_depth_m=min_depth_m,
                    max_depth_m=max_depth_m,
                    voxel_size_m=voxel_size_m,
                    allow_replace=True,
                )
                valid_points = summary.input_points
                retained_points = summary.input_points
                realized_coverage = 1.0
                frames = summary.frames
                fused_points = summary.fused_points
                bounds_min, bounds_max = summary.bounds_min, summary.bounds_max
            elif job.coverage == 1.0 and job.method != "all-points":
                source = all_points_by_sequence.get(job.sequence)
                if source is None:
                    raise RuntimeError("all-points job must precede full-coverage methods")
                _atomic_copy(root / str(source["ply_path"]), ply_path)
                valid_points = int(source["valid_points"])
                retained_points = valid_points
                realized_coverage = 1.0
                frames = int(source["frames"])
                fused_points = int(source["fused_points"])
                bounds_min = np.asarray(source["bounds_min_m"], dtype=np.float64)
                bounds_max = np.asarray(source["bounds_max_m"], dtype=np.float64)
            else:
                summary = reconstruct_risk_sequence_from_index(
                    index_path,
                    sequence=job.sequence,
                    method=job.method,
                    coverage=job.coverage,
                    output_path=ply_path,
                    cache_root=cache_root,
                    upstream_sha=upstream_sha,
                    repo_id=repo_id,
                    dtype=dtype,
                    min_depth_m=min_depth_m,
                    max_depth_m=max_depth_m,
                    voxel_size_m=voxel_size_m,
                    raw_direction=raw_direction,
                    scorer=None if job.method == "all-points" else scorers[job.method],
                    allow_replace=True,
                )
                valid_points = summary.valid_points
                retained_points = summary.retained_points
                realized_coverage = summary.realized_coverage
                frames = summary.frames
                fused_points = summary.fused_points
                bounds_min, bounds_max = summary.bounds_min, summary.bounds_max
            record = {
                **expected,
                "ply_path": ply_path.relative_to(root).as_posix(),
                "ply_sha256": _sha256_path(ply_path),
                "frames": frames,
                "valid_points": valid_points,
                "retained_points": retained_points,
                "realized_coverage": realized_coverage,
                "fused_points": fused_points,
                "bounds_min_m": bounds_min.tolist(),
                "bounds_max_m": bounds_max.tolist(),
                "reused": False,
            }
            write_json_artifact(
                {key: value for key, value in record.items() if key != "reused"},
                done_path,
            )
        records.append(record)
        if job.method == "all-points":
            all_points_by_sequence[job.sequence] = record
        if progress is not None:
            progress(
                f"job={number}/{len(jobs)} sequence={job.sequence} "
                f"method={job.method} coverage={job.coverage:.3f} "
                f"reused={int(bool(record['reused']))}"
            )

    manifest = {
        "schema_version": 1,
        "split": split,
        "index_path": index_path.relative_to(root).as_posix(),
        "index_sha256": index_sha,
        "frozen_method_sha256": frozen_sha,
        "methods": list(methods),
        "coverages": list(coverages),
        "voxel_size_m": voxel_size_m,
        "jobs": len(records),
        "records": records,
    }
    write_json_artifact(manifest, output_dir / "manifest.json")
    return manifest


def _read_binary_ply_points(path: Path) -> np.ndarray:
    with path.open("rb") as source:
        lines: list[str] = []
        while True:
            raw = source.readline()
            if not raw:
                raise ValueError(f"truncated PLY header: {path}")
            line = raw.decode("ascii").rstrip("\n")
            lines.append(line)
            if line == "end_header":
                break
        if lines[:2] != ["ply", "format binary_little_endian 1.0"]:
            raise ValueError(f"unsupported PLY format: {path}")
        vertex_lines = [line for line in lines if line.startswith("element vertex ")]
        if len(vertex_lines) != 1:
            raise ValueError(f"invalid PLY vertex declaration: {path}")
        vertex_count = int(vertex_lines[0].split()[2])
        dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
            ],
            align=False,
        )
        records = np.fromfile(source, dtype=dtype, count=vertex_count)
        if records.shape != (vertex_count,) or source.read(1):
            raise ValueError(f"PLY payload size mismatch: {path}")
    points = np.column_stack((records["x"], records["y"], records["z"]))
    if vertex_count == 0 or not np.isfinite(points).all():
        raise ValueError(f"PLY point array must be non-empty and finite: {path}")
    return points


def _atomic_metrics_csv(table: pd.DataFrame, path: Path) -> None:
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


def _save_pointcloud_coverage_figure(
    table: pd.DataFrame, title: str, path: Path
) -> None:
    colors = {
        "all-points": "#111111",
        "raw-confidence": "#E69F00",
        "raw-percentile": "#56B4E9",
        "tta-only": "#009E73",
        "isotonic-raw": "#CC79A7",
        "proposed-logistic": "#D55E00",
    }
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharex=True, sharey=True)
    for method in EXPECTED_RECONSTRUCTION_METHODS:
        selected = table.loc[table["method"] == method].sort_values("target_coverage")
        if selected.empty:
            continue
        for axis, metric in zip(axes, ("precision", "recall", "fscore"), strict=True):
            axis.plot(
                selected["target_coverage"],
                selected[metric],
                color=colors[method],
                marker="o",
                linewidth=1.8,
                markersize=4,
                label=method,
            )
            axis.set_title(metric.capitalize())
            axis.set_xlabel("Per-frame retained coverage")
            axis.set_xlim(0.48, 1.02)
            axis.set_ylim(0.0, 1.02)
            axis.grid(alpha=0.25)
    axes[0].set_ylabel("Score at 0.05 m")
    handles, labels = axes[-1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    figure.suptitle(title)
    figure.tight_layout(rect=(0, 0.14, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-", suffix=".png", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, dpi=160)
        os.replace(temporary, path)
    finally:
        plt.close(figure)
        temporary.unlink(missing_ok=True)


def evaluate_pointcloud_directory(
    pointcloud_dir: Path,
    *,
    split: str,
    threshold_m: float,
    output_path: Path,
    figures_root: Path,
    root: Path,
) -> pd.DataFrame:
    """Evaluate every strict reconstruction record against its sequence GT."""
    manifest = json.loads(
        (pointcloud_dir / "manifest.json").read_text(encoding="utf-8")
    )
    if (
        not isinstance(manifest, dict)
        or manifest.get("split") != split
        or tuple(manifest.get("methods", ())) != EXPECTED_RECONSTRUCTION_METHODS
        or not isinstance(manifest.get("records"), list)
    ):
        raise ValueError("invalid reconstruction manifest")
    records = manifest["records"]
    sequences = tuple(sorted({str(record["sequence"]) for record in records}))
    rows: list[dict[str, object]] = []
    for sequence in sequences:
        sequence_records = [record for record in records if record["sequence"] == sequence]
        reference_records = [
            record for record in sequence_records if record["method"] == "ground-truth"
        ]
        if len(reference_records) != 1:
            raise ValueError(f"sequence {sequence} must have exactly one ground truth")
        reference_record = reference_records[0]
        reference_path = root / str(reference_record["ply_path"])
        if _sha256_path(reference_path) != reference_record["ply_sha256"]:
            raise ValueError(f"ground-truth PLY SHA mismatch: {sequence}")
        reference = _read_binary_ply_points(reference_path)
        for record in sequence_records:
            method = str(record["method"])
            if method == "ground-truth":
                continue
            predicted_path = root / str(record["ply_path"])
            if _sha256_path(predicted_path) != record["ply_sha256"]:
                raise ValueError(f"predicted PLY SHA mismatch: {sequence}/{method}")
            predicted = _read_binary_ply_points(predicted_path)
            metrics = pointcloud_metrics(predicted, reference, threshold_m)
            rows.append(
                {
                    "split": split,
                    "aggregation": "sequence",
                    "sequence": sequence,
                    "method": method,
                    "target_coverage": float(record["target_coverage"]),
                    "realized_coverage": float(record["realized_coverage"]),
                    "precision": metrics.precision,
                    "recall": metrics.recall,
                    "fscore": metrics.fscore,
                    "predicted_points": metrics.predicted_points,
                    "reference_points": metrics.reference_points,
                    "threshold_m": metrics.threshold_m,
                    "voxel_size_m": float(record["voxel_size_m"]),
                }
            )
    sequence_table = pd.DataFrame(rows)
    if sequence_table.empty:
        raise ValueError("reconstruction manifest has no predicted point clouds")
    macro_rows = []
    for (method, coverage), group in sequence_table.groupby(
        ["method", "target_coverage"], sort=False
    ):
        macro_rows.append(
            {
                "split": split,
                "aggregation": "macro_mean",
                "sequence": "__macro__",
                "method": method,
                "target_coverage": float(coverage),
                "realized_coverage": float(group["realized_coverage"].mean()),
                "precision": float(group["precision"].mean()),
                "recall": float(group["recall"].mean()),
                "fscore": float(group["fscore"].mean()),
                "predicted_points": float(group["predicted_points"].mean()),
                "reference_points": float(group["reference_points"].mean()),
                "threshold_m": float(threshold_m),
                "voxel_size_m": float(group["voxel_size_m"].iloc[0]),
            }
        )
    table = pd.concat((sequence_table, pd.DataFrame(macro_rows)), ignore_index=True)
    _atomic_metrics_csv(table, output_path)
    for sequence in sequences:
        selected = sequence_table.loc[sequence_table["sequence"] == sequence]
        _save_pointcloud_coverage_figure(
            selected,
            f"{sequence}: fused point-cloud metrics",
            figures_root / f"{sequence}-precision-recall-coverage.png",
        )
    _save_pointcloud_coverage_figure(
        table.loc[table["aggregation"] == "macro_mean"],
        "Macro mean: fused point-cloud metrics",
        figures_root / "macro-precision-recall-coverage.png",
    )
    return table
