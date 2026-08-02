from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from trustdepth3d.features.tta import (
    TTA_NAMES,
    TTA_PROTOCOL_VERSION,
    TTAPrediction,
    collect_tta_predictions_with_performance,
)
from trustdepth3d.metrics.depth import compute_depth_metrics
from trustdepth3d.types import DepthPrediction


@dataclass(frozen=True)
class CacheIdentity:
    payload: dict[str, object]
    digest: str


@dataclass(frozen=True)
class CachedPrediction:
    depth_m: np.ndarray
    raw_confidence: np.ndarray
    metadata: dict[str, object]


@dataclass(frozen=True)
class CachedTTAPredictions:
    predictions: dict[str, TTAPrediction]
    metadata: dict[str, object]


@dataclass(frozen=True)
class InferenceResult:
    total: int
    succeeded: int
    reused: int
    failed: int
    exit_code: int
    frame_results: list[dict[str, object]]


@dataclass(frozen=True)
class EvaluationResult:
    succeeded: int
    failed: int
    exit_code: int


@dataclass(frozen=True)
class CacheSummaryResult:
    payload: dict[str, object]
    exit_code: int


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_cache_key(
    rgb_path: Path,
    intrinsics: np.ndarray,
    upstream_sha: str,
    repo_id: str,
    resolution_level: int,
    dtype: str,
) -> CacheIdentity:
    if not rgb_path.is_file():
        raise ValueError(f"RGB path is not a file: {rgb_path}")
    matrix = np.asarray(intrinsics)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("intrinsics must be a finite 3x3 matrix")
    canonical_k = np.ascontiguousarray(matrix.astype(np.float32, copy=False))
    payload: dict[str, object] = {
        "upstream_sha": upstream_sha,
        "repo_id": repo_id,
        "resolution_level": resolution_level,
        "rgb_sha256": _sha256_file(rgb_path),
        "intrinsics_sha256": hashlib.sha256(canonical_k.tobytes(order="C")).hexdigest(),
        "dtype": dtype,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return CacheIdentity(payload=payload, digest=hashlib.sha256(canonical.encode("utf-8")).hexdigest())


def build_tta_cache_key(
    rgb_path: Path,
    intrinsics: np.ndarray,
    upstream_sha: str,
    repo_id: str,
    dtype: str,
) -> CacheIdentity:
    """Build an identity for the frozen four-variant TTA protocol."""
    if not rgb_path.is_file():
        raise ValueError(f"RGB path is not a file: {rgb_path}")
    matrix = np.asarray(intrinsics)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("intrinsics must be a finite 3x3 matrix")
    canonical_k = np.ascontiguousarray(matrix.astype(np.float32, copy=False))
    payload: dict[str, object] = {
        "upstream_sha": upstream_sha,
        "repo_id": repo_id,
        "tta_protocol": TTA_PROTOCOL_VERSION,
        "rgb_sha256": _sha256_file(rgb_path),
        "intrinsics_sha256": hashlib.sha256(canonical_k.tobytes(order="C")).hexdigest(),
        "dtype": dtype,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return CacheIdentity(payload=payload, digest=hashlib.sha256(canonical.encode("utf-8")).hexdigest())


def _strict_json(source: str) -> object:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(source, parse_constant=reject_constant)


def _finite_nonnegative(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and np.isfinite(value)
        and value >= 0
    )


def _metadata_matches_arrays(metadata: object, depth: np.ndarray, confidence: np.ndarray) -> bool:
    if not isinstance(metadata, dict):
        return False
    identity = metadata.get("cache_identity")
    cache_key = metadata.get("cache_key")
    identity_keys = {
        "upstream_sha", "repo_id", "resolution_level", "rgb_sha256", "intrinsics_sha256", "dtype"
    }
    if not isinstance(identity, dict) or set(identity) != identity_keys or not isinstance(cache_key, str):
        return False
    if (
        not all(isinstance(identity[name], str) for name in identity_keys - {"resolution_level"})
        or isinstance(identity["resolution_level"], bool)
        or not isinstance(identity["resolution_level"], int)
    ):
        return False
    try:
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return False
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != cache_key:
        return False
    return (
        metadata.get("depth_shape") == list(depth.shape)
        and metadata.get("depth_dtype") == "float32"
        and metadata.get("raw_confidence_shape") == list(confidence.shape)
        and metadata.get("raw_confidence_dtype") == "float32"
        and _finite_nonnegative(metadata.get("latency_ms"))
        and _finite_nonnegative(metadata.get("peak_vram_mb"))
    )


def load_complete_cache(cache_dir: Path) -> CachedPrediction | None:
    try:
        metadata = _strict_json((cache_dir / "meta.json").read_text(encoding="utf-8"))
        depth = np.load(cache_dir / "depth.npy", allow_pickle=False)
        confidence = np.load(cache_dir / "raw_confidence.npy", allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if (
        depth.dtype != np.float32
        or confidence.dtype != np.float32
        or depth.ndim != 2
        or confidence.shape != depth.shape
        or not np.isfinite(depth).all()
        or not np.isfinite(confidence).all()
        or not np.all(depth > 0)
        or not _metadata_matches_arrays(metadata, depth, confidence)
    ):
        return None
    return CachedPrediction(depth, confidence, metadata)  # type: ignore[arg-type]


def load_complete_tta_cache(cache_dir: Path) -> CachedTTAPredictions | None:
    """Load a strict, complete four-variant TTA cache or return ``None``."""
    try:
        metadata = _strict_json((cache_dir / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(metadata, dict) or set(metadata) != {
        "schema_version",
        "cache_key",
        "cache_identity",
        "tta_protocol",
        "variants",
        "total_latency_ms",
        "peak_vram_mb",
    }:
        return None
    identity = metadata.get("cache_identity")
    if not isinstance(identity, dict) or set(identity) != {
        "upstream_sha",
        "repo_id",
        "tta_protocol",
        "rgb_sha256",
        "intrinsics_sha256",
        "dtype",
    }:
        return None
    if identity.get("tta_protocol") != TTA_PROTOCOL_VERSION:
        return None
    try:
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return None
    if (
        metadata.get("schema_version") != 1
        or metadata.get("tta_protocol") != TTA_PROTOCOL_VERSION
        or metadata.get("cache_key") != hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        or not _finite_nonnegative(metadata.get("total_latency_ms"))
        or not _finite_nonnegative(metadata.get("peak_vram_mb"))
    ):
        return None
    variants = metadata.get("variants")
    if not isinstance(variants, dict) or set(variants) != set(TTA_NAMES):
        return None
    predictions: dict[str, TTAPrediction] = {}
    try:
        for name in TTA_NAMES:
            variant_meta = variants[name]
            if not isinstance(variant_meta, dict) or set(variant_meta) != {
                "resolution_level",
                "depth_shape",
                "depth_dtype",
                "raw_confidence_shape",
                "raw_confidence_dtype",
                "latency_ms",
                "peak_vram_mb",
            }:
                return None
            depth = np.load(cache_dir / f"{name}-depth.npy", allow_pickle=False)
            confidence = np.load(
                cache_dir / f"{name}-raw-confidence.npy", allow_pickle=False
            )
            level = variant_meta["resolution_level"]
            if (
                depth.dtype != np.float32
                or confidence.dtype != np.float32
                or depth.ndim != 2
                or confidence.shape != depth.shape
                or variant_meta["depth_shape"] != list(depth.shape)
                or variant_meta["raw_confidence_shape"] != list(confidence.shape)
                or variant_meta["depth_dtype"] != "float32"
                or variant_meta["raw_confidence_dtype"] != "float32"
                or isinstance(level, bool)
                or not isinstance(level, int)
                or not _finite_nonnegative(variant_meta["latency_ms"])
                or not _finite_nonnegative(variant_meta["peak_vram_mb"])
            ):
                return None
            predictions[name] = TTAPrediction(name, depth, confidence, level)
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return CachedTTAPredictions(predictions, metadata)


def _validated_row(row: Mapping[str, object]) -> tuple[Path, np.ndarray]:
    required = {
        "rgb_path", "depth_path", "intrinsics", "pose_t_xyz_q_xyzw", "sequence", "split", "timestamp_s"
    }
    if set(row) != required:
        raise ValueError("sampled index row has invalid schema")
    if not isinstance(row["split"], str) or not isinstance(row["sequence"], str):
        raise TypeError("sampled index row has invalid schema")
    timestamp = row["timestamp_s"]
    if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not np.isfinite(timestamp):
        raise ValueError("sampled index timestamp must be finite")
    rgb_path = Path(str(row["rgb_path"]))
    if not rgb_path.is_file():
        raise ValueError(f"RGB path is not a file: {rgb_path}")
    intrinsics = np.asarray(row["intrinsics"], dtype=np.float32)
    if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
        raise ValueError("intrinsics must be a finite 3x3 matrix")
    pose = np.asarray(row["pose_t_xyz_q_xyzw"], dtype=np.float32)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("pose_t_xyz_q_xyzw must be a finite shape-(7,) vector")
    return rgb_path, intrinsics


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        return np.asarray(opened.convert("RGB"), dtype=np.uint8)


def _save_cache(cache_dir: Path, key: CacheIdentity, prediction: DepthPrediction) -> None:
    depth = np.asarray(prediction.depth_m, dtype=np.float32)
    confidence = np.asarray(prediction.raw_confidence, dtype=np.float32)
    if depth.shape != confidence.shape or not np.isfinite(depth).all() or not np.isfinite(confidence).all():
        raise ValueError("prediction arrays must be finite and shape-aligned")
    if cache_dir.exists():
        raise ValueError(f"invalid or incomplete cache already exists: {cache_dir}")
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{cache_dir.name}.tmp-", dir=cache_dir.parent))
    try:
        np.save(temporary / "depth.npy", depth)
        np.save(temporary / "raw_confidence.npy", confidence)
        metadata = {
            "cache_key": key.digest,
            "cache_identity": key.payload,
            "depth_shape": list(depth.shape),
            "depth_dtype": "float32",
            "raw_confidence_shape": list(confidence.shape),
            "raw_confidence_dtype": "float32",
            "latency_ms": float(prediction.latency_ms),
            "peak_vram_mb": float(prediction.peak_vram_mb),
        }
        (temporary / "meta.json").write_text(
            json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, cache_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def _save_tta_cache(
    cache_dir: Path,
    key: CacheIdentity,
    predictions: Mapping[str, TTAPrediction],
    performance: Mapping[str, Mapping[str, float]],
) -> None:
    if tuple(predictions) != TTA_NAMES or tuple(performance) != TTA_NAMES:
        raise ValueError("TTA cache requires the exact frozen variant order")
    if cache_dir.exists():
        raise ValueError(f"invalid or incomplete cache already exists: {cache_dir}")
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{cache_dir.name}.tmp-", dir=cache_dir.parent))
    try:
        variant_meta: dict[str, object] = {}
        for name in TTA_NAMES:
            prediction = predictions[name]
            depth = np.asarray(prediction.depth_m, dtype=np.float32)
            confidence = np.asarray(prediction.raw_confidence, dtype=np.float32)
            if depth.shape != confidence.shape or not np.isfinite(depth).all() or not np.isfinite(confidence).all():
                raise ValueError("TTA prediction arrays must be finite and shape-aligned")
            np.save(temporary / f"{name}-depth.npy", depth)
            np.save(temporary / f"{name}-raw-confidence.npy", confidence)
            timing = performance[name]
            latency_ms = float(timing["latency_ms"])
            peak_vram_mb = float(timing["peak_vram_mb"])
            if not np.isfinite((latency_ms, peak_vram_mb)).all() or latency_ms < 0 or peak_vram_mb < 0:
                raise ValueError("TTA performance values must be finite and non-negative")
            variant_meta[name] = {
                "resolution_level": prediction.resolution_level,
                "depth_shape": list(depth.shape),
                "depth_dtype": "float32",
                "raw_confidence_shape": list(confidence.shape),
                "raw_confidence_dtype": "float32",
                "latency_ms": latency_ms,
                "peak_vram_mb": peak_vram_mb,
            }
        total_latency_ms = sum(float(performance[name]["latency_ms"]) for name in TTA_NAMES)
        peak_vram_mb = max(float(performance[name]["peak_vram_mb"]) for name in TTA_NAMES)
        metadata = {
            "schema_version": 1,
            "cache_key": key.digest,
            "cache_identity": key.payload,
            "tta_protocol": TTA_PROTOCOL_VERSION,
            "variants": variant_meta,
            "total_latency_ms": total_latency_ms,
            "peak_vram_mb": peak_vram_mb,
        }
        (temporary / "meta.json").write_text(
            json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, cache_dir)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def run_index_inference(
    rows: list[Mapping[str, object]],
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    resolution_level: int,
    dtype: str,
    adapter_factory: Callable[[], Any],
    failure_jsonl: Path | None = None,
    variant: str = "base",
    resume: bool = False,
) -> InferenceResult:
    if variant not in {"base", "flip-l5", "tta-v1"}:
        raise ValueError(f"unsupported inference variant: {variant}")
    if variant == "tta-v1" and resolution_level != 5:
        raise ValueError("tta-v1 requires base resolution level 5")
    adapter: Any | None = None
    records: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    seen: set[tuple[str, float]] = set()
    # This pass deliberately precedes adapter construction: malformed indexes never load a model.
    if not rows:
        raise ValueError("sampled index is empty")
    for row in rows:
        _validated_row(row)
        row_key = (str(row["sequence"]), float(row["timestamp_s"]))
        if row_key in seen:
            raise ValueError("sampled index has duplicate sequence/timestamp")
        seen.add(row_key)
    seen.clear()
    for row in rows:
        started = time.perf_counter()
        try:
            rgb_path, intrinsics = _validated_row(row)
            identity = (
                build_tta_cache_key(rgb_path, intrinsics, upstream_sha, repo_id, dtype)
                if variant == "tta-v1"
                else build_cache_key(
                    rgb_path, intrinsics, upstream_sha, repo_id, resolution_level, dtype
                )
            )
            row_key = (str(row["sequence"]), float(row["timestamp_s"]))
            if row_key in seen:
                raise ValueError("sampled index has duplicate sequence/timestamp")
            seen.add(row_key)
            cache_dir = cache_root / variant / identity.digest
            cached_tta = load_complete_tta_cache(cache_dir) if variant == "tta-v1" else None
            cached = load_complete_cache(cache_dir) if variant != "tta-v1" else None
            if cached_tta is not None and cached_tta.metadata["cache_key"] == identity.digest:
                variants = cached_tta.metadata["variants"]
                records.append(
                    {
                        "cache_key": identity.digest,
                        "reused": True,
                        "latency_ms": cached_tta.metadata["total_latency_ms"],
                        "peak_vram_mb": cached_tta.metadata["peak_vram_mb"],
                        "variant_latencies_ms": {
                            name: variants[name]["latency_ms"] for name in TTA_NAMES  # type: ignore[index]
                        },
                    }
                )
                continue
            if cached is not None and cached.metadata["cache_key"] == identity.digest:
                records.append({"cache_key": identity.digest, "reused": True, "latency_ms": cached.metadata["latency_ms"], "peak_vram_mb": cached.metadata["peak_vram_mb"]})
                continue
            if cache_dir.exists():
                if not resume:
                    raise ValueError("cache exists but is not reusable")
                if cache_dir.is_dir() and not cache_dir.is_symlink():
                    shutil.rmtree(cache_dir)
                else:
                    cache_dir.unlink()
            if adapter is None:
                adapter = adapter_factory()
            if variant == "tta-v1":
                predictions, performance = collect_tta_predictions_with_performance(
                    adapter, _read_rgb(rgb_path), intrinsics
                )
                _save_tta_cache(cache_dir, identity, predictions, performance)
                variant_latencies = {
                    name: float(performance[name]["latency_ms"]) for name in TTA_NAMES
                }
                records.append(
                    {
                        "cache_key": identity.digest,
                        "reused": False,
                        "latency_ms": sum(variant_latencies.values()),
                        "peak_vram_mb": max(
                            float(performance[name]["peak_vram_mb"]) for name in TTA_NAMES
                        ),
                        "variant_latencies_ms": variant_latencies,
                    }
                )
                continue
            if variant == "flip-l5":
                prediction = adapter.predict(
                    _read_rgb(rgb_path),
                    intrinsics,
                    resolution_level,
                    horizontal_flip=True,
                )
            else:
                prediction = adapter.predict(_read_rgb(rgb_path), intrinsics, resolution_level)
            _save_cache(cache_dir, identity, prediction)
            records.append({"cache_key": identity.digest, "reused": False, "latency_ms": prediction.latency_ms, "peak_vram_mb": prediction.peak_vram_mb})
        except Exception as exc:  # noqa: BLE001 - per-frame failures are intentionally isolated.
            failures.append({"error": str(exc), "row": dict(row)})
        finally:
            _ = time.perf_counter() - started
    if failure_jsonl is not None:
        failure_jsonl.parent.mkdir(parents=True, exist_ok=True)
        failure_jsonl.write_text(
            "".join(json.dumps(item, sort_keys=True, separators=(",", ":")) + "\n" for item in failures),
            encoding="utf-8",
        )
    succeeded = len(records)
    failed = len(failures)
    total = len(rows)
    return InferenceResult(total, succeeded, sum(bool(record["reused"]) for record in records), failed, int(succeeded / total < 0.95), records)


def _load_index(index_path: Path, split: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for line in index_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("split") != split:
            raise ValueError("sampled index split/schema mismatch")
        _validated_row(row)
        rows.append(row)
    return rows


def summarize_base_cache(
    split_indexes: Mapping[str, Path],
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    resolution_level: int,
    dtype: str,
    output_path: Path,
) -> CacheSummaryResult:
    if not split_indexes:
        raise ValueError("at least one split index is required")
    split_payloads: dict[str, object] = {}
    global_total = 0
    global_complete = 0
    global_missing = 0
    global_invalid = 0
    global_bytes = 0
    exit_code = 0
    for split, index_path in split_indexes.items():
        if not split:
            raise ValueError("split name must not be empty")
        rows = _load_index(index_path, split)
        complete = 0
        missing = 0
        invalid = 0
        cache_bytes = 0
        for row in rows:
            rgb_path, intrinsics = _validated_row(row)
            identity = build_cache_key(
                rgb_path, intrinsics, upstream_sha, repo_id, resolution_level, dtype
            )
            cache_dir = cache_root / "base" / identity.digest
            if not cache_dir.exists():
                missing += 1
                continue
            cached = load_complete_cache(cache_dir)
            if cached is None or cached.metadata.get("cache_key") != identity.digest:
                invalid += 1
                continue
            complete += 1
            cache_bytes += sum(
                (cache_dir / filename).stat().st_size
                for filename in ("depth.npy", "raw_confidence.npy", "meta.json")
            )
        total = len(rows)
        success_rate = complete / total if total else 0.0
        if success_rate < 0.95:
            exit_code = 1
        split_payloads[split] = {
            "total": total,
            "complete": complete,
            "missing": missing,
            "invalid": invalid,
            "success_rate": success_rate,
            "cache_bytes": cache_bytes,
        }
        global_total += total
        global_complete += complete
        global_missing += missing
        global_invalid += invalid
        global_bytes += cache_bytes
    payload: dict[str, object] = {
        "schema_version": 1,
        "variant": "base",
        "splits": split_payloads,
        "global": {
            "total": global_total,
            "complete": global_complete,
            "missing": global_missing,
            "invalid": global_invalid,
            "success_rate": global_complete / global_total if global_total else 0.0,
            "cache_bytes": global_bytes,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.tmp-", dir=output_path.parent
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(
            json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return CacheSummaryResult(payload=payload, exit_code=exit_code)


def summarize_tta_cache(
    split_indexes: Mapping[str, Path],
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    dtype: str,
    output_path: Path,
) -> CacheSummaryResult:
    """Validate every expected exact-key frozen TTA cache entry."""
    if not split_indexes:
        raise ValueError("at least one split index is required")
    split_payloads: dict[str, object] = {}
    global_total = 0
    global_complete = 0
    global_missing = 0
    global_invalid = 0
    global_bytes = 0
    exit_code = 0
    filenames = (
        "meta.json",
        *(f"{name}-depth.npy" for name in TTA_NAMES),
        *(f"{name}-raw-confidence.npy" for name in TTA_NAMES),
    )
    for split, index_path in split_indexes.items():
        if not split:
            raise ValueError("split name must not be empty")
        rows = _load_index(index_path, split)
        complete = 0
        missing = 0
        invalid = 0
        cache_bytes = 0
        for row in rows:
            rgb_path, intrinsics = _validated_row(row)
            identity = build_tta_cache_key(rgb_path, intrinsics, upstream_sha, repo_id, dtype)
            cache_dir = cache_root / "tta-v1" / identity.digest
            if not cache_dir.exists():
                missing += 1
                continue
            cached = load_complete_tta_cache(cache_dir)
            if (
                cached is None
                or cached.metadata.get("cache_key") != identity.digest
                or cached.metadata.get("cache_identity") != identity.payload
            ):
                invalid += 1
                continue
            complete += 1
            cache_bytes += sum((cache_dir / filename).stat().st_size for filename in filenames)
        total = len(rows)
        success_rate = complete / total if total else 0.0
        if success_rate < 0.95:
            exit_code = 1
        split_payloads[split] = {
            "total": total,
            "complete": complete,
            "missing": missing,
            "invalid": invalid,
            "success_rate": success_rate,
            "cache_bytes": cache_bytes,
        }
        global_total += total
        global_complete += complete
        global_missing += missing
        global_invalid += invalid
        global_bytes += cache_bytes
    payload: dict[str, object] = {
        "schema_version": 1,
        "variant": "tta-v1",
        "tta_protocol": TTA_PROTOCOL_VERSION,
        "splits": split_payloads,
        "global": {
            "total": global_total,
            "complete": global_complete,
            "missing": global_missing,
            "invalid": global_invalid,
            "success_rate": global_complete / global_total if global_total else 0.0,
            "cache_bytes": global_bytes,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.tmp-", dir=output_path.parent
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(
            json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return CacheSummaryResult(payload=payload, exit_code=exit_code)


def _percentiles(values: np.ndarray) -> dict[str, float]:
    return {f"p{point}": float(np.percentile(values, point)) for point in (10, 50, 90)}


def _write_fixed_range_figures(root: Path, frame_id: str, rgb_path: Path, gt: np.ndarray, pred: np.ndarray) -> None:
    output = root / frame_id
    output.mkdir(parents=True, exist_ok=True)
    Image.open(rgb_path).convert("RGB").save(output / "rgb.png")
    def encode(values: np.ndarray, lower: float, upper: float) -> Image.Image:
        clipped = np.nan_to_num(np.clip(values, lower, upper), nan=lower)
        return Image.fromarray(np.rint((clipped - lower) * 255 / (upper - lower)).astype(np.uint8))
    encode(gt, 0.3, 8.0).save(output / "gt_depth.png")
    encode(pred, 0.3, 8.0).save(output / "pred_depth.png")
    encode(np.abs(np.log(pred) - np.log(gt)), 0.0, 1.0).save(output / "abs_log_error.png")


def evaluate_depth_index(
    index_path: Path,
    cache_root: Path,
    upstream_sha: str,
    repo_id: str,
    resolution_level: int,
    dtype: str,
    output_path: Path,
    figures_root: Path,
    split: str = "debug",
    variant: str = "base",
) -> EvaluationResult:
    rows = _load_index(index_path, split)
    frame_metrics: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    pooled_pred: list[np.ndarray] = []
    pooled_gt: list[np.ndarray] = []
    successes: list[tuple[str, Path, np.ndarray, np.ndarray]] = []
    for number, row in enumerate(rows):
        try:
            rgb_path, intrinsics = _validated_row(row)
            identity = build_cache_key(rgb_path, intrinsics, upstream_sha, repo_id, resolution_level, dtype)
            cached = load_complete_cache(cache_root / variant / identity.digest)
            if cached is None or cached.metadata.get("cache_key") != identity.digest:
                raise ValueError("missing or invalid complete cache")
            raw_gt = cv2.imread(str(row["depth_path"]), cv2.IMREAD_UNCHANGED)
            if raw_gt is None or raw_gt.dtype != np.uint16:
                raise ValueError("TUM depth image must be uint16")
            gt = raw_gt.astype(np.float32) / 5000.0
            gt[raw_gt == 0] = np.nan
            pred = cached.depth_m
            if pred.shape != gt.shape:
                raise ValueError("prediction/GT shape mismatch")
            mask = (gt >= 0.3) & (gt <= 8.0) & np.isfinite(pred) & (pred > 0)
            metrics = compute_depth_metrics(pred, gt, mask)
            frame_id = f"{number:04d}-{identity.digest[:12]}"
            frame_metrics.append({"frame_id": frame_id, "metrics": metrics.__dict__, "latency_ms": cached.metadata["latency_ms"], "peak_vram_mb": cached.metadata["peak_vram_mb"]})
            pooled_pred.append(pred[mask])
            pooled_gt.append(gt[mask])
            successes.append((frame_id, rgb_path, gt, pred))
        except Exception as exc:  # noqa: BLE001 - evaluation must record every bad frame.
            failures.append({"error": str(exc), "row": row})
    if pooled_pred:
        global_metrics = compute_depth_metrics(np.concatenate(pooled_pred), np.concatenate(pooled_gt), np.ones(sum(len(value) for value in pooled_pred), dtype=bool)).__dict__
    else:
        global_metrics = None
    checks: list[dict[str, object]] = []
    for index in sorted({0, len(successes) // 2, len(successes) - 1}):
        if not successes:
            break
        frame_id, rgb_path, gt, pred = successes[index]
        valid = np.isfinite(gt) & (gt > 0) & np.isfinite(pred) & (pred > 0)
        checks.append({"frame_id": frame_id, "gt_m": _percentiles(gt[valid]), "pred_m": _percentiles(pred[valid])})
        _write_fixed_range_figures(figures_root, frame_id, rgb_path, gt, pred)
    latencies = [float(item["latency_ms"]) for item in frame_metrics]
    payload = {"per_frame": frame_metrics, "global": global_metrics, "succeeded_frames": len(frame_metrics), "failed_frames": len(failures), "failures": failures, "inference": {"mean_latency_ms": float(np.mean(latencies)) if latencies else None, "p95_latency_ms": float(np.percentile(latencies, 95)) if latencies else None, "max_peak_vram_mb": max((float(item["peak_vram_mb"]) for item in frame_metrics), default=None)}, "unit_checks": checks, "figure_ranges": {"depth_m": [0.3, 8.0], "abs_log_error": [0.0, 1.0]}}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return EvaluationResult(len(frame_metrics), len(failures), int(bool(failures) or global_metrics is None))
