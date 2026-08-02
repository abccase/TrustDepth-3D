from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from trustdepth3d.pipelines.infer import (
    _write_fixed_range_figures,
    build_cache_key,
    evaluate_depth_index,
    load_complete_cache,
    run_index_inference,
)
from trustdepth3d.types import DepthPrediction


def _prediction(value: float = 1.0) -> DepthPrediction:
    return DepthPrediction(
        depth_m=np.full((2, 2), value, dtype=np.float32),
        raw_confidence=np.full((2, 2), 0.2, dtype=np.float32),
        points_camera_m=np.zeros((2, 2, 3), dtype=np.float32),
        intrinsics=np.eye(3, dtype=np.float32),
        latency_ms=12.0,
        peak_vram_mb=34.0,
    )


def _row(tmp_path: Path, name: str = "one") -> dict[str, object]:
    rgb = tmp_path / f"{name}.png"
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(rgb)
    depth = tmp_path / f"{name}-depth.png"
    cv2.imwrite(str(depth), np.array([[5000, 10000], [0, 5000]], dtype=np.uint16))
    return {
        "rgb_path": str(rgb), "depth_path": str(depth), "intrinsics": np.eye(3).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7, dtype=np.float32).tolist(),
        "sequence": "fixture", "split": "debug", "timestamp_s": 1.0,
    }


def test_cache_key_exposes_all_frozen_identity_components(tmp_path: Path) -> None:
    """Dropping any identity component must change a cache identity rather than reusing inference."""
    row = _row(tmp_path)
    identity = build_cache_key(
        rgb_path=Path(str(row["rgb_path"])), intrinsics=np.eye(3), upstream_sha="upstream",
        repo_id="repo", resolution_level=5, dtype="float16",
    )
    assert set(identity.payload) == {
        "upstream_sha", "repo_id", "resolution_level", "rgb_sha256", "intrinsics_sha256", "dtype"
    }
    assert identity.digest != build_cache_key(Path(str(row["rgb_path"])), np.eye(3), "changed", "repo", 5, "float16").digest
    assert identity.digest != build_cache_key(Path(str(row["rgb_path"])), np.eye(3), "upstream", "repo", 3, "float16").digest
    with pytest.raises(ValueError, match="intrinsics"):
        build_cache_key(Path(str(row["rgb_path"])), np.ones((2, 2)), "u", "r", 5, "float16")
    with pytest.raises(ValueError, match="RGB"):
        build_cache_key(tmp_path / "missing.png", np.eye(3), "u", "r", 5, "float16")


def test_exact_complete_cache_reuses_without_adapter_call(tmp_path: Path) -> None:
    """Removing exact-key reuse would invoke the adapter and fail this cache boundary test."""
    row = _row(tmp_path)
    calls = 0

    class Adapter:
        def predict(self, *_: object) -> DepthPrediction:
            nonlocal calls
            calls += 1
            return _prediction()

    args = {"rows": [row], "cache_root": tmp_path / "cache", "upstream_sha": "u", "repo_id": "r", "resolution_level": 5, "dtype": "float16"}
    first = run_index_inference(adapter_factory=Adapter, **args)
    second = run_index_inference(adapter_factory=Adapter, **args)
    assert (first.succeeded, first.reused, calls) == (1, 0, 1)
    assert (second.succeeded, second.reused, calls) == (1, 1, 1)
    assert second.frame_results[0]["latency_ms"] == 12.0
    cached = load_complete_cache(tmp_path / "cache" / "base" / first.frame_results[0]["cache_key"])
    assert cached is not None and cached.depth_m.dtype == np.float32


def test_flip_l5_variant_requests_horizontal_flip_and_uses_isolated_cache(tmp_path: Path) -> None:
    row = _row(tmp_path)
    calls: list[tuple[int, bool]] = []

    class Adapter:
        def predict(
            self,
            _rgb: np.ndarray,
            _intrinsics: np.ndarray,
            resolution_level: int,
            *,
            horizontal_flip: bool = False,
        ) -> DepthPrediction:
            calls.append((resolution_level, horizontal_flip))
            return _prediction()

    result = run_index_inference(
        [row],
        tmp_path / "cache",
        "u",
        "r",
        5,
        "float16",
        Adapter,
        variant="flip-l5",
    )

    assert result.succeeded == 1
    assert calls == [(5, True)]
    assert (tmp_path / "cache" / "flip-l5" / str(result.frame_results[0]["cache_key"])).is_dir()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda meta: meta.pop("cache_identity"),
        lambda meta: meta.__setitem__("cache_key", "not-the-digest"),
        lambda meta: meta.__setitem__("depth_shape", [9, 9]),
        lambda meta: meta.__setitem__("raw_confidence_dtype", "float64"),
        lambda meta: meta.__setitem__("latency_ms", float("inf")),
        lambda meta: meta.__setitem__("peak_vram_mb", -1.0),
    ],
)
def test_cache_loader_rejects_corrupt_metadata(tmp_path: Path, mutation) -> None:
    """Any malformed identity, array contract, or performance metadata must disable reuse."""
    row = _row(tmp_path)
    result = run_index_inference([row], tmp_path / "cache", "u", "r", 5, "float16", lambda: type("A", (), {"predict": lambda *_: _prediction()})())
    cache_dir = tmp_path / "cache" / "base" / result.frame_results[0]["cache_key"]
    metadata = json.loads((cache_dir / "meta.json").read_text())
    mutation(metadata)
    (cache_dir / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")

    assert load_complete_cache(cache_dir) is None


@pytest.mark.parametrize("corruption", ["invalid_json", "nan_json", "wrong_dtype", "wrong_shape", "nonfinite_array"])
def test_cache_loader_rejects_corrupt_serialization_and_arrays(tmp_path: Path, corruption: str) -> None:
    """Bad JSON or array files must not masquerade as a complete cache entry."""
    row = _row(tmp_path)
    result = run_index_inference([row], tmp_path / "cache", "u", "r", 5, "float16", lambda: type("A", (), {"predict": lambda *_: _prediction()})())
    cache_dir = tmp_path / "cache" / "base" / result.frame_results[0]["cache_key"]
    if corruption == "invalid_json":
        (cache_dir / "meta.json").write_text("{", encoding="utf-8")
    elif corruption == "nan_json":
        metadata = json.loads((cache_dir / "meta.json").read_text())
        metadata["latency_ms"] = float("nan")
        (cache_dir / "meta.json").write_text(json.dumps(metadata, allow_nan=True), encoding="utf-8")
    elif corruption == "wrong_dtype":
        np.save(cache_dir / "depth.npy", np.ones((2, 2), dtype=np.float64))
    elif corruption == "wrong_shape":
        np.save(cache_dir / "raw_confidence.npy", np.ones((1, 4), dtype=np.float32))
    else:
        np.save(cache_dir / "depth.npy", np.full((2, 2), np.nan, dtype=np.float32))

    assert load_complete_cache(cache_dir) is None


def test_corrupt_same_key_cache_is_a_frame_failure_not_model_reuse(tmp_path: Path) -> None:
    """A bad existing exact-key directory cannot be overwritten or silently recomputed."""
    row = _row(tmp_path)
    first = run_index_inference([row], tmp_path / "cache", "u", "r", 5, "float16", lambda: type("A", (), {"predict": lambda *_: _prediction()})())
    cache_dir = tmp_path / "cache" / "base" / first.frame_results[0]["cache_key"]
    (cache_dir / "meta.json").write_text("{}", encoding="utf-8")
    result = run_index_inference([row], tmp_path / "cache", "u", "r", 5, "float16", lambda: (_ for _ in ()).throw(AssertionError("no adapter")))

    assert (result.succeeded, result.failed) == (0, 1)


def test_preflight_accepts_real_seven_field_schema_before_constructing_adapter(tmp_path: Path) -> None:
    """Rejecting Day 6 provenance rows or constructing before validation breaks normal inference."""
    row = _row(tmp_path)
    created = False
    def factory():
        nonlocal created
        created = True
        return type("A", (), {"predict": lambda *_: _prediction()})()

    result = run_index_inference([row], tmp_path / "cache", "u", "r", 5, "float16", factory)

    assert result.succeeded == 1
    assert created
    assert set(row) == {"rgb_path", "depth_path", "intrinsics", "pose_t_xyz_q_xyzw", "sequence", "split", "timestamp_s"}


def test_empty_index_fails_before_adapter_factory() -> None:
    """An empty benchmark must not be accepted or create a model adapter."""
    def factory():
        raise AssertionError("adapter must not be constructed")

    with pytest.raises(ValueError, match="empty"):
        run_index_inference([], Path("unused"), "u", "r", 5, "float16", factory)


def test_exact_95_percent_success_is_accepted(tmp_path: Path) -> None:
    """Changing the pre-registered `< 0.95` gate to `<=` must fail this test."""
    rows = []
    for index in range(20):
        row = _row(tmp_path, str(index))
        row["timestamp_s"] = float(index)
        Image.fromarray(np.full((2, 2, 3), index, dtype=np.uint8)).save(row["rgb_path"])
        rows.append(row)
    class Adapter:
        def predict(self, rgb: np.ndarray, *_: object) -> DepthPrediction:
            if rgb[0, 0, 0] == 19:
                raise RuntimeError("last fails")
            return _prediction()

    result = run_index_inference(rows, tmp_path / "cache", "u", "r", 5, "float16", Adapter)
    assert (result.succeeded, result.failed, result.exit_code) == (19, 1, 0)


def test_inference_continues_after_frame_error_and_reports_below_95_percent(tmp_path: Path) -> None:
    """Stopping on one frame error or accepting 50% success breaks the operational protocol."""
    rows = [_row(tmp_path, "good"), _row(tmp_path, "bad")]
    rows[1]["timestamp_s"] = 2.0

    class Adapter:
        def predict(self, rgb: np.ndarray, *_: object) -> DepthPrediction:
            if rgb[0, 0, 0] == 255:
                raise RuntimeError("fixture failure")
            return _prediction()

    Image.fromarray(np.full((2, 2, 3), 255, dtype=np.uint8)).save(rows[1]["rgb_path"])
    result = run_index_inference(
        rows, tmp_path / "cache", "u", "r", 5, "float16", Adapter, failure_jsonl=tmp_path / "failures.jsonl"
    )
    assert (result.succeeded, result.failed, result.exit_code) == (1, 1, 1)
    assert json.loads((tmp_path / "failures.jsonl").read_text()) ["error"] == "fixture failure"


def test_evaluation_is_pixel_pooled_loads_tum_metres_and_writes_fixed_range_figures(tmp_path: Path) -> None:
    """Mean-of-frame-means, raw uint16 GT, and autoscaled figures must all fail this integration."""
    rows = [_row(tmp_path, "a"), _row(tmp_path, "b")]
    rows[1]["timestamp_s"] = 2.0
    Image.fromarray(np.ones((2, 2, 3), dtype=np.uint8)).save(rows[1]["rgb_path"])
    cv2.imwrite(str(rows[1]["depth_path"]), np.array([[5000, 0], [0, 0]], dtype=np.uint16))
    index = tmp_path / "debug-sampled.jsonl"
    index.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    class Adapter:
        def __init__(self) -> None: self.count = 0
        def predict(self, *_: object) -> DepthPrediction:
            self.count += 1
            return _prediction(1.0 if self.count == 1 else 2.0)
    run_index_inference(rows, tmp_path / "cache", "u", "r", 5, "float16", Adapter)
    output = tmp_path / "metrics.json"
    result = evaluate_depth_index(index, tmp_path / "cache", "u", "r", 5, "float16", output, tmp_path / "figures")
    assert result.exit_code == 0
    payload = json.loads(output.read_text())
    assert payload["global"]["valid_pixels"] == 4
    assert payload["global"]["abs_rel"] == pytest.approx(0.375)
    assert payload["unit_checks"][0]["gt_m"]["p50"] == pytest.approx(1.0)
    assert payload["figure_ranges"] == {"depth_m": [0.3, 8.0], "abs_log_error": [0.0, 1.0]}
    for frame in payload["unit_checks"]:
        for filename in ("rgb.png", "gt_depth.png", "pred_depth.png", "abs_log_error.png"):
            assert (tmp_path / "figures" / frame["frame_id"] / filename).is_file()


def test_evaluation_reports_missing_cache_as_failure(tmp_path: Path) -> None:
    """Silently omitting a frame with missing cache would shrink the frozen benchmark."""
    row = _row(tmp_path)
    index = tmp_path / "debug-sampled.jsonl"
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")
    result = evaluate_depth_index(index, tmp_path / "cache", "u", "r", 5, "float16", tmp_path / "out.json", tmp_path / "figures")
    assert result.exit_code == 1
    assert result.failed == 1


def test_fixed_depth_encoding_maps_protocol_endpoints_without_autoscaling(tmp_path: Path) -> None:
    """Changing fixed [0.3, 8.0] scaling or excluding endpoints must fail this image check."""
    rgb = tmp_path / "rgb.png"
    Image.fromarray(np.zeros((1, 2, 3), dtype=np.uint8)).save(rgb)
    depths = np.array([[0.3, 8.0]], dtype=np.float32)

    _write_fixed_range_figures(tmp_path / "figures", "frame", rgb, depths, depths)

    encoded = np.asarray(Image.open(tmp_path / "figures" / "frame" / "gt_depth.png"))
    np.testing.assert_array_equal(encoded, np.array([[0, 255]], dtype=np.uint8))
