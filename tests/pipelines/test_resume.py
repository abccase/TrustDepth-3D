from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from trustdepth3d.pipelines.infer import load_complete_cache, run_index_inference
from trustdepth3d.types import DepthPrediction


def _row(tmp_path: Path, name: str, timestamp: float) -> dict[str, object]:
    rgb = tmp_path / f"{name}.png"
    depth = tmp_path / f"{name}-depth.png"
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(rgb)
    cv2.imwrite(str(depth), np.full((2, 2), 5000, dtype=np.uint16))
    return {
        "rgb_path": str(rgb),
        "depth_path": str(depth),
        "intrinsics": np.eye(3, dtype=np.float32).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7, dtype=np.float32).tolist(),
        "sequence": "fixture",
        "split": "train",
        "timestamp_s": timestamp,
    }


def _prediction(value: float) -> DepthPrediction:
    return DepthPrediction(
        depth_m=np.full((2, 2), value, dtype=np.float32),
        raw_confidence=np.full((2, 2), 0.5, dtype=np.float32),
        points_camera_m=np.zeros((2, 2, 3), dtype=np.float32),
        intrinsics=np.eye(3, dtype=np.float32),
        latency_ms=1.0,
        peak_vram_mb=2.0,
    )


def test_resume_reuses_complete_cache_and_replaces_incomplete_cache(tmp_path: Path) -> None:
    rows = [_row(tmp_path, "complete", 1.0), _row(tmp_path, "incomplete", 2.0)]

    class InitialAdapter:
        def predict(self, *_: object) -> DepthPrediction:
            return _prediction(1.0)

    initial = run_index_inference(
        rows,
        tmp_path / "cache",
        "upstream",
        "repo",
        5,
        "float16",
        InitialAdapter,
    )
    incomplete_dir = tmp_path / "cache" / "base" / str(initial.frame_results[1]["cache_key"])
    (incomplete_dir / "meta.json").unlink()

    calls = 0

    class ResumeAdapter:
        def predict(self, *_: object) -> DepthPrediction:
            nonlocal calls
            calls += 1
            return _prediction(2.0)

    resumed = run_index_inference(
        rows,
        tmp_path / "cache",
        "upstream",
        "repo",
        5,
        "float16",
        ResumeAdapter,
        resume=True,
    )

    assert (resumed.succeeded, resumed.reused, resumed.failed, calls) == (2, 1, 0, 1)
    repaired = load_complete_cache(incomplete_dir)
    assert repaired is not None
    np.testing.assert_array_equal(repaired.depth_m, np.full((2, 2), 2.0, dtype=np.float32))


def test_without_resume_incomplete_cache_remains_a_failure(tmp_path: Path) -> None:
    row = _row(tmp_path, "frame", 1.0)

    class Adapter:
        def predict(self, *_: object) -> DepthPrediction:
            return _prediction(1.0)

    initial = run_index_inference(
        [row], tmp_path / "cache", "upstream", "repo", 5, "float16", Adapter
    )
    cache_dir = tmp_path / "cache" / "base" / str(initial.frame_results[0]["cache_key"])
    (cache_dir / "meta.json").unlink()

    result = run_index_inference(
        [row], tmp_path / "cache", "upstream", "repo", 5, "float16", Adapter
    )

    assert (result.succeeded, result.failed) == (0, 1)
    assert cache_dir.is_dir()
