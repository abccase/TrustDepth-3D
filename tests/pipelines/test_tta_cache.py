from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np
from PIL import Image

from trustdepth3d.features.tta import TTA_NAMES, TTA_PROTOCOL_VERSION
from trustdepth3d.pipelines.infer import load_complete_tta_cache, run_index_inference
from trustdepth3d.types import DepthPrediction


def _row(tmp_path: Path) -> dict[str, object]:
    rgb = tmp_path / "rgb.png"
    depth = tmp_path / "depth.png"
    Image.fromarray(np.zeros((3, 4, 3), dtype=np.uint8)).save(rgb)
    cv2.imwrite(str(depth), np.full((3, 4), 5000, dtype=np.uint16))
    return {
        "rgb_path": str(rgb),
        "depth_path": str(depth),
        "intrinsics": np.eye(3, dtype=np.float32).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7, dtype=np.float32).tolist(),
        "sequence": "fixture",
        "split": "debug",
        "timestamp_s": 1.0,
    }


class _Adapter:
    calls: ClassVar[list[tuple[int, bool]]] = []

    def predict(
        self,
        _rgb: np.ndarray,
        intrinsics: np.ndarray,
        resolution_level: int,
        *,
        horizontal_flip: bool = False,
    ) -> DepthPrediction:
        self.calls.append((resolution_level, horizontal_flip))
        value = float(len(self.calls))
        return DepthPrediction(
            np.full((3, 4), value, dtype=np.float32),
            np.full((3, 4), value / 10.0, dtype=np.float32),
            np.zeros((3, 4, 3), dtype=np.float32),
            intrinsics.astype(np.float32),
            latency_ms=value,
            peak_vram_mb=100.0 + value,
        )


def test_tta_v1_cache_is_atomic_complete_and_exactly_reusable(tmp_path: Path) -> None:
    _Adapter.calls = []
    args = (
        [_row(tmp_path)],
        tmp_path / "cache",
        "upstream",
        "repo",
        5,
        "float16",
        _Adapter,
    )

    first = run_index_inference(*args, variant="tta-v1")
    second = run_index_inference(*args, variant="tta-v1")

    assert (first.succeeded, first.reused, second.succeeded, second.reused) == (1, 0, 1, 1)
    assert _Adapter.calls == [(5, False), (5, True), (3, False), (7, False)]
    cache_dir = tmp_path / "cache" / "tta-v1" / str(first.frame_results[0]["cache_key"])
    cached = load_complete_tta_cache(cache_dir)
    assert cached is not None
    assert tuple(cached.predictions) == TTA_NAMES
    assert cached.metadata["cache_identity"]["tta_protocol"] == TTA_PROTOCOL_VERSION
    assert {path.name for path in cache_dir.iterdir()} == {
        "meta.json",
        *(f"{name}-depth.npy" for name in TTA_NAMES),
        *(f"{name}-raw-confidence.npy" for name in TTA_NAMES),
    }
    assert first.frame_results[0]["variant_latencies_ms"] == {
        "base_l5": 1.0,
        "flip_l5": 2.0,
        "low_l3": 3.0,
        "high_l7": 4.0,
    }


def test_tta_resume_repairs_only_an_incomplete_exact_key(tmp_path: Path) -> None:
    _Adapter.calls = []
    args = (
        [_row(tmp_path)],
        tmp_path / "cache",
        "upstream",
        "repo",
        5,
        "float16",
        _Adapter,
    )
    initial = run_index_inference(*args, variant="tta-v1")
    cache_dir = tmp_path / "cache" / "tta-v1" / str(initial.frame_results[0]["cache_key"])
    (cache_dir / "high_l7-depth.npy").unlink()

    without_resume = run_index_inference(*args, variant="tta-v1")
    repaired = run_index_inference(*args, variant="tta-v1", resume=True)

    assert (without_resume.succeeded, without_resume.failed) == (0, 1)
    assert (repaired.succeeded, repaired.failed) == (1, 0)
    assert load_complete_tta_cache(cache_dir) is not None
