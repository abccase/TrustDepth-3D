from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from trustdepth3d.pipelines.infer import (
    build_cache_key,
    run_index_inference,
    summarize_base_cache,
    summarize_tta_cache,
)
from trustdepth3d.types import DepthPrediction


def _row(tmp_path: Path, name: str, split: str, timestamp: float) -> dict[str, object]:
    rgb = tmp_path / f"{name}.png"
    depth = tmp_path / f"{name}-depth.png"
    Image.fromarray(np.full((2, 2, 3), int(timestamp), dtype=np.uint8)).save(rgb)
    cv2.imwrite(str(depth), np.full((2, 2), 5000, dtype=np.uint16))
    return {
        "rgb_path": str(rgb),
        "depth_path": str(depth),
        "intrinsics": np.eye(3, dtype=np.float32).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7, dtype=np.float32).tolist(),
        "sequence": f"{split}-fixture",
        "split": split,
        "timestamp_s": timestamp,
    }


def _prediction() -> DepthPrediction:
    return DepthPrediction(
        depth_m=np.ones((2, 2), dtype=np.float32),
        raw_confidence=np.full((2, 2), 0.5, dtype=np.float32),
        points_camera_m=np.zeros((2, 2, 3), dtype=np.float32),
        intrinsics=np.eye(3, dtype=np.float32),
        latency_ms=1.0,
        peak_vram_mb=2.0,
    )


def _write_index(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_cache_summary_checks_each_expected_exact_key(tmp_path: Path) -> None:
    rows = [_row(tmp_path, f"frame-{index}", "train", float(index)) for index in range(3)]
    index = tmp_path / "train.jsonl"
    output = tmp_path / "summary.json"
    _write_index(index, rows)
    result = run_index_inference(
        rows,
        tmp_path / "cache",
        "upstream",
        "repo",
        5,
        "float16",
        lambda: type("Adapter", (), {"predict": lambda *_: _prediction()})(),
    )
    missing = tmp_path / "cache" / "base" / str(result.frame_results[1]["cache_key"])
    invalid = tmp_path / "cache" / "base" / str(result.frame_results[2]["cache_key"])
    shutil.rmtree(missing)
    (invalid / "meta.json").write_text("{}", encoding="utf-8")

    summary = summarize_base_cache(
        {"train": index},
        tmp_path / "cache",
        "upstream",
        "repo",
        5,
        "float16",
        output,
    )

    assert summary.exit_code == 1
    train = summary.payload["splits"]["train"]
    assert {name: train[name] for name in ("total", "complete", "missing", "invalid")} == {
        "total": 3,
        "complete": 1,
        "missing": 1,
        "invalid": 1,
    }
    assert train["success_rate"] == 1 / 3
    assert train["cache_bytes"] > 0
    assert json.loads(output.read_text(encoding="utf-8")) == summary.payload


def test_cache_summary_accepts_exactly_95_percent_complete(tmp_path: Path) -> None:
    rows = [_row(tmp_path, f"frame-{index}", "validation", float(index)) for index in range(20)]
    index = tmp_path / "validation.jsonl"
    _write_index(index, rows)
    result = run_index_inference(
        rows[:19],
        tmp_path / "cache",
        "upstream",
        "repo",
        5,
        "float16",
        lambda: type("Adapter", (), {"predict": lambda *_: _prediction()})(),
    )

    summary = summarize_base_cache(
        {"validation": index},
        tmp_path / "cache",
        "upstream",
        "repo",
        5,
        "float16",
        tmp_path / "summary.json",
    )

    assert result.succeeded == 19
    assert summary.exit_code == 0
    assert summary.payload["splits"]["validation"]["success_rate"] == 0.95
    first = build_cache_key(
        Path(str(rows[0]["rgb_path"])),
        np.asarray(rows[0]["intrinsics"]),
        "upstream",
        "repo",
        5,
        "float16",
    )
    assert first.digest in {
        str(item["cache_key"])
        for item in result.frame_results
    }


def test_tta_cache_summary_checks_frozen_four_variant_entries(tmp_path: Path) -> None:
    row = _row(tmp_path, "tta", "train", 1.0)
    index = tmp_path / "train.jsonl"
    _write_index(index, [row])

    class Adapter:
        def predict(
            self,
            _rgb: np.ndarray,
            intrinsics: np.ndarray,
            _level: int,
            *,
            horizontal_flip: bool = False,
        ) -> DepthPrediction:
            del horizontal_flip
            return DepthPrediction(
                np.ones((2, 2), dtype=np.float32),
                np.full((2, 2), 0.5, dtype=np.float32),
                np.zeros((2, 2, 3), dtype=np.float32),
                intrinsics.astype(np.float32),
                1.0,
                2.0,
            )

    inferred = run_index_inference(
        [row], tmp_path / "cache", "upstream", "repo", 5, "float16", Adapter, variant="tta-v1"
    )
    summary = summarize_tta_cache(
        {"train": index},
        tmp_path / "cache",
        "upstream",
        "repo",
        "float16",
        tmp_path / "tta-summary.json",
    )

    assert inferred.succeeded == 1
    assert summary.exit_code == 0
    assert summary.payload["variant"] == "tta-v1"
    assert summary.payload["tta_protocol"] == "flip5-low3-high7-v1"
    assert summary.payload["global"]["complete"] == 1
    assert summary.payload["global"]["cache_bytes"] > 0
