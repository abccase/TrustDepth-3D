from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from trustdepth3d.pipelines.build_table import (
    RAW_TABLE_COLUMNS,
    build_raw_frame_table,
    build_raw_table_from_cache,
)
from trustdepth3d.pipelines.infer import run_index_inference
from trustdepth3d.types import DepthPrediction


def _arrays(height: int, width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred = np.full((height, width), 1.25, dtype=np.float32)
    gt = np.ones((height, width), dtype=np.float32)
    raw = np.arange(height * width, dtype=np.float32).reshape(height, width)
    return pred, gt, raw


def test_raw_frame_table_has_frozen_schema_dtypes_and_values() -> None:
    pred, gt, raw = _arrays(2, 3)

    table = build_raw_frame_table(
        pred,
        gt,
        raw,
        sequence="freiburg1_desk",
        split="train",
        timestamp_s=1.25,
        min_depth_m=0.3,
        max_depth_m=8.0,
        log_error_threshold=float(np.log(1.25)),
        max_pixels=4096,
        seed=20260727,
        frame_key="freiburg1_desk/1.25",
        direction_multiplier=-1,
    )

    assert tuple(table.columns) == RAW_TABLE_COLUMNS
    assert len(table) == 6
    assert table.dtypes.to_dict() == {
        "sequence": pd.StringDtype(),
        "split": pd.StringDtype(),
        "timestamp_s": np.dtype("float64"),
        "pixel_y": np.dtype("int32"),
        "pixel_x": np.dtype("int32"),
        "pred_depth_m": np.dtype("float32"),
        "gt_depth_m": np.dtype("float32"),
        "abs_log_error": np.dtype("float32"),
        "bad_label": np.dtype("bool"),
        "raw_confidence": np.dtype("float32"),
        "raw_risk": np.dtype("float32"),
        "raw_percentile": np.dtype("float32"),
    }
    np.testing.assert_array_equal(table["raw_risk"], -table["raw_confidence"])
    assert table["raw_percentile"].between(0, 1, inclusive="right").all()


def test_raw_frame_table_caps_each_frame_at_4096_pixels() -> None:
    pred, gt, raw = _arrays(50, 100)

    table = build_raw_frame_table(
        pred,
        gt,
        raw,
        sequence="sequence",
        split="train",
        timestamp_s=1.0,
        min_depth_m=0.3,
        max_depth_m=8.0,
        log_error_threshold=float(np.log(1.25)),
        max_pixels=4096,
        seed=20260727,
        frame_key="frame",
        direction_multiplier=1,
    )

    assert len(table) == 4096
    assert not table.duplicated(["pixel_y", "pixel_x"]).any()


def test_raw_frame_table_is_deterministic_and_keyed() -> None:
    pred, gt, raw = _arrays(50, 100)
    kwargs = {
        "sequence": "sequence",
        "split": "train",
        "timestamp_s": 1.0,
        "min_depth_m": 0.3,
        "max_depth_m": 8.0,
        "log_error_threshold": float(np.log(1.25)),
        "max_pixels": 4096,
        "seed": 20260727,
        "direction_multiplier": 1,
    }

    first = build_raw_frame_table(pred, gt, raw, frame_key="frame-a", **kwargs)
    second = build_raw_frame_table(pred, gt, raw, frame_key="frame-a", **kwargs)
    different = build_raw_frame_table(pred, gt, raw, frame_key="frame-b", **kwargs)

    pd.testing.assert_frame_equal(first, second)
    assert not first[["pixel_y", "pixel_x"]].equals(different[["pixel_y", "pixel_x"]])


def test_train_cache_table_infers_and_persists_direction_deterministically(
    tmp_path: Path,
) -> None:
    rgb = tmp_path / "rgb.png"
    depth = tmp_path / "depth.png"
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(rgb)
    cv2.imwrite(str(depth), np.full((2, 2), 5000, dtype=np.uint16))
    row = {
        "rgb_path": str(rgb),
        "depth_path": str(depth),
        "intrinsics": np.eye(3, dtype=np.float32).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7, dtype=np.float32).tolist(),
        "sequence": "train-fixture",
        "split": "train",
        "timestamp_s": 1.0,
    }
    index = tmp_path / "train.jsonl"
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")

    class Adapter:
        def predict(self, *_: object) -> DepthPrediction:
            return DepthPrediction(
                depth_m=np.array([[1.0, 1.1], [1.5, 2.0]], dtype=np.float32),
                raw_confidence=np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
                points_camera_m=np.zeros((2, 2, 3), dtype=np.float32),
                intrinsics=np.eye(3, dtype=np.float32),
                latency_ms=1.0,
                peak_vram_mb=2.0,
            )

    run_index_inference(
        [row], tmp_path / "cache", "upstream", "repo", 5, "float16", Adapter
    )
    first_output = tmp_path / "first.parquet"
    first_direction = tmp_path / "first-direction.json"
    first = build_raw_table_from_cache(
        index,
        tmp_path / "cache",
        "upstream",
        "repo",
        5,
        "float16",
        first_output,
        first_direction,
        split="train",
        min_depth_m=0.3,
        max_depth_m=8.0,
        log_error_threshold=float(np.log(1.25)),
        max_pixels=4096,
        seed=20260727,
    )
    second_output = tmp_path / "second.parquet"
    second_direction = tmp_path / "second-direction.json"
    second = build_raw_table_from_cache(
        index,
        tmp_path / "cache",
        "upstream",
        "repo",
        5,
        "float16",
        second_output,
        second_direction,
        split="train",
        min_depth_m=0.3,
        max_depth_m=8.0,
        log_error_threshold=float(np.log(1.25)),
        max_pixels=4096,
        seed=20260727,
    )

    assert (first.frames, first.rows, first.direction_multiplier) == (1, 4, 1)
    assert first == second
    pd.testing.assert_frame_equal(pd.read_parquet(first_output), pd.read_parquet(second_output))
    direction = json.loads(first_direction.read_text(encoding="utf-8"))
    assert direction["split"] == "train"
    assert direction["direction_multiplier"] == 1
    assert direction["samples"] == 4
