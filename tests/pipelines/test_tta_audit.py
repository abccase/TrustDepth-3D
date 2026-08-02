from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.features.pixel_features import FEATURE_NAMES
from trustdepth3d.features.tta import TTA_NAMES, TTAPrediction
from trustdepth3d.pipelines.infer import run_index_inference
from trustdepth3d.pipelines.tta_audit import (
    audit_tta_index,
    compute_flip_audit,
    compute_scale_shifts,
    summarize_features,
)
from trustdepth3d.types import DepthPrediction


def _predictions(shape: tuple[int, int], depths: tuple[float, ...]) -> dict[str, TTAPrediction]:
    return {
        name: TTAPrediction(
            name,
            np.full(shape, depth, dtype=np.float32),
            np.full(shape, 0.5 + index / 10, dtype=np.float32),
            (5, 5, 3, 7)[index],
        )
        for index, (name, depth) in enumerate(zip(TTA_NAMES, depths, strict=True))
    }


def test_flip_audit_keeps_both_fourteen_pixel_borders() -> None:
    base = np.ones((2, 30), dtype=np.float32)
    flipped = np.ones((2, 30), dtype=np.float32)
    flipped[:, :14] = 1.5
    flipped[:, 14:16] = 1.25
    flipped[:, 16:] = 2.0

    result = compute_flip_audit(base, flipped, np.ones_like(base, dtype=np.bool_))

    assert result == {
        "left_mean_abs_log_difference": pytest.approx(float(np.log(1.5))),
        "middle_mean_abs_log_difference": pytest.approx(float(np.log(1.25))),
        "right_mean_abs_log_difference": pytest.approx(float(np.log(2.0))),
        "valid_pixels": 60,
    }


def test_scale_shift_uses_median_log_ratio_and_fixed_sensitivity_threshold() -> None:
    result = compute_scale_shifts(
        _predictions((2, 3), (2.0, 2.4, 3.0, 1.0)),
        np.ones((2, 3), dtype=np.bool_),
    )

    assert result["base_l5"] == {"median_log_depth_shift": 0.0, "sensitive": False}
    assert result["flip_l5"]["median_log_depth_shift"] == pytest.approx(float(np.log(1.2)))
    assert result["flip_l5"]["sensitive"] is False
    assert result["low_l3"]["sensitive"] is True
    assert result["high_l7"]["sensitive"] is True


def test_feature_summary_rejects_nonfinite_values_inside_valid_mask() -> None:
    valid = np.array([[True, False], [True, False]])
    features = np.full((2, 2, 6), np.nan, dtype=np.float32)
    features[valid] = np.arange(12, dtype=np.float32).reshape(2, 6)

    summary = summarize_features(features, valid)

    assert summary["valid_mask_ratio"] == 0.5
    assert tuple(summary["channels"]) == FEATURE_NAMES
    assert summary["channels"]["raw_risk"]["count"] == 2
    assert summary["channels"]["raw_risk"]["finite_ratio"] == 0.5
    assert summary["channels"]["raw_risk"]["p50"] == 3.0

    features[1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite ratio"):
        summarize_features(features, valid)


def test_tta_audit_reads_exact_cache_and_writes_json_and_fixed_scale_figures(
    tmp_path: Path,
) -> None:
    rgb_path = tmp_path / "rgb.png"
    depth_path = tmp_path / "depth.png"
    Image.fromarray(np.zeros((4, 30, 3), dtype=np.uint8)).save(rgb_path)
    raw_depth = np.full((4, 30), 5000, dtype=np.uint16)
    raw_depth[:, -14:] = 0  # TUM may lack GT at a border where both predictions are valid.
    assert cv2.imwrite(str(depth_path), raw_depth)
    row = {
        "rgb_path": str(rgb_path),
        "depth_path": str(depth_path),
        "intrinsics": np.eye(3, dtype=np.float32).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7, dtype=np.float32).tolist(),
        "sequence": "fixture",
        "split": "debug",
        "timestamp_s": 1.25,
    }
    index_path = tmp_path / "debug.jsonl"
    index_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    class Adapter:
        calls = 0

        def predict(
            self,
            _rgb: np.ndarray,
            intrinsics: np.ndarray,
            _level: int,
            *,
            horizontal_flip: bool = False,
        ) -> DepthPrediction:
            self.calls += 1
            value = np.full((4, 30), (1.0, 1.1, 1.2, 1.3)[self.calls - 1], np.float32)
            return DepthPrediction(
                value,
                np.full((4, 30), 0.5 + self.calls / 10, np.float32),
                np.zeros((4, 30, 3), np.float32),
                intrinsics.astype(np.float32),
                float(self.calls),
                2.0,
            )

    inference = run_index_inference(
        [row], tmp_path / "cache", "upstream", "repo", 5, "float16", Adapter,
        variant="tta-v1",
    )
    assert inference.exit_code == 0
    direction = tmp_path / "direction.json"
    direction.write_text(json.dumps({"direction_multiplier": 1}), encoding="utf-8")
    output = tmp_path / "audit.json"

    result = audit_tta_index(
        index_path,
        tmp_path / "cache",
        "upstream",
        "repo",
        "float16",
        direction,
        output,
        tmp_path / "figures",
        split="debug",
        min_depth_m=0.3,
        max_depth_m=8.0,
        limit=1,
    )

    assert result["frames"] == 1
    assert result["test_split_used"] is False
    assert result["display_scales"]["flip_abs_log_difference"] == [0.0, pytest.approx(float(np.log(1.5)))]
    assert result["per_frame"][0]["flip"]["valid_pixels"] == 120
    assert result["feature_summary"]["valid_mask_ratio"] == pytest.approx(16 / 30)
    assert json.loads(output.read_text(encoding="utf-8")) == result
    assert (tmp_path / "figures" / "fixture-1.250000-flip-log-difference.png").is_file()
    assert (tmp_path / "figures" / "fixture-1.250000-features.png").is_file()

    upstream_file = tmp_path / "upstream.txt"
    upstream_file.write_text("upstream\n", encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """seed: 1
device: cpu
model:
  repo_id: repo
  batch_size: 1
  dtype: float16
  base_resolution_level: 5
  tta_resolution_levels: [3, 7]
data:
  root: unused
  frame_interval_s: 0.5
  max_pixels_per_frame: 4096
  min_depth_m: 0.3
  max_depth_m: 8.0
  max_rgb_depth_delta_s: 0.02
  max_rgb_pose_delta_s: 0.02
label:
  log_error_threshold: 0.22314355131420976
evaluation:
  ece_bins: 15
  coverages: [1.0]
  voxel_size_m: 0.02
  point_threshold_m: 0.05
""",
        encoding="utf-8",
    )
    cli_result = CliRunner().invoke(
        app,
        [
            "audit-tta",
            "--split",
            "debug",
            "--index",
            str(index_path),
            "--cache-root",
            str(tmp_path / "cache"),
            "--direction",
            str(direction),
            "--output",
            str(tmp_path / "cli-audit.json"),
            "--figures-root",
            str(tmp_path / "cli-figures"),
            "--limit",
            "1",
            "--upstream-sha-file",
            str(upstream_file),
            "--config",
            str(config_path),
        ],
    )
    assert cli_result.exit_code == 0, cli_result.output
    assert "frames=1" in cli_result.stdout
    assert "test_split_used=False" in cli_result.stdout
