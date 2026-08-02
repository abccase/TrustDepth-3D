from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.features.pixel_features import FEATURE_NAMES
from trustdepth3d.features.tta import TTA_NAMES, TTAPrediction
from trustdepth3d.pipelines.build_table import (
    ERROR_TABLE_COLUMNS,
    FEATURE_TABLE_COLUMNS,
    add_equal_sequence_weights,
    build_feature_error_frame_table,
    build_feature_frame_table,
    build_feature_table_from_cache,
    check_feature_table,
    select_feature_matrix,
)
from trustdepth3d.pipelines.infer import run_index_inference
from trustdepth3d.types import DepthPrediction


def _predictions(shape: tuple[int, int] = (3, 4)) -> dict[str, TTAPrediction]:
    levels = (5, 5, 3, 7)
    return {
        name: TTAPrediction(
            name,
            np.full(shape, 1.0 + index / 10.0, dtype=np.float32),
            np.linspace(0.1, 0.9, np.prod(shape), dtype=np.float32).reshape(shape),
            level,
        )
        for index, (name, level) in enumerate(zip(TTA_NAMES, levels, strict=True))
    }


def test_feature_frame_table_has_frozen_schema_and_dtypes() -> None:
    table = build_feature_frame_table(
        np.zeros((3, 4, 3), dtype=np.uint8),
        _predictions(),
        np.ones((3, 4), dtype=np.float32),
        sequence="sequence-a",
        split="train",
        timestamp_s=1.25,
        raw_direction=1,
        min_depth_m=0.3,
        max_depth_m=8.0,
        log_error_threshold=float(np.log(1.25)),
        max_pixels=4096,
        seed=20260727,
        frame_key="sequence-a/1.25",
    )

    assert tuple(table.columns) == FEATURE_TABLE_COLUMNS
    assert table.dtypes.to_dict() == {
        "sequence": pd.StringDtype(),
        "split": pd.StringDtype(),
        "timestamp_s": np.dtype("float64"),
        "pixel_y": np.dtype("int32"),
        "pixel_x": np.dtype("int32"),
        **{name: np.dtype("float32") for name in FEATURE_NAMES},
        "bad_label": np.dtype("bool"),
        "sample_weight": np.dtype("float64"),
    }
    assert len(table) == 12
    assert np.isfinite(table.loc[:, FEATURE_NAMES].to_numpy()).all()


def test_error_sidecar_is_identity_aligned_and_keeps_gt_out_of_features() -> None:
    predictions = _predictions()
    gt = np.ones((3, 4), dtype=np.float32)
    features = build_feature_frame_table(
        np.zeros((3, 4, 3), dtype=np.uint8),
        predictions,
        gt,
        sequence="sequence-a",
        split="test",
        timestamp_s=1.25,
        raw_direction=1,
        min_depth_m=0.3,
        max_depth_m=8.0,
        log_error_threshold=float(np.log(1.25)),
        max_pixels=4096,
        seed=20260727,
        frame_key="sequence-a/1.25",
    )

    errors = build_feature_error_frame_table(
        features, predictions["base_l5"].depth_m, gt
    )

    assert tuple(errors.columns) == ERROR_TABLE_COLUMNS
    assert "abs_log_error" not in features
    assert np.allclose(errors["abs_log_error"], 0.0)


def test_equal_sequence_weights_have_equal_totals_and_mean_one() -> None:
    table = pd.DataFrame(
        {
            "sequence": pd.array(["short", "short", "long", "long", "long", "long"]),
            "sample_weight": np.ones(6, dtype=np.float64),
        }
    )

    weighted = add_equal_sequence_weights(table)

    totals = weighted.groupby("sequence")["sample_weight"].sum()
    assert totals["short"] == totals["long"]
    assert weighted["sample_weight"].mean() == 1.0
    assert weighted["sample_weight"].dtype == np.float64


def test_feature_matrix_has_exact_deploy_columns_without_gt_or_labels() -> None:
    table = pd.DataFrame(
        {
            **{name: np.arange(3, dtype=np.float32) for name in FEATURE_NAMES},
            "gt_depth_m": np.ones(3),
            "abs_log_error": np.ones(3),
            "bad_label": np.ones(3, dtype=bool),
        }
    )

    matrix = select_feature_matrix(table)

    assert tuple(matrix.columns) == FEATURE_NAMES
    assert matrix.shape == (3, 6)
    assert matrix.dtypes.eq(np.dtype("float32")).all()


@pytest.mark.parametrize("split", ["train", "test"])
def test_feature_table_builds_from_exact_tta_cache_and_frozen_direction(
    tmp_path: Path, split: str
) -> None:
    rgb_path = tmp_path / "rgb.png"
    depth_path = tmp_path / "depth.png"
    Image.fromarray(np.zeros((3, 4, 3), dtype=np.uint8)).save(rgb_path)
    cv2.imwrite(
        str(depth_path),
        np.array(
            [[5000, 5000, 5000, 5000], [5000, 5000, 5000, 5000], [5000, 5000, 5000, 5000]],
            dtype=np.uint16,
        ),
    )
    row = {
        "rgb_path": str(rgb_path),
        "depth_path": str(depth_path),
        "intrinsics": np.eye(3, dtype=np.float32).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7, dtype=np.float32).tolist(),
        "sequence": "fixture",
        "split": split,
        "timestamp_s": 1.0,
    }
    index_path = tmp_path / f"{split}.jsonl"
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
            base = np.linspace(1.0, 1.5, 12, dtype=np.float32).reshape(3, 4)
            value = base + (0.01 * self.calls)
            return DepthPrediction(
                value,
                np.linspace(0.1, 0.9, 12, dtype=np.float32).reshape(3, 4),
                np.zeros((3, 4, 3), dtype=np.float32),
                intrinsics.astype(np.float32),
                float(self.calls),
                2.0,
            )

    inferred = run_index_inference(
        [row], tmp_path / "cache", "upstream", "repo", 5, "float16", Adapter, variant="tta-v1"
    )
    assert inferred.succeeded == 1
    direction_path = tmp_path / "direction.json"
    direction_path.write_text(
        json.dumps(
            {
                "split": "train",
                "direction_multiplier": 1,
                "spearman_rho": 0.1,
                "p_value": 0.01,
                "samples": 12,
                "weak_direction": False,
            }
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "features.parquet"

    result = build_feature_table_from_cache(
        index_path,
        tmp_path / "cache",
        "upstream",
        "repo",
        "float16",
        output_path,
        direction_path,
        split=split,
        min_depth_m=0.3,
        max_depth_m=8.0,
        log_error_threshold=float(np.log(1.25)),
        max_pixels=4096,
        seed=20260727,
    )

    assert (result.frames, result.rows, result.sequences) == (1, 12, 1)
    table = pd.read_parquet(output_path)
    assert tuple(table.columns) == FEATURE_TABLE_COLUMNS
    assert np.isfinite(table.loc[:, FEATURE_NAMES].to_numpy()).all()
    assert table["sample_weight"].mean() == 1.0
    error_path = tmp_path / "test-errors.parquet"
    if split == "test":
        errors = pd.read_parquet(error_path)
        assert tuple(errors.columns) == ERROR_TABLE_COLUMNS
        assert len(errors) == len(table)
    else:
        assert not error_path.exists()


def test_table_check_enforces_two_classes_sequence_size_and_coordinate_bounds(
    tmp_path: Path,
) -> None:
    rows_per_sequence = 10_000
    sequences = np.repeat(["a", "b"], rows_per_sequence)
    table = pd.DataFrame(
        {
            "sequence": pd.array(sequences, dtype="string"),
            "split": pd.array(["train"] * len(sequences), dtype="string"),
            "timestamp_s": np.arange(len(sequences), dtype=np.float64),
            "pixel_y": np.zeros(len(sequences), dtype=np.int32),
            "pixel_x": np.zeros(len(sequences), dtype=np.int32),
            **{name: np.ones(len(sequences), dtype=np.float32) for name in FEATURE_NAMES},
            "bad_label": np.tile([False, True], len(sequences) // 2),
            "sample_weight": np.ones(len(sequences), dtype=np.float64),
        },
        columns=FEATURE_TABLE_COLUMNS,
    )
    path = tmp_path / "healthy.parquet"
    table.to_parquet(path, index=False)

    summary = check_feature_table(path)

    assert summary == {
        "rows": 20_000,
        "sequences": 2,
        "positive_labels": 10_000,
        "negative_labels": 10_000,
        "finite_features": True,
        "coordinates_in_bounds": True,
        "minimum_rows_per_sequence": 10_000,
    }
    checked = CliRunner().invoke(app, ["table-check", str(path)])
    schema = CliRunner().invoke(app, ["table-schema", str(path)])
    assert checked.exit_code == 0, checked.output
    assert "rows=20000 sequences=2" in checked.stdout
    assert schema.exit_code == 0, schema.output
    assert "raw_risk float32" in schema.stdout
    assert "sample_weight float64" in schema.stdout
