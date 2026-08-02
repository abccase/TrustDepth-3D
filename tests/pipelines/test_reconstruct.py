from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.pipelines.infer import run_index_inference
from trustdepth3d.pipelines.reconstruct import (
    plan_reconstruction_jobs,
    reconstruct_risk_sequence_from_index,
    reconstruct_sequence_from_index,
    retain_lowest_risk,
)
from trustdepth3d.types import DepthPrediction


def _fixture(tmp_path: Path) -> tuple[Path, Path, list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    for index, translation in enumerate((0.0, 0.01)):
        rgb = tmp_path / f"rgb-{index}.png"
        depth = tmp_path / f"depth-{index}.png"
        Image.fromarray(
            np.full((2, 2, 3), [10 + index, 20, 30], dtype=np.uint8)
        ).save(rgb)
        Image.fromarray(np.full((2, 2), 5000, dtype=np.uint16)).save(depth)
        rows.append(
            {
                "rgb_path": str(rgb),
                "depth_path": str(depth),
                "intrinsics": np.eye(3, dtype=np.float32).tolist(),
                "pose_t_xyz_q_xyzw": [translation, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                "sequence": "fixture",
                "split": "test",
                "timestamp_s": float(index),
            }
        )
    sampled_index = tmp_path / "test-sampled.jsonl"
    sampled_index.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    cache_root = tmp_path / "cache"

    class FixtureAdapter:
        def predict(
            self, rgb: np.ndarray, intrinsics: np.ndarray, _resolution_level: int
        ) -> DepthPrediction:
            shape = rgb.shape[:2]
            return DepthPrediction(
                depth_m=np.ones(shape, dtype=np.float32),
                raw_confidence=np.zeros(shape, dtype=np.float32),
                points_camera_m=np.zeros((*shape, 3), dtype=np.float32),
                intrinsics=intrinsics.astype(np.float32),
                latency_ms=1.0,
                peak_vram_mb=2.0,
            )

    result = run_index_inference(
        rows,
        cache_root,
        "fixture-sha",
        "fixture-repo",
        5,
        "float16",
        FixtureAdapter,
    )
    assert result.exit_code == 0
    return sampled_index, cache_root, rows


def _populate_tta_cache(
    rows: list[dict[str, object]], cache_root: Path
) -> None:
    class FixtureTTAAdapter:
        def predict(
            self,
            rgb: np.ndarray,
            intrinsics: np.ndarray,
            _resolution_level: int,
            **_kwargs: object,
        ) -> DepthPrediction:
            shape = rgb.shape[:2]
            return DepthPrediction(
                depth_m=np.ones(shape, dtype=np.float32),
                raw_confidence=np.zeros(shape, dtype=np.float32),
                points_camera_m=np.zeros((*shape, 3), dtype=np.float32),
                intrinsics=intrinsics.astype(np.float32),
                latency_ms=1.0,
                peak_vram_mb=2.0,
            )

    result = run_index_inference(
        rows,
        cache_root,
        "fixture-sha",
        "fixture-repo",
        5,
        "float16",
        FixtureTTAAdapter,
        variant="tta-v1",
    )
    assert result.exit_code == 0


def test_ground_truth_and_equal_base_reconstruction_match(tmp_path: Path) -> None:
    sampled_index, cache_root, _ = _fixture(tmp_path)

    ground_truth = reconstruct_sequence_from_index(
        sampled_index,
        sequence="fixture",
        method="ground-truth",
        coverage=1.0,
        output_path=tmp_path / "gt.ply",
        cache_root=cache_root,
        upstream_sha="fixture-sha",
        repo_id="fixture-repo",
        resolution_level=5,
        dtype="float16",
        min_depth_m=0.3,
        max_depth_m=8.0,
        voxel_size_m=0.02,
    )
    base = reconstruct_sequence_from_index(
        sampled_index,
        sequence="fixture",
        method="base",
        coverage=1.0,
        output_path=tmp_path / "base.ply",
        cache_root=cache_root,
        upstream_sha="fixture-sha",
        repo_id="fixture-repo",
        resolution_level=5,
        dtype="float16",
        min_depth_m=0.3,
        max_depth_m=8.0,
        voxel_size_m=0.02,
    )

    assert ground_truth.frames == base.frames == 2
    assert ground_truth.input_points == base.input_points == 8
    assert ground_truth.fused_points == base.fused_points
    np.testing.assert_allclose(ground_truth.bounds_min, base.bounds_min)
    np.testing.assert_allclose(ground_truth.bounds_max, base.bounds_max)
    assert (tmp_path / "gt.ply").read_bytes() == (tmp_path / "base.ply").read_bytes()


def test_reconstruction_uses_frozen_tta_base_when_standalone_base_is_absent(
    tmp_path: Path,
) -> None:
    sampled_index, cache_root, rows = _fixture(tmp_path)

    _populate_tta_cache(rows, cache_root)
    (cache_root / "base").rename(tmp_path / "standalone-base-held-aside")

    summary = reconstruct_sequence_from_index(
        sampled_index,
        sequence="fixture",
        method="base",
        coverage=1.0,
        output_path=tmp_path / "tta-base.ply",
        cache_root=cache_root,
        upstream_sha="fixture-sha",
        repo_id="fixture-repo",
        resolution_level=5,
        dtype="float16",
        min_depth_m=0.3,
        max_depth_m=8.0,
        voxel_size_m=0.02,
    )

    assert summary.frames == 2
    assert (tmp_path / "tta-base.ply").is_file()


def test_risk_reconstruction_retains_ceil_coverage_per_frame(tmp_path: Path) -> None:
    sampled_index, cache_root, rows = _fixture(tmp_path)
    _populate_tta_cache(rows, cache_root)

    class FixtureScorer:
        name = "fixture-risk"

        def predict_bad_probability(self, features):
            return np.arange(len(features), dtype=np.float64)

    summary = reconstruct_risk_sequence_from_index(
        sampled_index,
        sequence="fixture",
        method="fixture-risk",
        coverage=0.5,
        output_path=tmp_path / "risk.ply",
        cache_root=cache_root,
        upstream_sha="fixture-sha",
        repo_id="fixture-repo",
        dtype="float16",
        min_depth_m=0.3,
        max_depth_m=8.0,
        voxel_size_m=0.02,
        raw_direction=1,
        scorer=FixtureScorer(),
    )

    assert summary.frames == 2
    assert summary.valid_points == 8
    assert summary.retained_points == 4
    assert summary.realized_coverage == 0.5
    assert summary.fused_points > 0
    assert (tmp_path / "risk.ply").is_file()


def test_reconstruct_cli_dispatches_frozen_defaults(
    tmp_path: Path, monkeypatch
) -> None:
    output = tmp_path / "out.ply"
    observed: dict[str, object] = {}

    def fake_reconstruct(*args: object, **kwargs: object):
        observed["args"] = args
        observed["kwargs"] = kwargs
        return type(
            "Summary",
            (),
            {
                "frames": 47,
                "input_points": 100,
                "fused_points": 50,
                "bounds_min": np.array([-1.0, -2.0, -3.0]),
                "bounds_max": np.array([1.0, 2.0, 3.0]),
            },
        )()

    monkeypatch.setattr("trustdepth3d.cli.reconstruct_sequence_from_index", fake_reconstruct)
    upstream = tmp_path / "upstream.txt"
    upstream.write_text("fixture-sha\n", encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "reconstruct",
            "--sequence",
            "freiburg3_sitting_static",
            "--method",
            "ground-truth",
            "--coverage",
            "1.0",
            "--output",
            str(output),
            "--upstream-sha-file",
            str(upstream),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "frames=47" in result.stdout
    assert "bbox_span=2.000000,4.000000,6.000000" in result.stdout
    assert observed["kwargs"]["sequence"] == "freiburg3_sitting_static"  # type: ignore[index]
    assert observed["kwargs"]["method"] == "ground-truth"  # type: ignore[index]
    assert observed["kwargs"]["coverage"] == 1.0  # type: ignore[index]
    assert observed["kwargs"]["output_path"] == output  # type: ignore[index]


def test_reconstruct_batch_cli_dispatches_exact_method_coverage_matrix(
    tmp_path: Path, monkeypatch
) -> None:
    observed: dict[str, object] = {}

    def fake_batch(*args: object, **kwargs: object):
        observed["args"] = args
        observed["kwargs"] = kwargs
        return {"jobs": 81, "records": [{"reused": False}] * 81}

    monkeypatch.setattr("trustdepth3d.cli.reconstruct_split_from_index", fake_batch)
    upstream = tmp_path / "upstream.txt"
    upstream.write_text("fixture-sha\n", encoding="utf-8")
    direction = tmp_path / "direction.json"
    direction.write_text('{"direction_multiplier":1}\n', encoding="utf-8")
    output_dir = tmp_path / "clouds"
    methods = (
        "all-points,raw-confidence,raw-percentile,tta-only,"
        "isotonic-raw,proposed-logistic"
    )

    result = CliRunner().invoke(
        app,
        [
            "reconstruct",
            "--split",
            "test",
            "--methods",
            methods,
            "--coverages",
            "1.0,0.9,0.8,0.7,0.5",
            "--output-dir",
            str(output_dir),
            "--upstream-sha-file",
            str(upstream),
            "--direction",
            str(direction),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "jobs=81 reused=0" in result.stdout
    kwargs = observed["kwargs"]  # type: ignore[assignment]
    assert kwargs["split"] == "test"
    assert kwargs["methods"] == tuple(methods.split(","))
    assert kwargs["coverages"] == (1.0, 0.9, 0.8, 0.7, 0.5)
    assert kwargs["raw_direction"] == 1


def test_retain_lowest_risk_uses_ceil_and_stable_pixel_ties() -> None:
    scores = np.array([0.2, 0.1, 0.1, 0.5, 0.3])

    keep = retain_lowest_risk(scores, coverage=0.4)

    np.testing.assert_array_equal(keep, [False, True, True, False, False])


def test_full_coverage_retains_every_pixel() -> None:
    np.testing.assert_array_equal(
        retain_lowest_risk(np.array([3.0, 2.0, 1.0]), 1.0),
        np.ones(3, dtype=np.bool_),
    )


def test_reconstruction_job_matrix_skips_undefined_all_points_subcoverage() -> None:
    methods = (
        "all-points",
        "raw-confidence",
        "raw-percentile",
        "tta-only",
        "isotonic-raw",
        "proposed-logistic",
    )
    coverages = (1.0, 0.9, 0.8, 0.7, 0.5)

    jobs = plan_reconstruction_jobs(("a", "b"), methods, coverages)

    assert len(jobs) == 54
    for sequence in ("a", "b"):
        sequence_jobs = [job for job in jobs if job.sequence == sequence]
        assert len(sequence_jobs) == 27
        assert sum(job.method == "ground-truth" for job in sequence_jobs) == 1
        all_jobs = [job for job in sequence_jobs if job.method == "all-points"]
        assert [job.coverage for job in all_jobs] == [1.0]
        for method in methods[1:]:
            assert [
                job.coverage for job in sequence_jobs if job.method == method
            ] == list(coverages)
