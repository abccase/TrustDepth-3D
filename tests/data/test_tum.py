import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.data.tum import TUMFrame, TUMSequence, parse_poses


def _frame(rgb_path: Path, depth_path: Path) -> TUMFrame:
    return TUMFrame(
        sequence="fixture",
        timestamp_s=1.0,
        rgb_path=rgb_path,
        depth_path=depth_path,
        pose_t_xyz_q_xyzw=np.array([1, 2, 3, 4, 5, 6, 7], dtype=np.float32),
        intrinsics=np.eye(3, dtype=np.float32),
    )


def test_parse_poses_preserves_tum_translation_and_quaternion_order(tmp_path: Path) -> None:
    poses = tmp_path / "groundtruth.txt"
    poses.write_text("\n# pose\n1.0 1 2 3 4 5 6 7\n", encoding="utf-8")

    parsed = parse_poses(poses)

    assert parsed[0][0] == 1.0
    np.testing.assert_array_equal(parsed[0][1], np.array([1, 2, 3, 4, 5, 6, 7], dtype=np.float32))


def test_parse_poses_reports_source_line_for_invalid_numeric_component(tmp_path: Path) -> None:
    poses = tmp_path / "groundtruth.txt"
    poses.write_text("# pose\n1.0 1 2 nope 4 5 6 7\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"groundtruth\.txt: line 2"):
        parse_poses(poses)


@pytest.mark.parametrize("component", ["nan", "inf"])
def test_parse_poses_rejects_nonfinite_component_with_source_line(
    tmp_path: Path, component: str
) -> None:
    poses = tmp_path / "groundtruth.txt"
    poses.write_text(f"# pose\n1.0 1 2 {component} 4 5 6 7\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"groundtruth\.txt: line 2"):
        parse_poses(poses)


@pytest.mark.parametrize("threshold", [-0.02, float("nan")])
def test_tum_sequence_rejects_invalid_association_thresholds(tmp_path: Path, threshold: float) -> None:
    with pytest.raises(ValueError, match="max_delta_s must be finite and non-negative"):
        TUMSequence(tmp_path, rgb_depth_max_delta_s=threshold)


def test_load_depth_m_scales_uint16_and_marks_zero_invalid(tmp_path: Path) -> None:
    rgb_path = tmp_path / "rgb.png"
    depth_path = tmp_path / "depth.png"
    assert cv2.imwrite(str(rgb_path), np.zeros((1, 3, 3), dtype=np.uint8))
    assert cv2.imwrite(str(depth_path), np.array([[0, 5000, 10000]], dtype=np.uint16))

    depth_m = TUMSequence(tmp_path).load_depth_m(_frame(rgb_path, depth_path))

    assert depth_m.dtype == np.float32
    np.testing.assert_allclose(depth_m, [[np.nan, 1.0, 2.0]], equal_nan=True)


def test_load_depth_m_rejects_rgb_depth_shape_mismatch(tmp_path: Path) -> None:
    rgb_path = tmp_path / "rgb.png"
    depth_path = tmp_path / "depth.png"
    assert cv2.imwrite(str(rgb_path), np.zeros((2, 3, 3), dtype=np.uint8))
    assert cv2.imwrite(str(depth_path), np.zeros((1, 3), dtype=np.uint16))

    with pytest.raises(ValueError, match="^RGB-depth shape mismatch$"):
        TUMSequence(tmp_path).load_depth_m(_frame(rgb_path, depth_path))


def _sequence(root: Path) -> Path:
    (root / "rgb").mkdir(parents=True)
    (root / "depth").mkdir()
    (root / "rgb.txt").write_text(
        "0.00 rgb/a.png\n0.10 rgb/b.png\n", encoding="utf-8"
    )
    (root / "depth.txt").write_text(
        "0.01 depth/a.png\n0.11 depth/b.png\n", encoding="utf-8"
    )
    (root / "groundtruth.txt").write_text(
        "0.005 1 2 3 0 0 0 1\n0.100 4 5 6 0 0 0 1\n", encoding="utf-8"
    )
    for name in ("a", "b"):
        assert cv2.imwrite(str(root / "rgb" / f"{name}.png"), np.zeros((2, 3, 3), dtype=np.uint8))
        assert cv2.imwrite(str(root / "depth" / f"{name}.png"), np.ones((2, 3), dtype=np.uint16))
    return root


def test_frames_associate_rgb_depth_then_pose_with_fixed_independent_arrays(tmp_path: Path) -> None:
    sequence = TUMSequence(_sequence(tmp_path / "rgbd_dataset_fixture"))

    frames = sequence.frames()

    assert [frame.timestamp_s for frame in frames] == [0.0, 0.1]
    assert sequence.unmatched_counts == {"rgb_depth": 0, "rgb_pose": 0}
    np.testing.assert_array_equal(
        frames[0].intrinsics,
        np.array([[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]], dtype=np.float32),
    )
    assert frames[0].intrinsics is not frames[1].intrinsics
    assert frames[0].pose_t_xyz_q_xyzw.flags.writeable is False


def test_load_rgb_returns_rgb_not_opencv_bgr(tmp_path: Path) -> None:
    rgb_path = tmp_path / "rgb.png"
    depth_path = tmp_path / "depth.png"
    assert cv2.imwrite(str(rgb_path), np.array([[[0, 0, 255]]], dtype=np.uint8))
    assert cv2.imwrite(str(depth_path), np.ones((1, 1), dtype=np.uint16))

    rgb = TUMSequence(tmp_path).load_rgb(_frame(rgb_path, depth_path))

    np.testing.assert_array_equal(rgb, np.array([[[255, 0, 0]]], dtype=np.uint8))


def test_data_index_writes_relative_paths_and_match_provenance(tmp_path: Path, monkeypatch) -> None:
    _sequence(tmp_path / "rgbd_dataset_fixture")
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(
        app,
        [
            "data-index",
            "--sequence-root",
            "rgbd_dataset_fixture",
            "--output",
            "indexes/fixture.jsonl",
        ],
    )

    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in (tmp_path / "indexes/fixture.jsonl").read_text().splitlines()]
    assert rows[0]["rgb_path"] == "rgbd_dataset_fixture/rgb/a.png"
    assert rows[0]["depth_path"] == "rgbd_dataset_fixture/depth/a.png"
    assert rows[0]["rgb_depth_delta_s"] == pytest.approx(0.01)
    assert rows[0]["rgb_pose_delta_s"] == pytest.approx(0.005)
    assert "frames=2" in result.stdout
    assert "unmatched_rgb_depth=0" in result.stdout
