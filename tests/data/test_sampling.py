from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.data.sampling import sample_by_time, sample_valid_pixels
from trustdepth3d.data.tum import TUMFrame


def _frame(timestamp_s: float) -> TUMFrame:
    return TUMFrame(
        sequence="fixture",
        timestamp_s=timestamp_s,
        rgb_path=Path("rgb.png"),
        depth_path=Path("depth.png"),
        pose_t_xyz_q_xyzw=np.zeros(7, dtype=np.float32),
        intrinsics=np.eye(3, dtype=np.float32),
    )


def test_sample_by_time_keeps_exact_interval_boundaries() -> None:
    sampled = sample_by_time([_frame(time) for time in [0.0, 0.2, 0.5, 0.99, 1.01]], 0.5)

    assert [frame.timestamp_s for frame in sampled] == [0.0, 0.5, 1.01]


def test_sample_by_time_rejects_unsorted_frames() -> None:
    with pytest.raises(ValueError, match="^frames must be time-sorted$"):
        sample_by_time([_frame(1.0), _frame(0.0)], 0.5)


@pytest.mark.parametrize("timestamp_s", [float("nan"), float("inf"), float("-inf"), True, "0.0"])
@pytest.mark.parametrize("timestamps", [["timestamp_s"], [0.0, "timestamp_s", 1.0]])
def test_sample_by_time_rejects_nonfinite_timestamps(
    timestamp_s: object, timestamps: list[float | str]
) -> None:
    frames = [
        _frame(timestamp_s if value == "timestamp_s" else float(value))  # type: ignore[arg-type]
        for value in timestamps
    ]

    with pytest.raises(ValueError, match="^frame timestamps must be finite real numbers$"):
        sample_by_time(frames, 0.5)


@pytest.mark.parametrize("interval_s", [0.0, -0.5, float("nan"), float("inf")])
def test_sample_by_time_rejects_invalid_interval(interval_s: float) -> None:
    with pytest.raises(ValueError, match="interval_s must be finite and positive"):
        sample_by_time([], interval_s)


def test_sample_by_time_allows_empty_and_nondecreasing_timestamps() -> None:
    assert sample_by_time([], 0.5) == []
    assert [frame.timestamp_s for frame in sample_by_time([_frame(0.0), _frame(0.0)], 0.5)] == [0.0]


def test_sample_valid_pixels_is_deterministic_and_keyed() -> None:
    mask = np.ones((100, 100), dtype=bool)

    first = sample_valid_pixels(mask, max_pixels=64, seed=20260727, frame_key="frame-a")
    second = sample_valid_pixels(mask, max_pixels=64, seed=20260727, frame_key="frame-a")
    different_key = sample_valid_pixels(mask, max_pixels=64, seed=20260727, frame_key="frame-b")

    assert first.tobytes() == second.tobytes()
    assert not np.array_equal(first, different_key)


def test_sample_valid_pixels_returns_all_small_population_once_in_sorted_integer_coordinates() -> None:
    mask = np.array([[True, False, True], [False, True, True]], dtype=bool)

    sampled = sample_valid_pixels(mask, max_pixels=4096, seed=3, frame_key="small")

    assert sampled.shape == (4, 2)
    assert np.issubdtype(sampled.dtype, np.integer)
    np.testing.assert_array_equal(sampled, np.array([[0, 0], [0, 2], [1, 1], [1, 2]]))
    assert len({tuple(row) for row in sampled}) == len(sampled)


@pytest.mark.parametrize(
    ("valid_mask", "max_pixels", "message"),
    [
        (np.ones((2, 2, 1), dtype=bool), 1, "valid_mask must be a 2D boolean array"),
        (np.ones((2, 2), dtype=np.uint8), 1, "valid_mask must be a 2D boolean array"),
        (np.ones((2, 2), dtype=bool), 0, "max_pixels must be a positive integer"),
        (np.ones((2, 2), dtype=bool), True, "max_pixels must be a positive integer"),
    ],
)
def test_sample_valid_pixels_rejects_invalid_inputs(
    valid_mask: np.ndarray, max_pixels: int | bool, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        sample_valid_pixels(valid_mask, max_pixels=max_pixels, seed=1, frame_key="bad")


@pytest.mark.parametrize(
    ("valid_mask", "max_pixels"),
    [(np.ones((1, 1), dtype=bool), 1), (np.ones((2, 2), dtype=bool), 1)],
)
@pytest.mark.parametrize("seed", [True, 1.5, "1"])
def test_sample_valid_pixels_rejects_invalid_seed_before_population_branch(
    valid_mask: np.ndarray, max_pixels: int, seed: object
) -> None:
    with pytest.raises(ValueError, match="^seed must be a non-boolean integer$"):
        sample_valid_pixels(valid_mask, max_pixels=max_pixels, seed=seed, frame_key="frame")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("valid_mask", "max_pixels"),
    [(np.ones((1, 1), dtype=bool), 1), (np.ones((2, 2), dtype=bool), 1)],
)
@pytest.mark.parametrize("frame_key", [None, 3])
def test_sample_valid_pixels_rejects_nonstring_key_before_population_branch(
    valid_mask: np.ndarray, max_pixels: int, frame_key: object
) -> None:
    with pytest.raises(ValueError, match="^frame_key must be a string$"):
        sample_valid_pixels(valid_mask, max_pixels=max_pixels, seed=1, frame_key=frame_key)  # type: ignore[arg-type]


def test_sample_frames_writes_sampled_rows_with_pose_and_intrinsics(tmp_path: Path) -> None:
    sequence_root = tmp_path / "raw" / "rgbd_dataset_freiburg1_xyz"
    (sequence_root / "rgb").mkdir(parents=True)
    (sequence_root / "depth").mkdir()
    (sequence_root / "rgb.txt").write_text("0.00 rgb/a.png\n0.50 rgb/b.png\n", encoding="utf-8")
    (sequence_root / "depth.txt").write_text("0.00 depth/a.png\n0.50 depth/b.png\n", encoding="utf-8")
    (sequence_root / "groundtruth.txt").write_text(
        "0.00 1 2 3 0 0 0 1\n0.50 4 5 6 0 0 0 1\n", encoding="utf-8"
    )
    manifest = tmp_path / "splits.yaml"
    manifest.write_text(
        "debug:\n  - freiburg1_xyz\ntrain:\n  - freiburg1_desk\n  - freiburg1_room\n  - freiburg2_xyz\n  - freiburg2_desk\nvalidation:\n  - freiburg1_360\n  - freiburg2_desk_with_person\ntest:\n  - freiburg3_long_office_household\n  - freiburg3_sitting_static\n  - freiburg3_walking_xyz\n",
        encoding="utf-8",
    )
    config = tmp_path / "base.yaml"
    config.write_text(
        Path("configs/base.yaml").read_text(encoding="utf-8").replace(
            "root: data/raw/tum", f"root: {tmp_path / 'raw'}"
        ),
        encoding="utf-8",
    )
    output = tmp_path / "indexes" / "debug.jsonl"

    result = CliRunner().invoke(
        app,
        [
            "sample-frames",
            "--split",
            "debug",
            "--output",
            str(output),
            "--config",
            str(config),
            "--manifest",
            str(manifest),
        ],
    )

    assert result.exit_code == 0, result.output
    rows = [__import__("json").loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert [row["timestamp_s"] for row in rows] == [0.0, 0.5]
    assert rows[0]["split"] == "debug"
    assert rows[0]["sequence"] == "freiburg1_xyz"
    assert rows[0]["pose_t_xyz_q_xyzw"] == [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]
    assert rows[0]["intrinsics"] == [[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]]
    assert "freiburg1_xyz: matched=2 sampled=2" in result.stdout
    assert "total_rows=2" in result.stdout
