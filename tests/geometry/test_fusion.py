from __future__ import annotations

import numpy as np
import pytest

from trustdepth3d.geometry.fusion import ColoredPointFrame, fuse_sequence


def test_same_voxel_points_and_colors_are_averaged() -> None:
    frames = [
        ColoredPointFrame(
            points_world=np.array([[0.01, 0.01, 0.01]]),
            colors_rgb=np.array([[10, 20, 30]], dtype=np.uint8),
        ),
        ColoredPointFrame(
            points_world=np.array([[0.019, 0.011, 0.018]]),
            colors_rgb=np.array([[30, 40, 50]], dtype=np.uint8),
        ),
    ]

    points, colors = fuse_sequence(frames, voxel_size_m=0.02)

    np.testing.assert_allclose(points, [[0.0145, 0.0105, 0.014]])
    np.testing.assert_allclose(colors, [[20.0, 30.0, 40.0]])


def test_voxels_are_returned_in_lexicographic_index_order() -> None:
    frame = ColoredPointFrame(
        points_world=np.array(
            [
                [1.01, 0.01, 0.01],
                [-0.99, 0.01, 0.01],
                [0.01, 1.01, 0.01],
                [0.01, 0.01, 1.01],
            ]
        ),
        colors_rgb=np.array(
            [[1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0]], dtype=np.uint8
        ),
    )

    points, colors = fuse_sequence([frame], voxel_size_m=1.0)

    np.testing.assert_allclose(
        points,
        [
            [-0.99, 0.01, 0.01],
            [0.01, 0.01, 1.01],
            [0.01, 1.01, 0.01],
            [1.01, 0.01, 0.01],
        ],
    )
    np.testing.assert_array_equal(colors[:, 0], [2.0, 4.0, 3.0, 1.0])


@pytest.mark.parametrize("voxel_size", [0.0, -0.1, np.nan, np.inf])
def test_invalid_voxel_size_is_rejected(voxel_size: float) -> None:
    frame = ColoredPointFrame(
        points_world=np.zeros((1, 3)),
        colors_rgb=np.zeros((1, 3), dtype=np.uint8),
    )

    with pytest.raises(ValueError, match="voxel"):
        fuse_sequence([frame], voxel_size)


def test_empty_frame_iterable_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        fuse_sequence([], voxel_size_m=0.02)


def test_frames_are_consumed_streamingly_before_generator_resumes() -> None:
    first_points = np.array([[0.1, 0.0, 0.0]])

    def frames():
        yield ColoredPointFrame(
            first_points, np.array([[10, 20, 30]], dtype=np.uint8)
        )
        first_points[:] = [10.1, 0.0, 0.0]
        yield ColoredPointFrame(
            np.array([[1.1, 0.0, 0.0]]),
            np.array([[40, 50, 60]], dtype=np.uint8),
        )

    points, _ = fuse_sequence(frames(), voxel_size_m=1.0)

    np.testing.assert_allclose(points, [[0.1, 0.0, 0.0], [1.1, 0.0, 0.0]])
