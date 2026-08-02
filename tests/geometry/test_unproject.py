from __future__ import annotations

import numpy as np
import pytest

from trustdepth3d.geometry.unproject import unproject_depth


def test_principal_point_at_two_metres_unprojects_to_optical_axis() -> None:
    depth = np.full((3, 3), 2.0, dtype=np.float32)
    intrinsics = np.array(
        [[100.0, 0.0, 1.0], [0.0, 120.0, 1.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    mask = np.zeros_like(depth, dtype=np.bool_)
    mask[1, 1] = True

    points, pixels = unproject_depth(depth, intrinsics, mask)

    np.testing.assert_allclose(points, np.array([[0.0, 0.0, 2.0]]), atol=0.0)
    np.testing.assert_array_equal(pixels, np.array([[1, 1]]))


def test_one_focal_length_right_and_down_maps_to_positive_x_and_y() -> None:
    depth = np.full((103, 103), 2.0, dtype=np.float32)
    intrinsics = np.array(
        [[100.0, 0.0, 1.0], [0.0, 100.0, 1.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    mask = np.zeros_like(depth, dtype=np.bool_)
    mask[1, 101] = True
    mask[101, 1] = True

    points, pixels = unproject_depth(depth, intrinsics, mask)

    np.testing.assert_array_equal(pixels, np.array([[1, 101], [101, 1]]))
    np.testing.assert_allclose(
        points,
        np.array([[2.0, 0.0, 2.0], [0.0, 2.0, 2.0]]),
        atol=0.0,
    )


def test_output_follows_argwhere_row_major_pixel_order() -> None:
    depth = np.array([[1.0, 9.0, 2.0], [3.0, 9.0, 4.0]], dtype=np.float32)
    intrinsics = np.eye(3, dtype=np.float64)
    mask = np.array([[True, False, True], [True, False, True]])

    points, pixels = unproject_depth(depth, intrinsics, mask)

    np.testing.assert_array_equal(pixels, np.array([[0, 0], [0, 2], [1, 0], [1, 2]]))
    np.testing.assert_allclose(
        points,
        np.array([[0.0, 0.0, 1.0], [4.0, 0.0, 2.0], [0.0, 3.0, 3.0], [8.0, 4.0, 4.0]]),
        atol=0.0,
    )


@pytest.mark.parametrize(
    "intrinsics",
    [
        np.eye(2),
        np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]),
        np.array([[1.0, 0.0, 1.0], [0.0, -1.0, 1.0], [0.0, 0.0, 1.0]]),
    ],
)
def test_invalid_intrinsics_are_rejected(intrinsics: np.ndarray) -> None:
    with pytest.raises(ValueError, match="intrinsics"):
        unproject_depth(
            np.ones((2, 2), dtype=np.float32),
            intrinsics,
            np.ones((2, 2), dtype=np.bool_),
        )
