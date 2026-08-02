from __future__ import annotations

import numpy as np

from trustdepth3d.metrics.pointcloud import per_pixel_3d_error


def test_equal_depths_have_zero_per_pixel_3d_error() -> None:
    depth = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    mask = np.array([[True, False], [False, True]])

    errors = per_pixel_3d_error(depth, depth.copy(), np.eye(3), mask)

    np.testing.assert_array_equal(errors, np.zeros(2, dtype=np.float64))


def test_depth_difference_at_principal_point_is_axial_distance() -> None:
    pred = np.array([[2.1]], dtype=np.float64)
    gt = np.array([[2.0]], dtype=np.float64)

    errors = per_pixel_3d_error(pred, gt, np.eye(3), np.array([[True]]))

    np.testing.assert_allclose(errors, np.array([0.1]), rtol=0.0, atol=1e-12)


def test_off_axis_depth_difference_follows_the_shared_camera_ray() -> None:
    pred = np.full((1, 2), 2.1, dtype=np.float64)
    gt = np.full((1, 2), 2.0, dtype=np.float64)
    mask = np.array([[False, True]])

    errors = per_pixel_3d_error(pred, gt, np.eye(3), mask)

    np.testing.assert_allclose(errors, np.array([0.1 * np.sqrt(2.0)]), rtol=0.0, atol=1e-12)
