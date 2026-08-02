from __future__ import annotations

import numpy as np
import pytest

from trustdepth3d.geometry.poses import transform_points, tum_pose_to_matrix


def test_identity_quaternion_translates_camera_origin_to_world() -> None:
    pose = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0])

    transform = tum_pose_to_matrix(pose)
    transformed = transform_points(np.zeros((1, 3)), transform)

    np.testing.assert_allclose(transformed, [[1.0, 2.0, 3.0]], atol=1e-12)
    np.testing.assert_array_equal(transform[3], [0.0, 0.0, 0.0, 1.0])


def test_z_axis_ninety_degree_rotation_maps_x_to_y() -> None:
    half_angle = np.pi / 4.0
    pose = np.array(
        [0.0, 0.0, 0.0, 0.0, 0.0, np.sin(half_angle), np.cos(half_angle)]
    )

    transform = tum_pose_to_matrix(pose)
    transformed = transform_points(np.array([[1.0, 0.0, 0.0]]), transform)

    np.testing.assert_allclose(transformed, [[0.0, 1.0, 0.0]], atol=1e-6)


def test_non_unit_quaternion_is_normalized() -> None:
    unit = tum_pose_to_matrix(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))
    scaled = tum_pose_to_matrix(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7.0]))

    np.testing.assert_allclose(scaled, unit, atol=1e-12)


def test_zero_quaternion_is_rejected() -> None:
    with pytest.raises(ValueError, match="quaternion"):
        tum_pose_to_matrix(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))


@pytest.mark.parametrize(
    "pose",
    [
        np.zeros(6),
        np.zeros(8),
        np.array([0.0, 0.0, 0.0, 0.0, 0.0, np.nan, 1.0]),
    ],
)
def test_invalid_pose_shape_or_values_are_rejected(pose: np.ndarray) -> None:
    with pytest.raises(ValueError, match="pose"):
        tum_pose_to_matrix(pose)


def test_transform_points_rejects_non_homogeneous_matrix() -> None:
    transform = np.eye(4)
    transform[3, 0] = 1.0

    with pytest.raises(ValueError, match="transform"):
        transform_points(np.zeros((1, 3)), transform)
