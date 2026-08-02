from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def tum_pose_to_matrix(tx_ty_tz_qx_qy_qz_qw: np.ndarray) -> np.ndarray:
    """Return the TUM ``T_world_camera`` homogeneous transform."""
    pose = np.asarray(tx_ty_tz_qx_qy_qz_qw, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("pose must be a finite array with shape (7,)")
    quaternion = pose[3:]
    quaternion_norm = float(np.linalg.norm(quaternion))
    if quaternion_norm == 0.0:
        raise ValueError("pose quaternion must be non-zero")
    quaternion = quaternion / quaternion_norm
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    transform[:3, 3] = pose[:3]
    return transform


def transform_points(
    points_camera: np.ndarray,
    t_world_camera: np.ndarray,
) -> np.ndarray:
    """Transform row-vector camera points into world coordinates.

    ``t_world_camera`` follows the column-vector convention. The equivalent
    row-vector expression used here is ``points @ R.T + translation``.
    """
    points = np.asarray(points_camera)
    transform = np.asarray(t_world_camera, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1:] != (3,)
        or not np.issubdtype(points.dtype, np.number)
        or not np.isfinite(points).all()
    ):
        raise ValueError("points_camera must be a finite numeric Nx3 array")
    if (
        transform.shape != (4, 4)
        or not np.isfinite(transform).all()
        or not np.allclose(
            transform[3], np.array([0.0, 0.0, 0.0, 1.0]), rtol=0.0, atol=1e-12
        )
    ):
        raise ValueError("transform must be a finite homogeneous 4x4 matrix")
    return points.astype(np.float64, copy=False) @ transform[:3, :3].T + transform[
        :3, 3
    ]
