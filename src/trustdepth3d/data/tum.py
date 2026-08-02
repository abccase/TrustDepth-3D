from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from trustdepth3d.data.association import TimedPath, associate_nearest, parse_timed_paths

_INTRINSICS = np.array(
    [[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]], dtype=np.float32
)


@dataclass(frozen=True)
class TUMFrame:
    sequence: str
    timestamp_s: float
    rgb_path: Path
    depth_path: Path
    pose_t_xyz_q_xyzw: np.ndarray
    intrinsics: np.ndarray


def parse_poses(source: Path) -> list[tuple[float, np.ndarray]]:
    records: list[tuple[float, np.ndarray]] = []
    for line_number, raw_line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        columns = line.split()
        if len(columns) != 8:
            raise ValueError(f"{source}: line {line_number}: expected 8 columns")
        try:
            timestamp_s = float(columns[0])
            pose = np.asarray(columns[1:], dtype=np.float32)
        except ValueError as exc:
            raise ValueError(f"{source}: line {line_number}: invalid pose numeric value") from exc
        if not isfinite(timestamp_s) or not np.isfinite(pose).all():
            raise ValueError(f"{source}: line {line_number}: invalid pose numeric value")
        records.append((timestamp_s, pose))
    return records


class TUMSequence:
    def __init__(
        self,
        sequence_root: Path,
        rgb_depth_max_delta_s: float = 0.02,
        rgb_pose_max_delta_s: float = 0.02,
    ) -> None:
        if (
            not isfinite(rgb_depth_max_delta_s)
            or rgb_depth_max_delta_s < 0
            or not isfinite(rgb_pose_max_delta_s)
            or rgb_pose_max_delta_s < 0
        ):
            raise ValueError("max_delta_s must be finite and non-negative")
        self.sequence_root = sequence_root
        self.rgb_depth_max_delta_s = rgb_depth_max_delta_s
        self.rgb_pose_max_delta_s = rgb_pose_max_delta_s
        self.unmatched_counts: dict[str, int] = {}
        self.match_provenance: list[dict[str, float]] = []

    def frames(self) -> list[TUMFrame]:
        rgb_records = parse_timed_paths(self.sequence_root / "rgb.txt", self.sequence_root)
        depth_records = parse_timed_paths(self.sequence_root / "depth.txt", self.sequence_root)
        pose_records = parse_poses(self.sequence_root / "groundtruth.txt")
        rgb_depth = associate_nearest(rgb_records, depth_records, self.rgb_depth_max_delta_s)
        pose_paths = [TimedPath(timestamp, Path(str(index))) for index, (timestamp, _) in enumerate(pose_records)]
        rgb_pose = associate_nearest(
            [rgb for rgb, _ in rgb_depth], pose_paths, self.rgb_pose_max_delta_s
        )
        depth_for_rgb = {rgb: depth for rgb, depth in rgb_depth}
        frames: list[TUMFrame] = []
        provenance: list[dict[str, float]] = []
        for rgb, pose_path in rgb_pose:
            depth = depth_for_rgb[rgb]
            pose_timestamp, pose = pose_records[int(pose_path.path.name)]
            pose_array = pose.copy()
            intrinsics = _INTRINSICS.copy()
            pose_array.setflags(write=False)
            intrinsics.setflags(write=False)
            frames.append(
                TUMFrame(
                    sequence=self.sequence_root.name.removeprefix("rgbd_dataset_"),
                    timestamp_s=rgb.timestamp_s,
                    rgb_path=rgb.path,
                    depth_path=depth.path,
                    pose_t_xyz_q_xyzw=pose_array,
                    intrinsics=intrinsics,
                )
            )
            provenance.append(
                {
                    "rgb_timestamp_s": rgb.timestamp_s,
                    "depth_timestamp_s": depth.timestamp_s,
                    "pose_timestamp_s": pose_timestamp,
                    "rgb_depth_delta_s": abs(rgb.timestamp_s - depth.timestamp_s),
                    "rgb_pose_delta_s": abs(rgb.timestamp_s - pose_timestamp),
                }
            )
        self.unmatched_counts = {
            "rgb_depth": len(rgb_records) - len(rgb_depth),
            "rgb_pose": len(rgb_depth) - len(frames),
        }
        self.match_provenance = provenance
        return frames

    def load_rgb(self, frame: TUMFrame) -> np.ndarray:
        bgr = cv2.imread(str(frame.rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"unable to read RGB image: {frame.rgb_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def load_depth_m(self, frame: TUMFrame) -> np.ndarray:
        depth = cv2.imread(str(frame.depth_path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"unable to read depth image: {frame.depth_path}")
        if depth.dtype != np.uint16:
            raise ValueError("TUM depth image must be uint16")
        rgb = self.load_rgb(frame)
        if rgb.shape[:2] != depth.shape[:2]:
            raise ValueError("RGB-depth shape mismatch")
        depth_m = depth.astype(np.float32) / 5000.0
        depth_m[depth == 0] = np.nan
        return depth_m
