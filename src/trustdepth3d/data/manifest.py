from __future__ import annotations

import os
import tarfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

import yaml

CHUNK_SIZE = 1024 * 1024
REQUIRED_ITEMS = ("rgb.txt", "depth.txt", "groundtruth.txt", "rgb", "depth")
FROZEN_SPLITS = {
    "debug": ("freiburg1_xyz",),
    "train": ("freiburg1_desk", "freiburg1_room", "freiburg2_xyz", "freiburg2_desk"),
    "validation": ("freiburg1_360", "freiburg2_desk_with_person"),
    "test": (
        "freiburg3_long_office_household",
        "freiburg3_sitting_static",
        "freiburg3_walking_xyz",
    ),
}
FROZEN_SEQUENCE_SPLITS = {
    sequence_name: split for split, sequence_names in FROZEN_SPLITS.items() for sequence_name in sequence_names
}
OFFICIAL_ARCHIVES = {
    "freiburg1_xyz": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz",
    "freiburg1_desk": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz",
    "freiburg1_room": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz",
    "freiburg2_xyz": "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_xyz.tgz",
    "freiburg2_desk": "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk.tgz",
    "freiburg1_360": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_360.tgz",
    "freiburg2_desk_with_person": (
        "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk_with_person.tgz"
    ),
    "freiburg3_long_office_household": (
        "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz"
    ),
    "freiburg3_sitting_static": (
        "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_static.tgz"
    ),
    "freiburg3_walking_xyz": "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_xyz.tgz",
}


@dataclass(frozen=True)
class DatasetEntry:
    name: str
    split: str
    url: str
    expected_root: str


def load_manifest(path: Path) -> list[DatasetEntry]:
    with path.open(encoding="utf-8") as manifest_file:
        raw = yaml.safe_load(manifest_file)
    if not isinstance(raw, dict):
        # The public loader contract deliberately reports all manifest validation as ValueError.
        raise ValueError("manifest must be a mapping")  # noqa: TRY004
    if set(raw) != set(FROZEN_SPLITS):
        raise ValueError("manifest has non-frozen coverage")

    entries: list[DatasetEntry] = []
    seen: set[str] = set()
    for split, expected_names in FROZEN_SPLITS.items():
        names = raw.get(split)
        if not isinstance(names, list):
            # The public loader contract deliberately reports all manifest validation as ValueError.
            raise ValueError("manifest has non-frozen coverage")  # noqa: TRY004
        for name in names:
            if not isinstance(name, str) or name not in OFFICIAL_ARCHIVES:
                raise ValueError(f"unknown sequence: {name}")
            if name in seen:
                raise ValueError(f"duplicate sequence: {name}")
            seen.add(name)
        if tuple(names) != expected_names:
            raise ValueError("manifest has non-frozen coverage")
        for name in names:
            entries.append(
                DatasetEntry(
                    name=name,
                    split=split,
                    url=OFFICIAL_ARCHIVES[name],
                    expected_root=f"rgbd_dataset_{name}",
                )
            )
    return entries


def validate_sequence(sequence_root: Path) -> list[str]:
    missing = []
    for item in REQUIRED_ITEMS:
        candidate = sequence_root / item
        required_type_matches = candidate.is_dir() if item in {"rgb", "depth"} else candidate.is_file()
        if candidate.is_symlink() or not required_type_matches:
            missing.append(item)
    return missing


def _validate_frozen_entry(entry: DatasetEntry) -> None:
    if (
        entry.name not in OFFICIAL_ARCHIVES
        or entry.split != FROZEN_SEQUENCE_SPLITS.get(entry.name)
        or entry.url != OFFICIAL_ARCHIVES[entry.name]
        or entry.expected_root != f"rgbd_dataset_{entry.name}"
    ):
        raise ValueError("frozen dataset entry mismatch")


def download_entry(
    entry: DatasetEntry,
    raw_root: Path,
    opener: Callable[[Request], object] = urlopen,
) -> bool:
    _validate_frozen_entry(entry)
    if not validate_sequence(raw_root / entry.expected_root):
        return False

    raw_root.mkdir(parents=True, exist_ok=True)
    archive = raw_root / f"{entry.name}.tgz"
    partial = raw_root / f"{entry.name}.tgz.part"
    headers = {"Range": f"bytes={partial.stat().st_size}-"} if partial.exists() else {}
    request = Request(entry.url, headers=headers)
    with opener(request) as response:
        mode = "wb" if headers and getattr(response, "status", 206) == 200 else "ab"
        with partial.open(mode) as output:
            while chunk := response.read(CHUNK_SIZE):
                output.write(chunk)
    os.replace(partial, archive)
    return True


def extract_archive(archive_path: Path, raw_root: Path) -> None:
    raw_root.mkdir(parents=True, exist_ok=True)
    destination = raw_root.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            member_path = (destination / member.name).resolve()
            if (
                not member_path.is_relative_to(destination)
                or member.issym()
                or member.islnk()
                or not (member.isfile() or member.isdir())
            ):
                raise ValueError(f"unsafe tar member: {member.name}")
        archive.extractall(destination, members=members, filter="data")
