from __future__ import annotations

import argparse
from pathlib import Path

from trustdepth3d.data.manifest import (
    download_entry,
    extract_archive,
    load_manifest,
    validate_sequence,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and safely extract frozen TUM RGB-D splits.")
    parser.add_argument("--split", required=True, help="One or more comma-separated frozen split names.")
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw/tum"))
    args = parser.parse_args()

    requested_splits = {name.strip() for name in args.split.split(",") if name.strip()}
    entries = load_manifest(Path("configs/splits/tum_rgbd.yaml"))
    available_splits = {entry.split for entry in entries}
    unknown_splits = requested_splits - available_splits
    if not requested_splits or unknown_splits:
        parser.error(f"unknown split(s): {', '.join(sorted(unknown_splits))}")

    for entry in entries:
        if entry.split not in requested_splits:
            continue
        if not validate_sequence(args.raw_root / entry.expected_root):
            print(f"{entry.name}: already structurally complete; skipping download")
            continue
        archive = args.raw_root / f"{entry.name}.tgz"
        if not archive.exists():
            print(f"{entry.name}: downloading official archive")
            download_entry(entry, args.raw_root)
        print(f"{entry.name}: safely extracting {archive}")
        extract_archive(archive, args.raw_root)
        missing = validate_sequence(args.raw_root / entry.expected_root)
        if missing:
            print(f"{entry.name}: incomplete after extraction: {', '.join(missing)}")
            return 1
        print(f"{entry.name}: complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
