import io
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Self

import pytest
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.data.manifest import (
    DatasetEntry,
    extract_archive,
    load_manifest,
    validate_sequence,
)

MANIFEST_PATH = Path("configs/splits/tum_rgbd.yaml")


def _complete_sequence(root: Path) -> Path:
    root.mkdir(parents=True)
    for filename in ("rgb.txt", "depth.txt", "groundtruth.txt"):
        (root / filename).write_text("# fixture\n", encoding="utf-8")
    (root / "rgb").mkdir()
    (root / "depth").mkdir()
    return root


def _archive(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, payload in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


def test_manifest_has_exact_frozen_split_coverage() -> None:
    entries = load_manifest(MANIFEST_PATH)

    assert {entry.split for entry in entries} == {"debug", "train", "validation", "test"}
    assert [entry.name for entry in entries] == [
        "freiburg1_xyz",
        "freiburg1_desk",
        "freiburg1_room",
        "freiburg2_xyz",
        "freiburg2_desk",
        "freiburg1_360",
        "freiburg2_desk_with_person",
        "freiburg3_long_office_household",
        "freiburg3_sitting_static",
        "freiburg3_walking_xyz",
    ]
    assert len({entry.name for entry in entries}) == 10
    assert {entry.name: entry.url for entry in entries} == {
        "freiburg1_xyz": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz",
        "freiburg1_desk": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz",
        "freiburg1_room": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz",
        "freiburg2_xyz": "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_xyz.tgz",
        "freiburg2_desk": "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk.tgz",
        "freiburg1_360": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_360.tgz",
        "freiburg2_desk_with_person": "https://cvg.cit.tum.de/rgbd/dataset/freiburg2/rgbd_dataset_freiburg2_desk_with_person.tgz",
        "freiburg3_long_office_household": "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_long_office_household.tgz",
        "freiburg3_sitting_static": "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_static.tgz",
        "freiburg3_walking_xyz": "https://cvg.cit.tum.de/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_walking_xyz.tgz",
    }
    assert all(entry.expected_root.startswith("rgbd_dataset_") for entry in entries)


def test_manifest_rejects_malformed_unknown_duplicate_and_nonfrozen_coverage(tmp_path: Path) -> None:
    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("- freiburg1_xyz\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_manifest(malformed)

    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(
        "debug:\n  - no_such_sequence\ntrain: []\nvalidation: []\ntest: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown sequence"):
        load_manifest(unknown)

    duplicate = tmp_path / "duplicate.yaml"
    duplicate.write_text(
        "debug:\n  - freiburg1_xyz\ntrain:\n  - freiburg1_xyz\nvalidation: []\ntest: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="freiburg1_xyz"):
        load_manifest(duplicate)

    incomplete = tmp_path / "incomplete.yaml"
    incomplete.write_text("debug:\n  - freiburg1_xyz\n", encoding="utf-8")
    with pytest.raises(ValueError, match="frozen coverage"):
        load_manifest(incomplete)


def test_validate_sequence_requires_all_five_tum_items(tmp_path: Path) -> None:
    root = _complete_sequence(tmp_path / "rgbd_dataset_freiburg1_xyz")
    assert validate_sequence(root) == []

    (root / "depth.txt").unlink()
    assert validate_sequence(root) == ["depth.txt"]


@pytest.mark.parametrize(
    ("item", "is_directory"),
    [
        ("rgb.txt", True),
        ("depth.txt", True),
        ("groundtruth.txt", True),
        ("rgb", False),
        ("depth", False),
    ],
)
def test_validate_sequence_rejects_wrong_required_item_types(
    tmp_path: Path, item: str, is_directory: bool
) -> None:
    root = _complete_sequence(tmp_path / "rgbd_dataset_freiburg1_xyz")
    target = root / item
    if target.is_dir():
        target.rmdir()
    else:
        target.unlink()
    if is_directory:
        target.mkdir()
    else:
        target.write_text("not the required type\n", encoding="utf-8")

    assert validate_sequence(root) == [item]


@pytest.mark.parametrize("item", ["rgb.txt", "depth.txt", "groundtruth.txt", "rgb", "depth"])
def test_validate_sequence_rejects_symlinked_required_items(tmp_path: Path, item: str) -> None:
    root = _complete_sequence(tmp_path / "rgbd_dataset_freiburg1_xyz")
    target = root / item
    if target.is_dir():
        target.rmdir()
        source = tmp_path / f"{item}-source"
        source.mkdir()
    else:
        target.unlink()
        source = tmp_path / f"{item}-source"
        source.write_text("target\n", encoding="utf-8")
    target.symlink_to(source, target_is_directory=source.is_dir())

    assert validate_sequence(root) == [item]


def test_extract_archive_rejects_traversal_and_links(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.tgz"
    _archive(archive, {"../outside.txt": b"escape"})

    with pytest.raises(ValueError, match="unsafe tar member"):
        extract_archive(archive, tmp_path / "raw")

    link_archive = tmp_path / "link.tgz"
    with tarfile.open(link_archive, "w:gz") as tar:
        link = tarfile.TarInfo("rgbd_dataset_freiburg1_xyz/rgb-link")
        link.type = tarfile.SYMTYPE
        link.linkname = "/tmp/outside"
        tar.addfile(link)

    with pytest.raises(ValueError, match="unsafe tar member"):
        extract_archive(link_archive, tmp_path / "raw")


def test_download_keeps_complete_sequence_and_uses_resumable_part_file(tmp_path: Path) -> None:
    from trustdepth3d.data.manifest import download_entry

    entry = DatasetEntry(
        name="freiburg1_xyz",
        split="debug",
        url="https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz",
        expected_root="rgbd_dataset_freiburg1_xyz",
    )
    raw_root = tmp_path / "raw"
    _complete_sequence(raw_root / entry.expected_root)
    calls: list[str] = []

    def forbidden_network(url: str):
        calls.append(url)
        raise AssertionError("network must not be called for a complete sequence")

    assert download_entry(entry, raw_root, opener=forbidden_network) is False
    assert calls == []

    payload = b"archive-bytes"

    class Response:
        def __init__(self) -> None:
            self.buffer = io.BytesIO(payload)

        def read(self, size: int) -> bytes:
            return self.buffer.read(size)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    incomplete_root = tmp_path / "incomplete"
    downloaded = download_entry(entry, incomplete_root, opener=lambda _: Response())
    assert downloaded is True
    assert (incomplete_root / "freiburg1_xyz.tgz").read_bytes() == payload
    assert not (incomplete_root / "freiburg1_xyz.tgz.part").exists()


def test_download_resumes_existing_partial_archive_with_range_request(tmp_path: Path) -> None:
    from trustdepth3d.data.manifest import download_entry

    entry = DatasetEntry(
        name="freiburg1_xyz",
        split="debug",
        url="https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz",
        expected_root="rgbd_dataset_freiburg1_xyz",
    )
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    (raw_root / "freiburg1_xyz.tgz.part").write_bytes(b"first-")
    seen_range: list[str | None] = []

    class Response:
        def read(self, size: int) -> bytes:
            if getattr(self, "sent", False):
                return b""
            self.sent = True
            return b"second"

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def opener(request: object) -> Response:
        seen_range.append(request.headers.get("Range"))
        return Response()

    assert download_entry(entry, raw_root, opener=opener) is True
    assert seen_range == ["bytes=6-"]
    assert (raw_root / "freiburg1_xyz.tgz").read_bytes() == b"first-second"


def test_download_restarts_partial_when_server_ignores_range(tmp_path: Path) -> None:
    from trustdepth3d.data.manifest import download_entry

    entry = DatasetEntry(
        name="freiburg1_xyz",
        split="debug",
        url="https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz",
        expected_root="rgbd_dataset_freiburg1_xyz",
    )
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    (raw_root / "freiburg1_xyz.tgz.part").write_bytes(b"stale-")

    class Response:
        status = 200

        def read(self, size: int) -> bytes:
            if getattr(self, "sent", False):
                return b""
            self.sent = True
            return b"replacement"

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    assert download_entry(entry, raw_root, opener=lambda _: Response()) is True
    assert (raw_root / "freiburg1_xyz.tgz").read_bytes() == b"replacement"


@pytest.mark.parametrize(
    "entry",
    [
        DatasetEntry(
            "freiburg1_forged",
            "debug",
            "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_forged.tgz",
            "rgbd_dataset_freiburg1_forged",
        ),
        DatasetEntry(
            "freiburg1_xyz",
            "debug",
            "https://example.invalid/forged.tgz",
            "rgbd_dataset_freiburg1_xyz",
        ),
        DatasetEntry(
            "freiburg1_xyz",
            "debug",
            "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz",
            "rgbd_dataset_forged",
        ),
        DatasetEntry(
            "freiburg1_xyz",
            "test",
            "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz",
            "rgbd_dataset_freiburg1_xyz",
        ),
    ],
)
def test_download_rejects_forged_dataset_entries_before_mutation(
    tmp_path: Path, entry: DatasetEntry
) -> None:
    from trustdepth3d.data.manifest import download_entry

    raw_root = tmp_path / "raw"
    network_calls: list[object] = []

    def forbidden_network(request: object) -> None:
        network_calls.append(request)
        raise AssertionError("network must not be called for forged entries")

    with pytest.raises(ValueError, match="frozen dataset entry"):
        download_entry(entry, raw_root, opener=forbidden_network)
    assert network_calls == []
    assert not raw_root.exists()


def test_data_check_reports_complete_and_incomplete_selected_sequences(tmp_path: Path) -> None:
    raw_root = tmp_path / "raw"
    _complete_sequence(raw_root / "rgbd_dataset_freiburg1_xyz")

    result = CliRunner().invoke(
        app, ["data-check", "--split", "debug", "--raw-root", str(raw_root)]
    )
    assert result.exit_code == 0, result.output
    assert "freiburg1_xyz: OK" in result.stdout

    (raw_root / "rgbd_dataset_freiburg1_xyz" / "depth").rmdir()
    missing = CliRunner().invoke(
        app, ["data-check", "--split", "debug", "--raw-root", str(raw_root)]
    )
    assert missing.exit_code != 0
    assert "depth" in missing.stdout


def test_download_script_exposes_resumable_split_command() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/download_tum.py", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--split" in result.stdout
