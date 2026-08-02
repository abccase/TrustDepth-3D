import json
from pathlib import Path

from trustdepth3d.pipelines.reproduce import prepare_debug_indexes

ROOT = Path(__file__).resolve().parents[2]


def test_makefile_exposes_strict_documented_entrypoints() -> None:
    contents = (ROOT / "Makefile").read_text(encoding="utf-8")

    assert "doctor:" in contents
    assert "td3d doctor --config configs/base.yaml" in contents
    assert "test:" in contents
    assert "pytest -q" in contents
    assert "ruff check src tests" in contents
    assert "reproduce-debug:" in contents
    assert "run_all.sh debug" in contents
    assert "reproduce-results:" in contents
    assert "run_all.sh results" in contents
    assert "reproduce-from-data:" in contents
    assert "run_all.sh from-data" in contents


def test_run_all_uses_strict_mode_and_git_root() -> None:
    lines = (ROOT / "scripts/run_all.sh").read_text(encoding="utf-8").splitlines()
    contents = "\n".join(lines)

    assert lines[0] == "#!/usr/bin/env bash"
    assert lines[1] == "set -euo pipefail"
    assert "git rev-parse --show-toplevel" in contents
    assert "stage-manifest" in contents
    assert "debug)" in contents
    assert "results)" in contents
    assert "from-data)" in contents
    assert "|| true" not in contents


def test_prepare_debug_indexes_isolates_temporary_train_and_validation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "debug.jsonl"
    original = [
        {
            "sequence": "debug-sequence",
            "split": "debug",
            "timestamp_s": float(index),
        }
        for index in range(4)
    ]
    source.write_text(
        "".join(json.dumps(row) + "\n" for row in original),
        encoding="utf-8",
    )

    outputs = prepare_debug_indexes(source, tmp_path / "indexes")

    train = [json.loads(line) for line in outputs["train"].read_text().splitlines()]
    validation = [
        json.loads(line) for line in outputs["validation"].read_text().splitlines()
    ]
    one_frame = [json.loads(line) for line in outputs["one_frame"].read_text().splitlines()]
    assert len(train) == len(validation) == 2
    assert {row["split"] for row in train} == {"train"}
    assert {row["split"] for row in validation} == {"validation"}
    assert one_frame == original[:1]
    assert [json.loads(line) for line in source.read_text().splitlines()] == original
