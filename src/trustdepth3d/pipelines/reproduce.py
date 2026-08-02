"""Small deterministic helpers for the isolated debug reproduction workflow."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path


def _atomic_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_debug_indexes(source: Path, output_dir: Path) -> dict[str, Path]:
    """Create isolated smoke-only train/validation views and a one-frame index."""
    try:
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid debug sampled index: {exc}") from exc
    if len(rows) < 4 or any(
        not isinstance(row, dict) or row.get("split") != "debug" for row in rows
    ):
        raise ValueError("debug sampled index requires at least four debug rows")

    midpoint = len(rows) // 2
    train = [{**row, "split": "train"} for row in rows[:midpoint]]
    validation = [{**row, "split": "validation"} for row in rows[midpoint:]]
    outputs = {
        "train": output_dir / "debug-as-train.jsonl",
        "validation": output_dir / "debug-as-validation.jsonl",
        "one_frame": output_dir / "debug-one-frame.jsonl",
    }
    _atomic_jsonl(outputs["train"], train)
    _atomic_jsonl(outputs["validation"], validation)
    _atomic_jsonl(outputs["one_frame"], rows[:1])
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = parser.parse_args()
    outputs = prepare_debug_indexes(arguments.source, arguments.output_dir)
    print(" ".join(f"{name}={path}" for name, path in outputs.items()))


if __name__ == "__main__":
    main()
