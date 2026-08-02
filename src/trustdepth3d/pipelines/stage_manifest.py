"""Content-addressed completion manifests for reproducibility stages."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path_record(path: Path) -> dict[str, object]:
    resolved = path.resolve()
    if resolved.is_file():
        return {
            "path": resolved.as_posix(),
            "kind": "file",
            "sha256": _file_sha256(resolved),
            "size_bytes": resolved.stat().st_size,
        }
    if not resolved.is_dir():
        raise ValueError(f"stage path does not exist: {path}")

    digest = hashlib.sha256()
    files = 0
    size_bytes = 0
    for child in sorted(
        item
        for item in resolved.rglob("*")
        if item.is_file()
        and "__pycache__" not in item.relative_to(resolved).parts
        and item.suffix != ".pyc"
    ):
        relative = child.relative_to(resolved).as_posix()
        child_sha = _file_sha256(child)
        child_size = child.stat().st_size
        digest.update(f"{relative}\0{child_sha}\0{child_size}\n".encode())
        files += 1
        size_bytes += child_size
    return {
        "path": resolved.as_posix(),
        "kind": "directory",
        "sha256": digest.hexdigest(),
        "files": files,
        "size_bytes": size_bytes,
    }


def _records(paths: Sequence[Path]) -> list[dict[str, object]]:
    return [_path_record(path) for path in paths]


def record_stage_completion(
    manifest_path: Path,
    *,
    inputs: Sequence[Path],
    outputs: Sequence[Path],
) -> dict[str, object]:
    """Atomically record a successful stage with exact input/output hashes."""
    if not inputs or not outputs:
        raise ValueError("stage completion requires at least one input and output")
    payload: dict[str, object] = {
        "schema_version": 1,
        "status": "complete",
        "inputs": _records(inputs),
        "outputs": _records(outputs),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{manifest_path.name}.tmp-", dir=manifest_path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(temporary, manifest_path)
    finally:
        temporary.unlink(missing_ok=True)
    return payload


def stage_is_complete(
    manifest_path: Path,
    *,
    inputs: Sequence[Path],
    outputs: Sequence[Path],
) -> bool:
    """Return true only for a valid complete manifest whose hashes still match."""
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != 1
            or payload.get("status") != "complete"
        ):
            return False
        return payload.get("inputs") == _records(inputs) and payload.get("outputs") == _records(
            outputs
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "record"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--input", type=Path, action="append", required=True, dest="inputs")
    parser.add_argument("--output", type=Path, action="append", required=True, dest="outputs")
    arguments = parser.parse_args()
    if arguments.action == "record":
        record_stage_completion(
            arguments.manifest,
            inputs=arguments.inputs,
            outputs=arguments.outputs,
        )
        print(f"stage-manifest recorded={arguments.manifest}")
        return
    complete = stage_is_complete(
        arguments.manifest,
        inputs=arguments.inputs,
        outputs=arguments.outputs,
    )
    print(f"stage-manifest complete={str(complete).lower()} manifest={arguments.manifest}")
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
