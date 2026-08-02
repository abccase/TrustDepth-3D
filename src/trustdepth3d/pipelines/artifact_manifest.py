"""Validate and hash the required research artifacts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ArtifactKind = Literal["csv", "json", "file"]


@dataclass(frozen=True)
class ArtifactSpec:
    """A required project-relative artifact and its structural validator."""

    path: str
    kind: ArtifactKind


FINAL_ARTIFACT_SPECS: tuple[ArtifactSpec, ...] = (
    ArtifactSpec("artifacts/models/frozen-method.json", "json"),
    ArtifactSpec("artifacts/models/proposed-logistic.joblib", "file"),
    ArtifactSpec("artifacts/models/isotonic-raw.joblib", "file"),
    ArtifactSpec("artifacts/metrics/test-methods.csv", "csv"),
    ArtifactSpec("artifacts/metrics/test-per-sequence.csv", "csv"),
    ArtifactSpec("artifacts/metrics/test-sensitivity.csv", "csv"),
    ArtifactSpec("artifacts/metrics/test-pointclouds.csv", "csv"),
    ArtifactSpec("artifacts/metrics/runtime.csv", "csv"),
    ArtifactSpec("artifacts/metrics/failure-cases.csv", "csv"),
    ArtifactSpec("artifacts/pointclouds/test/manifest.json", "json"),
    ArtifactSpec("artifacts/reports/m4-3d-evaluation.md", "file"),
    ArtifactSpec("artifacts/reports/ablation-summary.md", "file"),
    ArtifactSpec("artifacts/reports/failure-cases.md", "file"),
)

RELEASE_ARTIFACT_SPECS: tuple[ArtifactSpec, ...] = (
    ArtifactSpec("README.md", "file"),
    ArtifactSpec("LICENSE", "file"),
    ArtifactSpec("NOTICE", "file"),
    ArtifactSpec("Makefile", "file"),
    ArtifactSpec("pyproject.toml", "file"),
    ArtifactSpec("configs/base.yaml", "file"),
    ArtifactSpec("configs/splits/tum_rgbd.yaml", "file"),
    ArtifactSpec("docs/protocol.md", "file"),
    ArtifactSpec("docs/report/trustdepth3d_report.md", "file"),
    ArtifactSpec("scripts/download_tum.py", "file"),
    ArtifactSpec("scripts/run_all.sh", "file"),
    ArtifactSpec("scripts/make_demo_video.sh", "file"),
    ArtifactSpec("artifacts/env/unidepth-commit.txt", "file"),
    ArtifactSpec("artifacts/metrics/final-source-snapshot.sha256", "file"),
    ArtifactSpec("artifacts/metrics/final-source-snapshot.digest", "file"),
    ArtifactSpec("artifacts/models/frozen-method.json", "json"),
    ArtifactSpec("artifacts/models/raw-direction.json", "json"),
    ArtifactSpec("artifacts/models/proposed-logistic.joblib", "file"),
    ArtifactSpec("artifacts/models/isotonic-raw.joblib", "file"),
    ArtifactSpec("artifacts/models/ablations/ablation-1.joblib", "file"),
    ArtifactSpec("artifacts/models/ablations/ablation-2.joblib", "file"),
    ArtifactSpec("artifacts/models/ablations/ablation-3.joblib", "file"),
    ArtifactSpec("artifacts/models/ablations/ablation-4.joblib", "file"),
    ArtifactSpec("artifacts/models/ablations/ablation-5.joblib", "file"),
    ArtifactSpec("artifacts/models/ablations/ablation-6.joblib", "file"),
    ArtifactSpec("artifacts/metrics/test-methods.csv", "csv"),
    ArtifactSpec("artifacts/metrics/test-per-sequence.csv", "csv"),
    ArtifactSpec("artifacts/metrics/test-sensitivity.csv", "csv"),
    ArtifactSpec("artifacts/metrics/test-pointclouds.csv", "csv"),
    ArtifactSpec("artifacts/metrics/runtime.csv", "csv"),
    ArtifactSpec("artifacts/metrics/test-bootstrap.json", "json"),
    ArtifactSpec("artifacts/metrics/test-depth-invariance.json", "json"),
    ArtifactSpec("artifacts/metrics/failure-case-analysis.csv", "csv"),
    ArtifactSpec("artifacts/pointclouds/test/manifest.json", "json"),
    ArtifactSpec(
        "artifacts/figures/day15-17/freiburg1_xyz-1305031102.175304-features.png",
        "file",
    ),
    ArtifactSpec("artifacts/figures/day21/test-methods/proposed-logistic/pooled.png", "file"),
    ArtifactSpec("artifacts/figures/day24/fr3-sitting-static-gt-base-open3d.png", "file"),
    ArtifactSpec("artifacts/figures/day25/macro-precision-recall-coverage.png", "file"),
    ArtifactSpec("artifacts/figures/day26/feature-ablation.png", "file"),
    ArtifactSpec(
        "artifacts/figures/day27/failure-cases/01-improvement-freiburg3_walking_xyz-1341846320.357889891.png",
        "file",
    ),
    ArtifactSpec(
        "artifacts/figures/day27/failure-cases/08-regression-freiburg3_long_office_household-1341848052.914694071.png",
        "file",
    ),
    ArtifactSpec("artifacts/reports/final-results.md", "file"),
    ArtifactSpec("artifacts/reports/final-audit.md", "file"),
    ArtifactSpec("artifacts/reports/email-summary.md", "file"),
    ArtifactSpec("artifacts/reports/m4-3d-evaluation.md", "file"),
    ArtifactSpec("artifacts/reports/ablation-summary.md", "file"),
    ArtifactSpec("artifacts/reports/failure-cases.md", "file"),
    ArtifactSpec("artifacts/reports/trustdepth3d-demo.mp4", "file"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_required_file(root: Path, relative_path: str) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"artifact path must be project-relative: {relative_path}")
    path = root / relative
    if not path.is_file():
        raise ValueError(f"missing required artifact: {relative_path}")
    if path.stat().st_size == 0:
        raise ValueError(f"required artifact is empty: {relative_path}")
    return path


def _validate_csv(path: Path, relative_path: str) -> None:
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            first_row = next(reader, None)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ValueError(f"invalid CSV: {relative_path}: {exc}") from exc
    if not header or not any(cell.strip() for cell in header):
        raise ValueError(f"CSV has no header: {relative_path}")
    if first_row is None:
        raise ValueError(f"CSV has no data rows: {relative_path}")


def _validate_json(path: Path, relative_path: str) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON: {relative_path}: {exc}") from exc
    if not isinstance(payload, (dict, list)):
        raise TypeError(f"JSON root must be an object or array: {relative_path}")


def validate_artifact_manifest(
    root: Path,
    specs: Sequence[ArtifactSpec] = FINAL_ARTIFACT_SPECS,
) -> dict[str, object]:
    """Validate required artifacts and return a deterministic hash manifest."""
    root = root.resolve()
    if not specs:
        raise ValueError("artifact specification must not be empty")
    if len({spec.path for spec in specs}) != len(specs):
        raise ValueError("artifact specification contains duplicate paths")

    records: list[dict[str, object]] = []
    for spec in sorted(specs, key=lambda item: item.path):
        path = _resolve_required_file(root, spec.path)
        if spec.kind == "csv":
            _validate_csv(path, spec.path)
        elif spec.kind == "json":
            _validate_json(path, spec.path)
        elif spec.kind != "file":
            raise ValueError(f"unsupported artifact kind: {spec.kind}")
        records.append(
            {
                "kind": spec.kind,
                "path": spec.path,
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return {"schema_version": 1, "status": "complete", "artifacts": records}


def verify_artifact_manifest(manifest_path: Path, *, root: Path) -> dict[str, object]:
    """Verify every record in an existing artifact manifest against disk."""
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid artifact manifest: {manifest_path}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != 1
        or payload.get("status") != "complete"
        or not isinstance(payload.get("artifacts"), list)
        or not payload["artifacts"]
    ):
        raise ValueError("artifact manifest schema mismatch")
    records = payload["artifacts"]
    paths: list[str] = []
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("artifact manifest records must be objects")
        try:
            relative = str(record["path"])
            kind = str(record["kind"])
            expected_size = int(record["size_bytes"])
            expected_sha = str(record["sha256"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("artifact manifest record schema mismatch") from exc
        if kind not in ("csv", "json", "file") or len(expected_sha) != 64:
            raise ValueError(f"artifact manifest record schema mismatch: {relative}")
        path = _resolve_required_file(root.resolve(), relative)
        if kind == "csv":
            _validate_csv(path, relative)
        elif kind == "json":
            _validate_json(path, relative)
        if path.stat().st_size != expected_size or _sha256(path) != expected_sha:
            raise ValueError(f"artifact digest mismatch: {relative}")
        paths.append(relative)
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise ValueError("artifact manifest paths must be unique and sorted")
    return payload


def write_artifact_manifest(
    root: Path,
    output_path: Path,
    specs: Sequence[ArtifactSpec] = FINAL_ARTIFACT_SPECS,
) -> dict[str, object]:
    """Validate final artifacts and atomically write their manifest."""
    payload = validate_artifact_manifest(root, specs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release", action="store_true", help="Write the public release manifest.")
    arguments = parser.parse_args()
    specs = RELEASE_ARTIFACT_SPECS if arguments.release else FINAL_ARTIFACT_SPECS
    payload = write_artifact_manifest(arguments.root, arguments.output, specs)
    print(f"validated={len(payload['artifacts'])} output={arguments.output}")


if __name__ == "__main__":
    main()
