import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.pipelines.artifact_manifest import (
    FINAL_ARTIFACT_SPECS,
    RELEASE_ARTIFACT_SPECS,
    ArtifactSpec,
    validate_artifact_manifest,
    verify_artifact_manifest,
)
from trustdepth3d.pipelines.stage_manifest import (
    record_stage_completion,
    stage_is_complete,
)


def _write_valid_artifacts(root: Path) -> tuple[ArtifactSpec, ...]:
    specs = (
        ArtifactSpec("artifacts/metrics/results.csv", "csv"),
        ArtifactSpec("artifacts/models/model.json", "json"),
        ArtifactSpec("artifacts/reports/report.md", "file"),
    )
    for spec in specs:
        path = root / spec.path
        path.parent.mkdir(parents=True, exist_ok=True)
        if spec.kind == "csv":
            path.write_text("metric,value\nAUROC,0.75\n", encoding="utf-8")
        elif spec.kind == "json":
            path.write_text(json.dumps({"schema_version": 1}) + "\n", encoding="utf-8")
        else:
            path.write_text("# Reproducible report\n", encoding="utf-8")
    return specs


def test_final_artifact_specs_cover_models_metrics_pointclouds_and_reports() -> None:
    paths = {spec.path for spec in FINAL_ARTIFACT_SPECS}

    assert "artifacts/models/frozen-method.json" in paths
    assert "artifacts/metrics/test-methods.csv" in paths
    assert "artifacts/metrics/test-pointclouds.csv" in paths
    assert "artifacts/metrics/runtime.csv" in paths
    assert "artifacts/pointclouds/test/manifest.json" in paths
    assert "artifacts/reports/failure-cases.md" in paths


def test_artifact_manifest_contains_relative_paths_sizes_and_sha256(tmp_path: Path) -> None:
    specs = _write_valid_artifacts(tmp_path)

    payload = validate_artifact_manifest(tmp_path, specs)

    assert payload["schema_version"] == 1
    assert payload["status"] == "complete"
    records = payload["artifacts"]
    assert [record["path"] for record in records] == sorted(spec.path for spec in specs)
    assert all(record["size_bytes"] > 0 for record in records)
    assert all(len(record["sha256"]) == 64 for record in records)


def test_artifact_manifest_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing required artifact"):
        validate_artifact_manifest(
            tmp_path,
            (ArtifactSpec("artifacts/metrics/missing.csv", "csv"),),
        )


def test_artifact_manifest_rejects_csv_without_data_rows(tmp_path: Path) -> None:
    path = tmp_path / "artifacts/metrics/empty.csv"
    path.parent.mkdir(parents=True)
    path.write_text("metric,value\n", encoding="utf-8")

    with pytest.raises(ValueError, match="CSV has no data rows"):
        validate_artifact_manifest(
            tmp_path,
            (ArtifactSpec("artifacts/metrics/empty.csv", "csv"),),
        )


def test_artifact_manifest_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "artifacts/models/broken.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not valid json}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON"):
        validate_artifact_manifest(
            tmp_path,
            (ArtifactSpec("artifacts/models/broken.json", "json"),),
        )


def test_verify_artifact_manifest_detects_content_tampering(tmp_path: Path) -> None:
    specs = _write_valid_artifacts(tmp_path)
    manifest = tmp_path / "artifact-manifest.json"
    manifest.write_text(
        json.dumps(validate_artifact_manifest(tmp_path, specs), indent=2) + "\n",
        encoding="utf-8",
    )

    verified = verify_artifact_manifest(manifest, root=tmp_path)
    assert len(verified["artifacts"]) == 3

    (tmp_path / "artifacts/reports/report.md").write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_artifact_manifest(manifest, root=tmp_path)


def test_release_specs_cover_public_categories_without_private_data_or_weights() -> None:
    paths = {spec.path for spec in RELEASE_ARTIFACT_SPECS}

    assert "artifacts/metrics/final-source-snapshot.sha256" in paths
    assert "configs/base.yaml" in paths
    assert "artifacts/models/proposed-logistic.joblib" in paths
    assert "artifacts/metrics/test-methods.csv" in paths
    assert "artifacts/figures/day26/feature-ablation.png" in paths
    assert (
        "artifacts/figures/day15-17/"
        "freiburg1_xyz-1305031102.175304-features.png"
    ) in paths
    assert "artifacts/figures/day24/fr3-sitting-static-gt-base-open3d.png" in paths
    assert "docs/report/trustdepth3d_report.md" in paths
    assert "artifacts/reports/final-audit.md" in paths
    assert "artifacts/reports/email-summary.md" in paths
    assert "artifacts/reports/trustdepth3d-demo.mp4" in paths
    assert not any(path.startswith(("data/raw/", "artifacts/cache/")) for path in paths)
    assert not any("unidepth" in path.lower() and "commit" not in path.lower() for path in paths)


def test_verify_artifacts_cli_reports_verified_count_and_rejects_tampering(
    tmp_path: Path,
) -> None:
    specs = _write_valid_artifacts(tmp_path)
    manifest = tmp_path / "artifact-manifest.json"
    manifest.write_text(
        json.dumps(validate_artifact_manifest(tmp_path, specs), indent=2) + "\n",
        encoding="utf-8",
    )
    command = ["verify-artifacts", "--manifest", str(manifest), "--root", str(tmp_path)]

    accepted = CliRunner().invoke(app, command)
    assert accepted.exit_code == 0
    assert "verified=3" in accepted.stdout

    (tmp_path / "artifacts/reports/report.md").write_text("tampered\n", encoding="utf-8")
    rejected = CliRunner().invoke(app, command)
    assert rejected.exit_code == 1
    assert "digest mismatch" in rejected.stdout


def test_stage_skip_requires_completion_manifest_with_matching_hashes(tmp_path: Path) -> None:
    source = tmp_path / "input.txt"
    output = tmp_path / "output.csv"
    manifest = tmp_path / "stage.done.json"
    source.write_text("source-v1\n", encoding="utf-8")
    output.write_text("metric,value\nA,1\n", encoding="utf-8")

    assert not stage_is_complete(manifest, inputs=(source,), outputs=(output,))
    record_stage_completion(manifest, inputs=(source,), outputs=(output,))
    assert stage_is_complete(manifest, inputs=(source,), outputs=(output,))

    source.write_text("source-v2\n", encoding="utf-8")
    assert not stage_is_complete(manifest, inputs=(source,), outputs=(output,))


def test_stage_skip_hashes_directory_contents(tmp_path: Path) -> None:
    source = tmp_path / "input.txt"
    output_dir = tmp_path / "cache"
    manifest = tmp_path / "stage.done.json"
    source.write_text("source\n", encoding="utf-8")
    output_dir.mkdir()
    cached = output_dir / "result.bin"
    cached.write_bytes(b"first")

    record_stage_completion(manifest, inputs=(source,), outputs=(output_dir,))
    assert stage_is_complete(manifest, inputs=(source,), outputs=(output_dir,))

    cached.write_bytes(b"changed")
    assert not stage_is_complete(manifest, inputs=(source,), outputs=(output_dir,))


def test_stage_hash_ignores_generated_python_bytecode(tmp_path: Path) -> None:
    source_dir = tmp_path / "source"
    output = tmp_path / "output.txt"
    manifest = tmp_path / "stage.done.json"
    source_dir.mkdir()
    (source_dir / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
    output.write_text("complete\n", encoding="utf-8")

    record_stage_completion(manifest, inputs=(source_dir,), outputs=(output,))
    pycache = source_dir / "__pycache__"
    pycache.mkdir()
    (pycache / "module.cpython-311.pyc").write_bytes(b"generated")

    assert stage_is_complete(manifest, inputs=(source_dir,), outputs=(output,))
