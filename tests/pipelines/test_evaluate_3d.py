from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.pipelines.reconstruct import (
    EXPECTED_RECONSTRUCTION_METHODS,
    _write_binary_ply,
    evaluate_pointcloud_directory,
    plan_reconstruction_jobs,
)


def test_evaluate_3d_writes_sequence_macro_rows_and_coverage_figures(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    pointcloud_dir = tmp_path / "clouds"
    ply = pointcloud_dir / "fixture.ply"
    points = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    _write_binary_ply(ply, points, np.zeros((2, 3)))
    digest = hashlib.sha256(ply.read_bytes()).hexdigest()
    coverages = (1.0, 0.9, 0.8, 0.7, 0.5)
    records = []
    for job in plan_reconstruction_jobs(
        ("fixture",), EXPECTED_RECONSTRUCTION_METHODS, coverages
    ):
        records.append(
            {
                "split": "test",
                "sequence": job.sequence,
                "method": job.method,
                "target_coverage": job.coverage,
                "realized_coverage": job.coverage,
                "voxel_size_m": 0.02,
                "ply_path": ply.relative_to(tmp_path).as_posix(),
                "ply_sha256": digest,
                "fused_points": 2,
            }
        )
    manifest = {
        "schema_version": 1,
        "split": "test",
        "methods": list(EXPECTED_RECONSTRUCTION_METHODS),
        "coverages": list(coverages),
        "voxel_size_m": 0.02,
        "jobs": 27,
        "records": records,
    }
    pointcloud_dir.mkdir(parents=True, exist_ok=True)
    (pointcloud_dir / "manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    output = tmp_path / "metrics.csv"
    figures = tmp_path / "figures"

    table = evaluate_pointcloud_directory(
        pointcloud_dir,
        split="test",
        threshold_m=0.05,
        output_path=output,
        figures_root=figures,
        root=tmp_path,
    )

    assert len(table) == 52
    assert set(table["aggregation"]) == {"sequence", "macro_mean"}
    assert set(table["method"]) == set(EXPECTED_RECONSTRUCTION_METHODS)
    assert (table[["precision", "recall", "fscore"]] == 1.0).all().all()
    assert output.is_file()
    assert (figures / "fixture-precision-recall-coverage.png").is_file()
    assert (figures / "macro-precision-recall-coverage.png").is_file()


def test_evaluate_3d_cli_dispatches_frozen_defaults(tmp_path: Path, monkeypatch) -> None:
    observed: dict[str, object] = {}

    def fake_evaluate(*args: object, **kwargs: object) -> pd.DataFrame:
        observed["args"] = args
        observed["kwargs"] = kwargs
        return pd.DataFrame([{"aggregation": "sequence"}, {"aggregation": "macro_mean"}])

    monkeypatch.setattr("trustdepth3d.cli.evaluate_pointcloud_directory", fake_evaluate)
    pointcloud_dir = tmp_path / "clouds"
    output = tmp_path / "metrics.csv"
    figures = tmp_path / "figures"
    result = CliRunner().invoke(
        app,
        [
            "evaluate-3d",
            "--split",
            "test",
            "--pointcloud-dir",
            str(pointcloud_dir),
            "--threshold-m",
            "0.05",
            "--output",
            str(output),
            "--figures-root",
            str(figures),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "rows=2 sequence_rows=1 macro_rows=1" in result.stdout
    kwargs = observed["kwargs"]  # type: ignore[assignment]
    assert kwargs["split"] == "test"
    assert kwargs["threshold_m"] == 0.05
    assert kwargs["output_path"] == output
