from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.pipelines.publication import (
    build_publication_context,
    render_email_summary,
    render_final_results,
    render_technical_report,
    verify_publication_consistency,
    write_final_results,
    write_technical_report,
)

METHODS = (
    "raw-confidence",
    "raw-percentile",
    "tta-only",
    "isotonic-raw",
    "proposed-logistic",
)


def _write_publication_inputs(root: Path) -> None:
    metrics = root / "artifacts/metrics"
    metrics.mkdir(parents=True)
    method_rows = []
    for number, method in enumerate(METHODS):
        method_rows.append(
            {
                "split": "test",
                "method": method,
                "aggregation": "macro_mean",
                "AUROC": 0.60 + number / 100,
                "AUPRC": 0.20 + number / 100,
                "AURC": 0.10 - number / 1000,
                "AUSE": 0.06 - number / 1000,
                "ECE": 0.40 - number / 20,
                "Brier": 0.35 - number / 20,
                "pixels": 100,
                "sequences": 3,
            }
        )
    method_rows[-1]["AUROC"] = 0.731466
    method_rows[-1]["ECE"] = 0.080200
    pd.DataFrame(method_rows).to_csv(metrics / "test-methods.csv", index=False)

    point_rows = []
    for number, method in enumerate(("all-points", *METHODS)):
        point_rows.append(
            {
                "split": "test",
                "aggregation": "macro_mean",
                "sequence": "__macro__",
                "method": method,
                "target_coverage": 1.0 if method == "all-points" else 0.8,
                "realized_coverage": 1.0 if method == "all-points" else 0.8,
                "precision": 0.30 + number / 100,
                "recall": 0.60 - number / 100,
                "fscore": 0.40 + number / 100,
                "predicted_points": 1000,
                "reference_points": 900,
                "threshold_m": 0.05,
                "voxel_size_m": 0.02,
            }
        )
    point_rows[-1]["fscore"] = 0.434235
    pd.DataFrame(point_rows).to_csv(metrics / "test-pointclouds.csv", index=False)

    sensitivity_rows = []
    for number in range(1, 7):
        sensitivity_rows.append(
            {
                "experiment": "feature_ablation",
                "split": "test",
                "method": f"ablation-{number}",
                "aggregation": "macro_mean",
                "feature_count": number,
                "AUROC": 0.60 + number / 100,
                "AUSE": 0.06 - number / 1000,
                "ECE": 0.10 - number / 1000,
            }
        )
    pd.DataFrame(sensitivity_rows).to_csv(metrics / "test-sensitivity.csv", index=False)

    runtime_rows = []
    for variant, level, latency, peak in (
        ("base-l3", 3, 30.0, 350.0),
        ("base-l5", 5, 44.0, 440.0),
        ("base-l7", 7, 50.0, 500.0),
        ("tta-v1", 5, 176.0, 502.0),
        ("tta-v1-feature-cpu", 5, 55.0, 0.0),
        ("tta-v1-calibrator-cpu", 5, 9.0, 0.0),
    ):
        for frame in range(50):
            runtime_rows.append(
                {
                    "sequence": "fixed",
                    "frame": f"{frame}.000000000",
                    "variant": variant,
                    "resolution_level": level,
                    "latency_ms": latency,
                    "peak_vram_mb": peak,
                    "cache_hit": False,
                    "status": "ok",
                }
            )
    pd.DataFrame(runtime_rows).to_csv(metrics / "runtime.csv", index=False)
    (metrics / "test-bootstrap.json").write_text(
        json.dumps(
            {
                "baseline": "tta-only",
                "proposed": "proposed-logistic",
                "samples": 2000,
                "seed": 20260727,
                "metrics": {
                    "AUSE": {
                        "mean_difference": 0.000093,
                        "ci95_lower": -0.005655,
                        "ci95_upper": 0.004679,
                    },
                    "ECE": {
                        "mean_difference": -0.300600,
                        "ci95_lower": -0.400953,
                        "ci95_upper": -0.236873,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (metrics / "test-depth-invariance.json").write_text(
        json.dumps(
            {
                "exact_equal": True,
                "coverage": 1.0,
                "base": {
                    "__global__": {
                        "abs_rel": 0.125357,
                        "rmse_m": 0.699272,
                        "delta1": 0.867178,
                        "frames": 275,
                        "valid_pixels": 62951062,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def test_publication_context_selects_fixed_rows_without_averaging(tmp_path: Path) -> None:
    _write_publication_inputs(tmp_path)

    context = build_publication_context(tmp_path)

    assert context["methods"]["proposed-logistic"]["AUROC"] == pytest.approx(0.731466)
    assert context["methods"]["proposed-logistic"]["ECE"] == pytest.approx(0.080200)
    assert context["pointcloud"]["proposed-logistic"]["fscore"] == pytest.approx(0.434235)
    assert context["runtime"]["base-l5"]["mean_latency_ms"] == pytest.approx(44.0)
    assert context["depth"]["frames"] == 275


def test_publication_context_rejects_missing_canonical_input(tmp_path: Path) -> None:
    _write_publication_inputs(tmp_path)
    (tmp_path / "artifacts/metrics/test-bootstrap.json").unlink()

    with pytest.raises(ValueError, match="test-bootstrap.json"):
        build_publication_context(tmp_path)


def test_final_results_exposes_machine_source_for_each_table(tmp_path: Path) -> None:
    _write_publication_inputs(tmp_path)

    rendered = render_final_results(build_publication_context(tmp_path))

    assert "0.731466" in rendered
    assert "0.434235" in rendered
    assert "Source: `artifacts/metrics/test-methods.csv`" in rendered
    assert "Source: `artifacts/metrics/test-pointclouds.csv`" in rendered
    assert "Source: `artifacts/metrics/runtime.csv`" in rendered
    assert "AUSE difference CI crosses zero" in rendered

    output = tmp_path / "artifacts/reports/final-results.md"
    write_final_results(tmp_path, output)
    assert output.read_text(encoding="utf-8") == rendered


def test_publish_results_cli_writes_the_validated_markdown(tmp_path: Path) -> None:
    _write_publication_inputs(tmp_path)
    output = tmp_path / "publication/final.md"
    report_output = tmp_path / "publication/report.md"

    result = CliRunner().invoke(
        app,
        [
            "publish-results",
            "--root",
            str(tmp_path),
            "--output",
            str(output),
            "--report-output",
            str(report_output),
        ],
    )

    assert result.exit_code == 0
    assert output.is_file()
    assert report_output.is_file()
    assert "## Limitations and Conclusion" in report_output.read_text(encoding="utf-8")
    assert "published final results" in result.stdout.lower()


def test_technical_report_injects_results_and_has_five_body_sections(tmp_path: Path) -> None:
    _write_publication_inputs(tmp_path)

    report = render_technical_report(build_publication_context(tmp_path))

    assert "AUROC of `0.731466`" in report
    assert "ECE of `0.080200`" in report
    assert "F-score of `0.434235`" in report
    assert report.count("\n## ") == 6
    for heading in (
        "## Introduction",
        "## Related Context",
        "## Method",
        "## Experiments",
        "## Limitations and Conclusion",
    ):
        assert heading in report
    assert "artifacts/metrics/test-methods.csv" in report
    assert "state of the art" not in report.lower()


def test_demo_script_preflight_reports_exact_media_contract() -> None:
    result = subprocess.run(
        ["bash", "scripts/make_demo_video.sh", "--check"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert "duration_s=75" in result.stdout
    assert "resolution=1920x1080" in result.stdout
    assert "fps=30" in result.stdout
    assert "codec=h264" in result.stdout
    assert "segments=6" in result.stdout


def test_generated_demo_text_cards_keep_safe_horizontal_margins() -> None:
    capture = cv2.VideoCapture("artifacts/reports/trustdepth3d-demo.mp4")
    assert capture.isOpened()
    try:
        for second in (61, 71):
            capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = capture.read()
            assert ok
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            boundary = np.concatenate((gray[:, :40].ravel(), gray[:, -40:].ravel()))
            assert int(np.count_nonzero(boundary > 180)) == 0
    finally:
        capture.release()


def test_publication_consistency_rejects_a_readme_metric_drift(tmp_path: Path) -> None:
    _write_publication_inputs(tmp_path)
    write_final_results(tmp_path, tmp_path / "artifacts/reports/final-results.md")
    write_technical_report(tmp_path, tmp_path / "docs/report/trustdepth3d_report.md")
    report = (tmp_path / "docs/report/trustdepth3d_report.md").read_text(encoding="utf-8")
    contribution = (
        "TrustDepth-3D converts UniDepthV2's image-relative confidence into cross-frame "
        "bad-depth probabilities and uses them to reject unreliable 3D points without "
        "retraining the foundation model."
    )
    readme = tmp_path / "README.md"
    readme.write_text(contribution + "\n" + report, encoding="utf-8")

    verified = verify_publication_consistency(tmp_path)
    assert verified["documents"] == 3

    readme.write_text(
        readme.read_text(encoding="utf-8").replace("0.731466", "0.999999"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="README metric mismatch"):
        verify_publication_consistency(tmp_path)


def test_email_summary_is_120_to_160_words_and_injects_frozen_evidence(
    tmp_path: Path,
) -> None:
    _write_publication_inputs(tmp_path)

    summary = render_email_summary(build_publication_context(tmp_path))
    body = summary.split("\n\n", maxsplit=1)[1]

    assert 120 <= len(body.split()) <= 160
    assert "0.731466" in body
    assert "0.080200" in body
    assert "0.434235" in body
    assert "TTA-only" in body
    assert "state of the art" not in body.lower()
