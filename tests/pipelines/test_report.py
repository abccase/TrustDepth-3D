from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.pipelines.report import (
    RUNTIME_COLUMNS,
    benchmark_runtime,
    compute_frame_ause_table,
    render_failure_case_panel,
    select_failure_cases,
    summarize_runtime,
    validate_main_report_inputs,
    write_engineering_report,
)
from trustdepth3d.types import DepthPrediction


class FakeAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[int, bool]] = []

    def predict(
        self,
        rgb_uint8: np.ndarray,
        intrinsics: np.ndarray,
        resolution_level: int,
        horizontal_flip: bool = False,
    ) -> DepthPrediction:
        self.calls.append((resolution_level, horizontal_flip))
        height, width = rgb_uint8.shape[:2]
        return DepthPrediction(
            depth_m=np.ones((height, width), dtype=np.float32),
            raw_confidence=np.full((height, width), 0.5, dtype=np.float32),
            points_camera_m=np.ones((height, width, 3), dtype=np.float32),
            intrinsics=intrinsics.astype(np.float32),
            latency_ms=float(len(self.calls)),
            peak_vram_mb=100.0 + len(self.calls),
        )


def _runtime_rows(tmp_path: Path, count: int = 55) -> list[dict[str, object]]:
    rows = []
    for number in range(count):
        path = tmp_path / f"{number:03d}.npy"
        np.save(path, np.full((3, 4, 3), number, dtype=np.uint8))
        rows.append(
            {
                "sequence": "fixed-sequence",
                "timestamp_s": 1000.0 + number,
                "rgb_path": str(path),
                "intrinsics": [[2.0, 0.0, 1.5], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]],
            }
        )
    return rows


def test_runtime_benchmark_excludes_five_warmups_and_records_fixed_50(
    tmp_path: Path,
) -> None:
    adapter = FakeAdapter()

    table = benchmark_runtime(
        _runtime_rows(tmp_path),
        adapter_factory=lambda: adapter,
        rgb_loader=lambda path: np.load(path, allow_pickle=False),
        variant="base-l3",
        resolution_level=3,
    )

    assert tuple(table.columns) == RUNTIME_COLUMNS
    assert len(table) == 50
    assert adapter.calls == [(3, False)] * 55
    assert table["frame"].tolist() == [f"{1000.0 + i:.9f}" for i in range(5, 55)]
    assert table["latency_ms"].tolist() == [float(i) for i in range(6, 56)]
    assert not table["cache_hit"].any()
    assert set(table["status"]) == {"ok"}


def test_tta_runtime_separates_four_inferences_from_cpu_feature_and_calibrator(
    tmp_path: Path,
) -> None:
    adapter = FakeAdapter()

    class Scorer:
        def predict_bad_probability(self, table: pd.DataFrame) -> np.ndarray:
            assert list(table.columns[:6]) == [
                "raw_risk",
                "raw_percentile",
                "tta_log_std",
                "rgb_grad",
                "depth_log_grad",
                "log_depth",
            ]
            return np.full(len(table), 0.25, dtype=np.float64)

    table = benchmark_runtime(
        _runtime_rows(tmp_path),
        adapter_factory=lambda: adapter,
        rgb_loader=lambda path: np.load(path, allow_pickle=False),
        variant="tta-v1",
        resolution_level=5,
        proposed_scorer=Scorer(),
    )

    assert len(adapter.calls) == 55 * 4
    assert table.groupby("variant").size().to_dict() == {
        "tta-v1": 50,
        "tta-v1-calibrator-cpu": 50,
        "tta-v1-feature-cpu": 50,
    }
    first = table.query("variant == 'tta-v1'").iloc[0]
    assert first["latency_ms"] == pytest.approx(sum((21.0, 22.0, 23.0, 24.0)))


def test_runtime_summary_requires_identical_frames_and_reports_serial_fps() -> None:
    rows = []
    for variant, level, scale in (
        ("base-l3", 3, 1.0),
        ("base-l5", 5, 2.0),
        ("base-l7", 7, 3.0),
        ("tta-v1", 5, 8.0),
    ):
        for frame in range(50):
            rows.append(
                {
                    "sequence": "s",
                    "frame": str(frame),
                    "variant": variant,
                    "resolution_level": level,
                    "latency_ms": scale * (frame + 1),
                    "peak_vram_mb": 123.0,
                    "cache_hit": False,
                    "status": "ok",
                }
            )
    table = pd.DataFrame(rows, columns=RUNTIME_COLUMNS)

    summary = summarize_runtime(table)

    assert set(summary["variant"]) == {"base-l3", "base-l5", "base-l7", "tta-v1"}
    base = summary.loc[summary["variant"] == "base-l3"].iloc[0]
    assert base["mean_latency_ms"] == pytest.approx(25.5)
    assert base["p50_latency_ms"] == pytest.approx(25.5)
    assert base["serial_fps"] == pytest.approx(1000.0 / table.query("variant == 'base-l3'")["latency_ms"].sum() * 50)

    broken = table.copy()
    broken.loc[broken.index[-1], "frame"] = "different"
    with pytest.raises(ValueError, match="same fixed 50 frames"):
        summarize_runtime(broken)


def test_combine_runtime_preserves_large_timestamp_frame_strings(tmp_path: Path) -> None:
    frames = ["1341847983.302700996", *[f"20000000{i:02d}.123456789" for i in range(49)]]
    paths = []
    for variant, level in (
        ("base-l3", 3),
        ("base-l5", 5),
        ("base-l7", 7),
        ("tta-v1", 5),
    ):
        path = tmp_path / f"{variant}.csv"
        pd.DataFrame(
            [
                {
                    "sequence": "fixed",
                    "frame": frame,
                    "variant": variant,
                    "resolution_level": level,
                    "latency_ms": 10.0,
                    "peak_vram_mb": 20.0,
                    "cache_hit": False,
                    "status": "ok",
                }
                for frame in frames
            ],
            columns=RUNTIME_COLUMNS,
        ).to_csv(path, index=False)
        paths.append(path)
    output = tmp_path / "runtime.csv"

    result = CliRunner().invoke(
        app,
        ["combine-runtime", *[str(path) for path in paths], "--output", str(output)],
    )

    assert result.exit_code == 0, result.output
    combined = pd.read_csv(output, dtype={"frame": "string"})
    assert combined.loc[0, "frame"] == "1341847983.302700996"
    for variant in ("base-l3", "base-l5", "base-l7", "tta-v1"):
        assert combined.loc[combined["variant"] == variant, "frame"].tolist() == frames


def test_failure_selection_keeps_best_near_and_worst_without_visual_cherry_pick() -> None:
    table = pd.DataFrame(
        {
            "sequence": ["s"] * 12,
            "frame": [str(i) for i in range(12)],
            "raw_ause": np.full(12, 0.1),
            "proposed_ause": np.array(
                [0.01, 0.02, 0.03, 0.095, 0.099, 0.101, 0.105, 0.17, 0.18, 0.19, 0.20, 0.21]
            ),
        }
    )

    selected = select_failure_cases(table)

    assert selected["category"].tolist().count("improvement") == 3
    assert selected["category"].tolist().count("near_tie") == 2
    assert selected["category"].tolist().count("regression") == 3
    assert set(selected.query("category == 'improvement'")["frame"]) == {"0", "1", "2"}
    assert set(selected.query("category == 'near_tie'")["frame"]) == {"4", "5"}
    assert set(selected.query("category == 'regression'")["frame"]) == {"9", "10", "11"}
    assert selected["delta_ause"].is_monotonic_increasing


def test_frame_ause_uses_strict_identity_and_frozen_scores() -> None:
    feature = pd.DataFrame(
        {
            "sequence": ["a"] * 4 + ["b"] * 4,
            "split": ["test"] * 8,
            "timestamp_s": [1.0] * 4 + [2.0] * 4,
            "pixel_y": [0, 0, 1, 1] * 2,
            "pixel_x": [0, 1, 0, 1] * 2,
            "raw_risk": [0.4, 0.3, 0.2, 0.1, 0.1, 0.2, 0.3, 0.4],
            "proposed": [0.1, 0.2, 0.3, 0.4, 0.4, 0.3, 0.2, 0.1],
        }
    )
    errors = feature.loc[
        :, ["sequence", "split", "timestamp_s", "pixel_y", "pixel_x"]
    ].copy()
    errors["abs_log_error"] = [0.1, 0.2, 0.3, 0.4] * 2

    class Proposed:
        def predict_bad_probability(self, table: pd.DataFrame) -> np.ndarray:
            return table["proposed"].to_numpy(dtype=np.float64)

    result = compute_frame_ause_table(feature, errors, Proposed())

    assert len(result) == 2
    assert tuple(result.columns) == (
        "sequence",
        "frame",
        "pixels",
        "raw_ause",
        "proposed_ause",
        "delta_ause",
    )
    assert result.loc[result["sequence"] == "a", "proposed_ause"].item() == pytest.approx(0.0)
    assert result.loc[result["sequence"] == "b", "raw_ause"].item() == pytest.approx(0.0)
    misaligned = errors.copy()
    misaligned.loc[0, "pixel_x"] = 9
    with pytest.raises(ValueError, match="identity"):
        compute_frame_ause_table(feature, misaligned, Proposed())


def test_report_preflight_lists_every_missing_main_metric(tmp_path: Path) -> None:
    required = {
        "2D metrics": tmp_path / "test-methods.csv",
        "3D metrics": tmp_path / "test-pointclouds.csv",
        "sensitivity": tmp_path / "test-sensitivity.csv",
        "runtime": tmp_path / "runtime.csv",
    }
    required["2D metrics"].write_text("header\n", encoding="utf-8")

    with pytest.raises(ValueError) as captured:
        validate_main_report_inputs(required)

    message = str(captured.value)
    assert str(required["3D metrics"]) in message
    assert str(required["sensitivity"]) in message
    assert str(required["runtime"]) in message
    assert str(required["2D metrics"]) not in message


def test_report_cli_lists_all_missing_main_metrics(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "report",
            "--metrics-2d",
            str(tmp_path / "two.csv"),
            "--metrics-3d",
            str(tmp_path / "three.csv"),
            "--sensitivity",
            str(tmp_path / "sensitivity.csv"),
            "--runtime",
            str(tmp_path / "runtime.csv"),
            "--output",
            str(tmp_path / "report.md"),
        ],
    )

    assert result.exit_code == 1
    for name in ("two.csv", "three.csv", "sensitivity.csv", "runtime.csv"):
        assert name in result.stdout


def test_engineering_report_includes_ranked_worst_cases_and_runtime_overhead(
    tmp_path: Path,
) -> None:
    runtime_rows = []
    for variant, level, latency in (
        ("base-l3", 3, 8.0),
        ("base-l5", 5, 10.0),
        ("base-l7", 7, 12.0),
        ("tta-v1", 5, 40.0),
        ("tta-v1-feature-cpu", 5, 2.0),
        ("tta-v1-calibrator-cpu", 5, 1.0),
    ):
        for frame in range(50):
            runtime_rows.append(
                {
                    "sequence": "fixed",
                    "frame": f"1000.{frame:09d}",
                    "variant": variant,
                    "resolution_level": level,
                    "latency_ms": latency,
                    "peak_vram_mb": 100.0,
                    "cache_hit": False,
                    "status": "ok",
                }
            )
    runtime_path = tmp_path / "runtime.csv"
    pd.DataFrame(runtime_rows, columns=RUNTIME_COLUMNS).to_csv(runtime_path, index=False)
    failure_path = tmp_path / "failure-cases.csv"
    pd.DataFrame(
        [
            {
                "category": category,
                "sequence": "sequence-a",
                "frame": f"frame-{number}",
                "delta_ause": delta,
                "diagnostic_labels": label,
                "panel_path": str(tmp_path / f"panels/{number}.png"),
            }
            for number, (category, delta, label) in enumerate(
                [
                    ("improvement", -0.3, "motion blur; depth boundary"),
                    ("improvement", -0.2, "motion blur"),
                    ("improvement", -0.1, "depth boundary"),
                    ("near_tie", -0.001, "depth boundary"),
                    ("near_tie", 0.001, "textureless"),
                    ("regression", 0.1, "TTA pseudo-consistency"),
                    ("regression", 0.2, "textureless; TTA pseudo-consistency"),
                    ("regression", 0.3, "TTA pseudo-consistency"),
                ]
            )
        ]
    ).to_csv(failure_path, index=False)
    required = {"runtime": runtime_path, "failure cases": failure_path}
    for name in ("2D metrics", "3D metrics", "sensitivity"):
        path = tmp_path / f"{name}.csv"
        path.write_text("header\n", encoding="utf-8")
        required[name] = path
    output = tmp_path / "engineering.md"

    write_engineering_report(required, output)

    report = output.read_text(encoding="utf-8")
    assert "inference-only overhead is `4.000×`" in report
    assert "end-to-end overhead is `4.300×`" in report
    assert "frame-7" in report
    assert "regression" in report
    assert "TTA pseudo-consistency" in report
    assert "[7.png](panels/7.png)" in report
    assert "Quantitative evaluation is limited to indoor TUM" in report


def test_failure_panel_has_exact_eight_views(tmp_path: Path) -> None:
    height, width = 8, 10
    arrays = {
        "rgb": np.zeros((height, width, 3), dtype=np.uint8),
        "gt_depth": np.full((height, width), 2.0, dtype=np.float32),
        "pred_depth": np.full((height, width), 2.2, dtype=np.float32),
        "raw_risk": np.linspace(0, 1, height * width, dtype=np.float32).reshape(height, width),
        "tta_std": np.full((height, width), 0.1, dtype=np.float32),
        "p_bad": np.full((height, width), 0.2, dtype=np.float32),
        "abs_log_error": np.full((height, width), 0.095, dtype=np.float32),
        "reliable_mask": np.ones((height, width), dtype=np.bool_),
    }
    output = tmp_path / "panel.png"

    saved = render_failure_case_panel(arrays, output, title="fixed ranked frame")

    assert saved == output
    assert output.is_file() and output.stat().st_size > 0
    missing = dict(arrays)
    missing.pop("p_bad")
    with pytest.raises(ValueError, match="p_bad"):
        render_failure_case_panel(missing, tmp_path / "missing.png", title="bad")
