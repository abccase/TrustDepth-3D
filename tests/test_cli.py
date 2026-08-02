import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from trustdepth3d.cli import app
from trustdepth3d.metrics import detection, selective
from trustdepth3d.metrics.detection import audit_detection_index
from trustdepth3d.metrics.selective import audit_confidence_index
from trustdepth3d.pipelines.infer import build_cache_key, run_index_inference
from trustdepth3d.types import DepthPrediction


def test_cli_help_exits_zero() -> None:
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "TrustDepth-3D" in result.stdout


def test_doctor_fails_when_cuda_is_unavailable(monkeypatch) -> None:
    torch = types.ModuleType("torch")
    torch.__version__ = "test"
    torch.version = types.SimpleNamespace(cuda="test")
    torch.cuda = types.SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    result = CliRunner().invoke(app, ["doctor", "--config", "configs/base.yaml"])

    assert result.exit_code != 0
    assert "CUDA unavailable" in result.stdout


def test_doctor_rejects_python_other_than_3_11(monkeypatch) -> None:
    torch = types.ModuleType("torch")
    torch.__version__ = "test"
    torch.version = types.SimpleNamespace(cuda="test")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr("trustdepth3d.cli.platform.python_version", lambda: "3.12.0")

    result = CliRunner().invoke(app, ["doctor", "--config", "configs/base.yaml"])

    assert result.exit_code != 0
    assert "Python 3.11 required" in result.stdout


def test_infer_one_writes_normalized_prediction_artifacts(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "image.png"
    from PIL import Image

    Image.fromarray(np.zeros((2, 3, 3), dtype=np.uint8)).save(image_path)
    intrinsics_path = tmp_path / "intrinsics.npy"
    np.save(intrinsics_path, np.eye(3, dtype=np.float32))
    output_dir = tmp_path / "smoke"
    adapter_init: dict[str, object] = {}

    class FakeAdapter:
        def __init__(self, **kwargs: object) -> None:
            adapter_init.update(kwargs)

        def predict(
            self,
            rgb_uint8: np.ndarray,
            intrinsics: np.ndarray,
            resolution_level: int,
        ) -> DepthPrediction:
            assert rgb_uint8.shape == (2, 3, 3)
            assert resolution_level == 5
            return DepthPrediction(
                depth_m=np.ones((2, 3), dtype=np.float32),
                raw_confidence=np.zeros((2, 3), dtype=np.float32),
                points_camera_m=np.zeros((2, 3, 3), dtype=np.float32),
                intrinsics=intrinsics.astype(np.float32),
                latency_ms=12.5,
                peak_vram_mb=64.0,
            )

    monkeypatch.setattr("trustdepth3d.cli.UniDepthAdapter", FakeAdapter)
    result = CliRunner().invoke(
        app,
        [
            "infer-one",
            "--image",
            str(image_path),
            "--intrinsics",
            str(intrinsics_path),
            "--output",
            str(output_dir),
            "--resolution-level",
            "5",
        ],
    )

    assert result.exit_code == 0, result.output
    assert adapter_init == {
        "repo_id": "lpiccinelli/unidepth-v2-vits14",
        "device": "cuda",
        "dtype": "float16",
    }
    for name in ("depth.npy", "raw_confidence.npy", "points.npy", "intrinsics.npy", "meta.json"):
        assert (output_dir / name).is_file()
    meta = json.loads((output_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta == {
        "depth_shape": [2, 3],
        "depth_dtype": "float32",
        "raw_confidence_shape": [2, 3],
        "raw_confidence_dtype": "float32",
        "points_shape": [2, 3, 3],
        "points_dtype": "float32",
        "intrinsics_shape": [3, 3],
        "intrinsics_dtype": "float32",
        "latency_ms": 12.5,
        "peak_vram_mb": 64.0,
    }


def test_infer_base_cli_reports_cache_summary_without_network(tmp_path: Path, monkeypatch) -> None:
    """Removing the base command or its success summary must fail this offline CLI boundary test."""
    image_path = tmp_path / "rgb.png"
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image_path)
    depth_path = tmp_path / "depth.png"
    Image.fromarray(np.full((2, 2), 5000, dtype=np.uint16)).save(depth_path)
    index_path = tmp_path / "debug-sampled.jsonl"
    index_path.write_text(
        json.dumps(
            {
                "rgb_path": str(image_path), "depth_path": str(depth_path), "intrinsics": np.eye(3).tolist(), "pose_t_xyz_q_xyzw": np.zeros(7).tolist(),
                "sequence": "fixture", "split": "debug", "timestamp_s": 1.0,
            }
        ) + "\n",
        encoding="utf-8",
    )
    sha_path = tmp_path / "unidepth-commit.txt"
    sha_path.write_text("frozen\n", encoding="utf-8")

    class FakeAdapter:
        def __init__(self, **_: object) -> None: pass
        def predict(self, *_: object) -> DepthPrediction:
            return DepthPrediction(np.ones((2, 2), dtype=np.float32), np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2, 3), dtype=np.float32), np.eye(3, dtype=np.float32), 1.0, 2.0)

    monkeypatch.setattr("trustdepth3d.cli.UniDepthAdapter", FakeAdapter)
    result = CliRunner().invoke(app, ["infer", "--split", "debug", "--variant", "base", "--index", str(index_path), "--cache-root", str(tmp_path / "cache"), "--failure-jsonl", str(tmp_path / "failures.jsonl"), "--upstream-sha-file", str(sha_path)])

    assert result.exit_code == 0, result.output
    assert "total=1 succeeded=1 reused=0 failed=0 success_rate=1.000" in result.stdout


def test_infer_flip_l5_limit_runs_only_requested_rows(tmp_path: Path, monkeypatch) -> None:
    rows = []
    for number in range(2):
        image_path = tmp_path / f"rgb-{number}.png"
        depth_path = tmp_path / f"depth-{number}.png"
        Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image_path)
        Image.fromarray(np.full((2, 2), 5000, dtype=np.uint16)).save(depth_path)
        rows.append(
            {
                "rgb_path": str(image_path),
                "depth_path": str(depth_path),
                "intrinsics": np.eye(3).tolist(),
                "pose_t_xyz_q_xyzw": np.zeros(7).tolist(),
                "sequence": "fixture",
                "split": "debug",
                "timestamp_s": float(number),
            }
        )
    index_path = tmp_path / "debug-sampled.jsonl"
    index_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    sha_path = tmp_path / "unidepth-commit.txt"
    sha_path.write_text("frozen\n", encoding="utf-8")
    calls: list[bool] = []

    class FakeAdapter:
        def __init__(self, **_: object) -> None:
            pass

        def predict(
            self,
            _rgb: np.ndarray,
            _intrinsics: np.ndarray,
            _resolution_level: int,
            *,
            horizontal_flip: bool = False,
        ) -> DepthPrediction:
            calls.append(horizontal_flip)
            return DepthPrediction(
                np.ones((2, 2), dtype=np.float32),
                np.zeros((2, 2), dtype=np.float32),
                np.zeros((2, 2, 3), dtype=np.float32),
                np.eye(3, dtype=np.float32),
                1.0,
                2.0,
            )

    monkeypatch.setattr("trustdepth3d.cli.UniDepthAdapter", FakeAdapter)
    result = CliRunner().invoke(
        app,
        [
            "infer",
            "--split",
            "debug",
            "--variant",
            "flip-l5",
            "--limit",
            "1",
            "--index",
            str(index_path),
            "--cache-root",
            str(tmp_path / "cache"),
            "--upstream-sha-file",
            str(sha_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "total=1 succeeded=1" in result.stdout
    assert calls == [True]


def test_infer_tta_v1_reports_frozen_per_variant_latencies(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "rgb.png"
    depth_path = tmp_path / "depth.png"
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(image_path)
    Image.fromarray(np.full((2, 2), 5000, dtype=np.uint16)).save(depth_path)
    row = {
        "rgb_path": str(image_path),
        "depth_path": str(depth_path),
        "intrinsics": np.eye(3).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7).tolist(),
        "sequence": "fixture",
        "split": "debug",
        "timestamp_s": 1.0,
    }
    index_path = tmp_path / "debug-sampled.jsonl"
    index_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    sha_path = tmp_path / "unidepth-commit.txt"
    sha_path.write_text("frozen\n", encoding="utf-8")
    calls: list[tuple[int, bool]] = []

    class FakeAdapter:
        def __init__(self, **_: object) -> None:
            pass

        def predict(
            self,
            _rgb: np.ndarray,
            intrinsics: np.ndarray,
            resolution_level: int,
            *,
            horizontal_flip: bool = False,
        ) -> DepthPrediction:
            calls.append((resolution_level, horizontal_flip))
            latency = float(len(calls))
            return DepthPrediction(
                np.ones((2, 2), dtype=np.float32),
                np.zeros((2, 2), dtype=np.float32),
                np.zeros((2, 2, 3), dtype=np.float32),
                intrinsics.astype(np.float32),
                latency,
                2.0,
            )

    monkeypatch.setattr("trustdepth3d.cli.UniDepthAdapter", FakeAdapter)
    result = CliRunner().invoke(
        app,
        [
            "infer",
            "--split",
            "debug",
            "--variant",
            "tta-v1",
            "--index",
            str(index_path),
            "--cache-root",
            str(tmp_path / "cache"),
            "--upstream-sha-file",
            str(sha_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == [(5, False), (5, True), (3, False), (7, False)]
    assert (
        "variant_mean_latency_ms=base_l5:1.000,flip_l5:2.000,"
        "low_l3:3.000,high_l7:4.000" in result.stdout
    )


def test_build_table_all_routes_to_feature_builder(tmp_path: Path, monkeypatch) -> None:
    sha_path = tmp_path / "unidepth.txt"
    sha_path.write_text("frozen\n", encoding="utf-8")
    direction_path = tmp_path / "direction.json"
    direction_path.write_text("{}\n", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_build(*args: object, **kwargs: object) -> SimpleNamespace:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return SimpleNamespace(frames=2, rows=20_000, sequences=2, direction_multiplier=1)

    monkeypatch.setattr("trustdepth3d.cli.build_feature_table_from_cache", fake_build)
    result = CliRunner().invoke(
        app,
        [
            "build-table",
            "--split",
            "train",
            "--features",
            "all",
            "--direction",
            str(direction_path),
            "--output",
            str(tmp_path / "features.parquet"),
            "--upstream-sha-file",
            str(sha_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "frames=2 rows=20000 sequences=2" in result.stdout
    assert captured["kwargs"]["split"] == "train"  # type: ignore[index]


def test_cache_summary_tta_v1_routes_to_strict_tta_scanner(tmp_path: Path, monkeypatch) -> None:
    sha_path = tmp_path / "unidepth.txt"
    sha_path.write_text("frozen\n", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_summary(*args: object) -> SimpleNamespace:
        captured["args"] = args
        return SimpleNamespace(
            payload={
                "global": {
                    "total": 828,
                    "complete": 828,
                    "missing": 0,
                    "invalid": 0,
                    "success_rate": 1.0,
                    "cache_bytes": 123,
                }
            },
            exit_code=0,
        )

    monkeypatch.setattr("trustdepth3d.cli.summarize_tta_cache", fake_summary)
    result = CliRunner().invoke(
        app,
        [
            "cache-summary",
            "--splits",
            "train,validation",
            "--variant",
            "tta-v1",
            "--output",
            str(tmp_path / "summary.json"),
            "--upstream-sha-file",
            str(sha_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "total=828 complete=828 missing=0 invalid=0" in result.stdout
    assert captured["args"][4] == "float16"  # type: ignore[index]


def test_infer_cli_rejects_empty_index_before_adapter_construction(tmp_path: Path, monkeypatch) -> None:
    """An empty index must return nonzero and never construct a real-model adapter."""
    index_path = tmp_path / "debug-sampled.jsonl"
    index_path.write_text("", encoding="utf-8")
    sha_path = tmp_path / "unidepth-commit.txt"
    sha_path.write_text("frozen\n", encoding="utf-8")

    class FailingAdapter:
        def __init__(self, **_: object) -> None:
            raise AssertionError("adapter must not be constructed")

    monkeypatch.setattr("trustdepth3d.cli.UniDepthAdapter", FailingAdapter)
    result = CliRunner().invoke(app, ["infer", "--split", "debug", "--variant", "base", "--index", str(index_path), "--upstream-sha-file", str(sha_path)])

    assert result.exit_code == 1
    assert "sampled index is empty" in result.stdout


def test_audit_labels_cli_is_offline_and_reports_frozen_label_summary(tmp_path: Path, monkeypatch) -> None:
    """The label audit must only load cache fixtures and must expose its frozen threshold summary."""
    rows = []
    for number in range(3):
        rgb_path = tmp_path / f"rgb-{number}.png"
        depth_path = tmp_path / f"depth-{number}.png"
        Image.fromarray(np.full((2, 2, 3), number, dtype=np.uint8)).save(rgb_path)
        Image.fromarray(np.array([[5000, 5000], [0, 45000]], dtype=np.uint16)).save(depth_path)
        rows.append({
            "rgb_path": str(rgb_path), "depth_path": str(depth_path), "intrinsics": np.eye(3).tolist(),
            "pose_t_xyz_q_xyzw": np.zeros(7).tolist(), "sequence": "fixture", "split": "debug", "timestamp_s": float(number),
        })
    index_path = tmp_path / "debug-sampled.jsonl"
    index_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    sha_path = tmp_path / "unidepth-commit.txt"
    sha_path.write_text("fixture-sha\n", encoding="utf-8")

    class FixtureAdapter:
        def predict(self, *_: object) -> DepthPrediction:
            return DepthPrediction(np.full((2, 2), 1.3, dtype=np.float32), np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2, 3), dtype=np.float32), np.eye(3, dtype=np.float32), 1.0, 2.0)

    run_index_inference(rows, tmp_path / "cache", "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16", FixtureAdapter)
    monkeypatch.setattr("trustdepth3d.cli.UniDepthAdapter", lambda **_: (_ for _ in ()).throw(AssertionError("no model")))
    result = CliRunner().invoke(app, ["audit-labels", "--split", "debug", "--index", str(index_path), "--cache-root", str(tmp_path / "cache"), "--upstream-sha-file", str(sha_path), "--output", str(tmp_path / "audit.json"), "--figures-root", str(tmp_path / "figures")])

    assert result.exit_code == 0, result.output
    assert "total=3 succeeded=3 failed=0 valid_pixels=6 bad_pixels=6 bad_fraction=1.000" in result.stdout
    assert "threshold=0.22314355131420976" in result.stdout
    assert len(list((tmp_path / "figures").glob("*-labels.png"))) == 3


def test_audit_labels_cli_reports_zero_valid_pixels_without_formatting_error(tmp_path: Path) -> None:
    """A zero global denominator must retain the nonzero audit exit and an intelligible summary."""
    rgb_path = tmp_path / "rgb.png"
    depth_path = tmp_path / "depth.png"
    Image.fromarray(np.zeros((2, 2, 3), dtype=np.uint8)).save(rgb_path)
    Image.fromarray(np.zeros((2, 2), dtype=np.uint16)).save(depth_path)
    row = {
        "rgb_path": str(rgb_path), "depth_path": str(depth_path), "intrinsics": np.eye(3).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7).tolist(), "sequence": "fixture", "split": "debug", "timestamp_s": 1.0,
    }
    index_path = tmp_path / "debug-sampled.jsonl"
    index_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    sha_path = tmp_path / "unidepth-commit.txt"
    sha_path.write_text("fixture-sha\n", encoding="utf-8")

    class FixtureAdapter:
        def predict(self, *_: object) -> DepthPrediction:
            return DepthPrediction(np.ones((2, 2), dtype=np.float32), np.zeros((2, 2), dtype=np.float32), np.zeros((2, 2, 3), dtype=np.float32), np.eye(3, dtype=np.float32), 1.0, 2.0)

    run_index_inference([row], tmp_path / "cache", "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16", FixtureAdapter)
    result = CliRunner().invoke(app, ["audit-labels", "--split", "debug", "--index", str(index_path), "--cache-root", str(tmp_path / "cache"), "--upstream-sha-file", str(sha_path), "--output", str(tmp_path / "audit.json"), "--figures-root", str(tmp_path / "figures")])

    assert result.exit_code == 1
    assert "valid_pixels=0 bad_pixels=0 bad_fraction=n/a" in result.stdout


def _write_detection_audit_fixture(
    tmp_path: Path, *, zero_valid: bool = False, single_class: bool = False
) -> tuple[list[dict[str, object]], Path, Path, Path]:
    rows: list[dict[str, object]] = []
    for number in range(3):
        rgb_path = tmp_path / f"detection-rgb-{number}.png"
        depth_path = tmp_path / f"detection-depth-{number}.png"
        Image.fromarray(np.full((2, 2, 3), number, dtype=np.uint8)).save(rgb_path)
        depth = np.zeros((2, 2), dtype=np.uint16) if zero_valid else np.full((2, 2), 5000, dtype=np.uint16)
        Image.fromarray(depth).save(depth_path)
        rows.append({
            "rgb_path": str(rgb_path), "depth_path": str(depth_path), "intrinsics": np.eye(3).tolist(),
            "pose_t_xyz_q_xyzw": np.zeros(7).tolist(), "sequence": "fixture", "split": "debug", "timestamp_s": float(number),
        })
    index_path = tmp_path / "debug-sampled.jsonl"
    index_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    sha_path = tmp_path / "unidepth-commit.txt"
    sha_path.write_text("fixture-sha\n", encoding="utf-8")

    class FixtureAdapter:
        def predict(self, *_: object) -> DepthPrediction:
            predicted = (
                np.ones((2, 2), dtype=np.float32)
                if single_class
                else np.array([[1.0, 1.3], [1.0, 1.3]], dtype=np.float32)
            )
            return DepthPrediction(
                predicted,
                np.array([[0.1, 0.9], [0.2, 0.8]], dtype=np.float32),
                np.zeros((2, 2, 3), dtype=np.float32),
                np.eye(3, dtype=np.float32),
                1.0,
                2.0,
            )

    cache_root = tmp_path / "cache"
    run_index_inference(rows, cache_root, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16", FixtureAdapter)
    return rows, index_path, sha_path, cache_root


def test_audit_detection_cli_is_offline_unoriented_and_writes_debug_only_diagnostics(
    tmp_path: Path, monkeypatch
) -> None:
    """Day 9 evaluates raw delivery ordering only; it cannot load a model or infer direction."""
    rows, index_path, sha_path, cache_root = _write_detection_audit_fixture(tmp_path)
    before_cache = {path.relative_to(cache_root): path.read_bytes() for path in cache_root.rglob("*") if path.is_file()}
    output = tmp_path / "detection.json"
    figure = tmp_path / "debug-only.png"

    monkeypatch.setattr(
        "trustdepth3d.cli.UniDepthAdapter",
        lambda **_: (_ for _ in ()).throw(AssertionError("audit must not construct a model")),
    )
    result = CliRunner().invoke(app, [
        "audit-detection", "--split", "debug", "--index", str(index_path), "--cache-root", str(cache_root),
        "--upstream-sha-file", str(sha_path), "--output", str(output), "--figure", str(figure),
    ])

    assert result.exit_code == 0, result.output
    assert "total=3 succeeded=3 failed=0 raw_mean_auroc=1.000 raw_mean_auprc=1.000" in result.stdout
    assert "percentile_mean_auroc=1.000 percentile_mean_auprc=1.000" in result.stdout
    assert f"output={output}" in result.stdout
    assert f"figure={figure}" in result.stdout
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["score_orientation"] == "upstream_raw_unoriented"
    assert payload["direction_source"] == "train_only_rule_deferred_to_day13"
    assert payload["calibrator_fitted"] is False
    assert payload["total_frames"] == 3
    assert payload["succeeded_frames"] == 3
    assert payload["failed_frames"] == 0
    assert payload["failures"] == []
    assert payload["cache_identity"] == {
        "upstream_sha": "fixture-sha", "repo_id": "lpiccinelli/unidepth-v2-vits14",
        "resolution_level": 5, "dtype": "float16",
    }
    assert figure.is_file() and figure.stat().st_size > 0
    for number, frame in enumerate(payload["per_frame"]):
        expected_key = build_cache_key(
            Path(str(rows[number]["rgb_path"])), np.eye(3, dtype=np.float32), "fixture-sha",
            "lpiccinelli/unidepth-v2-vits14", 5, "float16",
        ).digest
        assert frame["sequence"] == "fixture"
        assert frame["timestamp_s"] == float(number)
        assert frame["cache_key"] == expected_key
        assert frame["prevalence"] == 0.5
        assert frame["raw"] == {"auroc": 1.0, "auprc": 1.0}
        assert frame["percentile"] == {"auroc": 1.0, "auprc": 1.0}
    after_cache = {path.relative_to(cache_root): path.read_bytes() for path in cache_root.rglob("*") if path.is_file()}
    assert after_cache == before_cache


def test_audit_detection_cli_returns_serializable_nonzero_evidence_for_zero_valid_pixels(
    tmp_path: Path,
) -> None:
    """No valid pixels must be reported as an audit failure instead of a fake metric."""
    _, index_path, sha_path, cache_root = _write_detection_audit_fixture(tmp_path, zero_valid=True)
    output = tmp_path / "detection.json"
    figure = tmp_path / "debug-only.png"

    result = CliRunner().invoke(app, [
        "audit-detection", "--split", "debug", "--index", str(index_path), "--cache-root", str(cache_root),
        "--upstream-sha-file", str(sha_path), "--output", str(output), "--figure", str(figure),
    ])

    assert result.exit_code == 1
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["total_frames"] == 3
    assert payload["succeeded_frames"] == 0
    assert payload["failed_frames"] == 3
    assert len(payload["failures"]) == 3
    assert payload["audit_failures"] == ["zero global valid pixels"]
    assert not figure.exists()


@pytest.mark.parametrize("stale_target", ("output", "figure"))
def test_audit_detection_cli_rejects_stale_destinations_before_config_sha_or_index(
    tmp_path: Path, stale_target: str
) -> None:
    """Freshness is an early CLI gate, so broken preflight cannot relabel stale artifacts."""
    output = tmp_path / "detection.json"
    figure = tmp_path / "detection.png"
    target = output if stale_target == "output" else figure
    target.write_bytes(b"stale")

    result = CliRunner().invoke(app, [
        "audit-detection", "--split", "debug", "--index", str(tmp_path / "missing-index.jsonl"),
        "--upstream-sha-file", str(tmp_path / "missing-sha.txt"), "--config", str(tmp_path / "missing.yaml"),
        "--output", str(output), "--figure", str(figure),
    ])

    assert result.exit_code == 1
    assert f"{stale_target} path must be fresh" in result.stdout
    assert target.read_bytes() == b"stale"


def test_audit_detection_cli_rejects_alias_before_config_sha_or_index(tmp_path: Path) -> None:
    """The CLI rejects a JSON/PNG alias before touching any later preflight input."""
    alias = tmp_path / "same-artifact"

    result = CliRunner().invoke(app, [
        "audit-detection", "--split", "debug", "--index", str(tmp_path / "missing-index.jsonl"),
        "--upstream-sha-file", str(tmp_path / "missing-sha.txt"), "--config", str(tmp_path / "missing.yaml"),
        "--output", str(alias), "--figure", str(alias),
    ])

    assert result.exit_code == 1
    assert "output and figure paths must differ" in result.stdout


def test_audit_detection_cli_records_empty_and_missing_cache_failures_without_a_figure(
    tmp_path: Path,
) -> None:
    """Recognized data failures write only their fresh failure JSON, never a plot."""
    empty_index = tmp_path / "empty.jsonl"
    empty_index.write_text("", encoding="utf-8")
    sha_path = tmp_path / "sha.txt"
    sha_path.write_text("fixture-sha\n", encoding="utf-8")
    fixture_root = tmp_path / "fixture"
    fixture_root.mkdir()
    missing_cache_index = _write_detection_audit_fixture(fixture_root)[1]
    for name, index, cache_root, expected_failure in (
        ("empty", empty_index, tmp_path / "empty-cache", "sampled index is empty"),
        ("missing-cache", missing_cache_index, tmp_path / "missing-cache", "missing or invalid complete cache"),
    ):
        output = tmp_path / f"{name}.json"
        figure = tmp_path / f"{name}.png"
        result = CliRunner().invoke(app, [
            "audit-detection", "--split", "debug", "--index", str(index), "--cache-root", str(cache_root),
            "--upstream-sha-file", str(sha_path), "--output", str(output), "--figure", str(figure),
        ])
        payload = json.loads(output.read_text(encoding="utf-8"))

        assert result.exit_code == 1
        assert not figure.exists()
        if name == "empty":
            assert payload["audit_failures"] == [expected_failure]
        else:
            assert payload["total_frames"] == payload["failed_frames"] == 3
            assert all(expected_failure in failure["error"] for failure in payload["failures"])
            assert payload["audit_failures"] == []


def test_audit_detection_cli_keeps_single_class_distinct_from_zero_valid(tmp_path: Path) -> None:
    """Valid all-good frames are exact single-class failures, not a zero-valid observation."""
    _, index_path, sha_path, cache_root = _write_detection_audit_fixture(tmp_path, single_class=True)
    output = tmp_path / "single-class.json"
    figure = tmp_path / "single-class.png"

    result = CliRunner().invoke(app, [
        "audit-detection", "--split", "debug", "--index", str(index_path), "--cache-root", str(cache_root),
        "--upstream-sha-file", str(sha_path), "--output", str(output), "--figure", str(figure),
    ])
    payload = json.loads(output.read_text(encoding="utf-8"))

    assert result.exit_code == 1
    assert payload["total_frames"] == payload["failed_frames"] == 3
    assert payload["succeeded_frames"] == 0
    assert payload["observed_valid_pixels"] == 12
    assert payload["audit_failures"] == []
    assert [failure["error"] for failure in payload["failures"]] == ["both classes required"] * 3
    assert not figure.exists()


def test_audit_detection_cleans_temp_artifacts_when_atomic_figure_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed atomic promotion leaves neither output destination nor temporary debris."""
    _, index_path, _, cache_root = _write_detection_audit_fixture(tmp_path)
    output = tmp_path / "detection.json"
    figure = tmp_path / "detection.png"

    monkeypatch.setattr(
        detection,
        "os",
        types.SimpleNamespace(replace=lambda *_: (_ for _ in ()).throw(OSError("replace failed"))),
        raising=False,
    )
    with pytest.raises(OSError, match="replace failed"):
        audit_detection_index(
            index_path,
            cache_root,
            "fixture-sha",
            "lpiccinelli/unidepth-v2-vits14",
            5,
            "float16",
            output,
            figure,
            "debug",
            0.3,
            8.0,
            0.22314355131420976,
        )

    assert not output.exists()
    assert not figure.exists()
    assert not list(tmp_path.glob(".detection.*.tmp"))


def test_audit_detection_rolls_back_promoted_figure_when_json_promotion_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two final artifacts are retriable as a pair when the second promotion fails."""
    _, index_path, _, cache_root = _write_detection_audit_fixture(tmp_path)
    output = tmp_path / "detection.json"
    figure = tmp_path / "detection.png"
    real_replace = detection.os.replace
    calls = 0

    def fail_second_replace(source: object, destination: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("json promotion failed")
        real_replace(source, destination)

    monkeypatch.setattr(detection.os, "replace", fail_second_replace)
    with pytest.raises(OSError, match="json promotion failed"):
        audit_detection_index(
            index_path,
            cache_root,
            "fixture-sha",
            "lpiccinelli/unidepth-v2-vits14",
            5,
            "float16",
            output,
            figure,
            "debug",
            0.3,
            8.0,
            0.22314355131420976,
        )

    assert calls == 2
    assert not output.exists()
    assert not figure.exists()
    assert not list(tmp_path.glob(".detection.*.tmp"))

    monkeypatch.undo()
    retry = audit_detection_index(
        index_path,
        cache_root,
        "fixture-sha",
        "lpiccinelli/unidepth-v2-vits14",
        5,
        "float16",
        output,
        figure,
        "debug",
        0.3,
        8.0,
        0.22314355131420976,
    )
    assert retry.exit_code == 0
    assert output.is_file()
    assert figure.is_file()


def test_audit_confidence_cli_is_offline_unoriented_and_samples_deterministically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Day 11 must not load a model, infer direction, or depend on label-guided sampling."""
    _, index_path, sha_path, cache_root = _write_detection_audit_fixture(tmp_path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        Path("configs/base.yaml").read_text(encoding="utf-8").replace("max_pixels_per_frame: 4096", "max_pixels_per_frame: 2"),
        encoding="utf-8",
    )
    output = tmp_path / "confidence.json"
    figure = tmp_path / "confidence.png"
    before_cache = {path.relative_to(cache_root): path.read_bytes() for path in cache_root.rglob("*") if path.is_file()}
    monkeypatch.setattr(
        "trustdepth3d.cli.UniDepthAdapter",
        lambda **_: (_ for _ in ()).throw(AssertionError("audit must not construct a model")),
    )

    result = CliRunner().invoke(app, [
        "audit-confidence", "--split", "debug", "--index", str(index_path), "--cache-root", str(cache_root),
        "--upstream-sha-file", str(sha_path), "--config", str(config_path), "--output", str(output), "--figure", str(figure),
    ])

    assert result.exit_code == 0, result.output
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["score_orientation"] == "upstream_raw_unoriented"
    assert payload["direction_source"] == "train_only_rule_deferred_to_day13"
    assert payload["calibrator_fitted"] is False
    assert payload["sampling"] == {"seed": 20260727, "max_pixels_per_frame": 2}
    assert payload["total_frames"] == payload["succeeded_frames"] == 3
    assert payload["sampled_pixels"] == 6
    assert set(payload["methods"]) == {"random", "raw", "percentile", "oracle"}
    assert "ause" not in payload["methods"]["oracle"]
    assert all(payload["methods"][name]["ause"] >= 0.0 for name in ("random", "raw", "percentile"))
    assert figure.is_file() and figure.stat().st_size > 0
    after_cache = {path.relative_to(cache_root): path.read_bytes() for path in cache_root.rglob("*") if path.is_file()}
    assert after_cache == before_cache


def test_audit_confidence_records_empty_index_without_writing_figure(tmp_path: Path) -> None:
    """An empty index needs a serializable failure record, not an empty plot."""
    index = tmp_path / "empty.jsonl"
    index.write_text("", encoding="utf-8")
    sha = tmp_path / "sha.txt"
    sha.write_text("fixture-sha\n", encoding="utf-8")
    output = tmp_path / "confidence.json"
    figure = tmp_path / "confidence.png"

    result = CliRunner().invoke(app, [
        "audit-confidence", "--split", "debug", "--index", str(index), "--cache-root", str(tmp_path / "cache"),
        "--upstream-sha-file", str(sha), "--output", str(output), "--figure", str(figure),
    ])

    assert result.exit_code == 1
    assert json.loads(output.read_text(encoding="utf-8"))["audit_failures"] == ["sampled index is empty"]
    assert not figure.exists()


def test_audit_confidence_rolls_back_plot_when_json_promotion_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed second promotion must leave the JSON/PNG pair fresh for retry."""
    _, index_path, _, cache_root = _write_detection_audit_fixture(tmp_path)
    output = tmp_path / "confidence.json"
    figure = tmp_path / "confidence.png"
    from trustdepth3d.metrics import selective

    real_replace = selective.os.replace
    calls = 0

    def fail_second_replace(source: object, destination: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("json promotion failed")
        real_replace(source, destination)

    monkeypatch.setattr(selective.os, "replace", fail_second_replace)
    with pytest.raises(OSError, match="json promotion failed"):
        audit_confidence_index(
            index_path, cache_root, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16",
            output, figure, "debug", 0.3, 8.0, 0.22314355131420976, 20260727, 4096,
        )
    assert calls == 2
    assert not output.exists() and not figure.exists()


def test_audit_confidence_repeated_fresh_outputs_are_byte_identical_and_complete(tmp_path: Path) -> None:
    """A fresh rerun must preserve seeded random metrics and the complete JSON contract."""
    _, index_path, _, cache_root = _write_detection_audit_fixture(tmp_path)
    results: list[tuple[bytes, bytes]] = []
    for number in range(2):
        output = tmp_path / f"confidence-{number}.json"
        figure = tmp_path / f"confidence-{number}.png"
        outcome = audit_confidence_index(
            index_path, cache_root, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16",
            output, figure, "debug", 0.3, 8.0, 0.22314355131420976, 20260727, 2,
        )
        assert outcome.total == outcome.succeeded == 3
        assert outcome.failed == outcome.exit_code == 0
        results.append((output.read_bytes(), figure.read_bytes()))

    assert results[0][0] == results[1][0]
    payload = json.loads(results[0][0])
    assert set(payload) == {
        "split", "cache_identity", "min_depth_m", "max_depth_m", "log_error_threshold",
        "score_orientation", "direction_source", "calibrator_fitted", "sampling", "total_frames",
        "succeeded_frames", "failed_frames", "sampled_pixels", "per_frame", "methods", "failures",
        "audit_failures",
    }
    assert payload["total_frames"] == payload["succeeded_frames"] + payload["failed_frames"] == 3
    assert payload["sampled_pixels"] == sum(frame["sampled_pixels"] for frame in payload["per_frame"]) == 6
    assert set(payload["methods"]) == {"random", "raw", "percentile", "oracle"}
    assert set(payload["methods"]["oracle"]) == {"aurc"}
    for name in ("random", "raw", "percentile"):
        assert set(payload["methods"][name]) == {"aurc", "ause"}
        assert all(np.isfinite(value) and value >= 0.0 for value in payload["methods"][name].values())
    expected_errors: list[float] = []
    for number in range(3):
        selected = selective.sample_valid_pixels(
            np.ones((2, 2), dtype=bool), 2, 20260727, f"fixture:{number:.9f}"
        )
        expected_errors.extend(
            abs(float(np.log(1.3))) if x == 1 else 0.0 for _, x in selected
        )
    expected_random = selective.risk_coverage_curve(
        np.asarray(expected_errors), np.random.default_rng(20260727).random(6)
    )
    assert payload["methods"]["random"]["aurc"] == pytest.approx(expected_random.aurc)


def test_audit_confidence_uses_exact_valid_only_coordinates_independent_of_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sampling must use only valid mask/seed/frame identity, never labels or error magnitudes."""
    rows, index_path, _, cache_root = _write_detection_audit_fixture(tmp_path)
    coordinates = np.array([[0, 1], [1, 0]], dtype=np.int64)
    sample_calls: list[tuple[np.ndarray, int, int, str]] = []
    captured_calls: list[tuple[np.ndarray, np.ndarray]] = []
    original_curve = selective.risk_coverage_curve

    def capture_sample(mask: np.ndarray, cap: int, seed: int, frame_key: str) -> np.ndarray:
        sample_calls.append((mask.copy(), cap, seed, frame_key))
        return coordinates.copy()

    def capture_curve(errors: np.ndarray, scores: np.ndarray) -> object:
        captured_calls.append((errors.copy(), scores.copy()))
        return original_curve(errors, scores)

    monkeypatch.setattr(selective, "sample_valid_pixels", capture_sample)
    monkeypatch.setattr(selective, "risk_coverage_curve", capture_curve)
    first_output, first_figure = tmp_path / "first.json", tmp_path / "first.png"
    audit_confidence_index(
        index_path, cache_root, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16",
        first_output, first_figure, "debug", 0.3, 8.0, 0.22314355131420976, 20260727, 4096,
    )
    first_sample_calls = [(mask.copy(), cap, seed, key) for mask, cap, seed, key in sample_calls]
    first_errors = captured_calls[0][0].copy()
    raw_scores = captured_calls[1][1].copy()
    assert raw_scores.tolist() == pytest.approx([0.9, 0.2] * 3)
    assert all(mask.dtype == np.bool_ and mask.shape == (2, 2) and mask.all() for mask, _, _, _ in sample_calls)
    assert [(cap, seed, key) for _, cap, seed, key in sample_calls] == [
        (4096, 20260727, f"fixture:{number:.9f}") for number in range(3)
    ]

    for row in rows:
        Image.fromarray(np.array([[5000, 7500], [5000, 7500]], dtype=np.uint16)).save(str(row["depth_path"]))
    sample_calls.clear()
    captured_calls.clear()
    audit_confidence_index(
        index_path, cache_root, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16",
        tmp_path / "second.json", tmp_path / "second.png", "debug", 0.3, 8.0, 0.22314355131420976, 20260727, 4096,
    )

    assert [(mask.tobytes(), cap, seed, key) for mask, cap, seed, key in sample_calls] == [
        (mask.tobytes(), cap, seed, key) for mask, cap, seed, key in first_sample_calls
    ]
    assert not np.array_equal(captured_calls[0][0], first_errors)


def test_audit_confidence_applies_the_4096_cap_before_pooling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ignoring the frozen cap would let large frames dominate the debug-only diagnostic."""
    size = 65
    rgb = tmp_path / "large-rgb.png"
    depth = tmp_path / "large-depth.png"
    Image.fromarray(np.zeros((size, size, 3), dtype=np.uint8)).save(rgb)
    Image.fromarray(np.full((size, size), 5000, dtype=np.uint16)).save(depth)
    row = {
        "rgb_path": str(rgb), "depth_path": str(depth), "intrinsics": np.eye(3).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7).tolist(), "sequence": "large", "split": "debug", "timestamp_s": 0.0,
    }
    index = tmp_path / "large.jsonl"
    index.write_text(json.dumps(row) + "\n", encoding="utf-8")

    class FixtureAdapter:
        def predict(self, *_: object) -> DepthPrediction:
            return DepthPrediction(
                np.where(np.indices((size, size))[1] % 2, 1.3, 1.0).astype(np.float32),
                np.arange(size * size, dtype=np.float32).reshape(size, size),
                np.zeros((size, size, 3), dtype=np.float32), np.eye(3, dtype=np.float32), 1.0, 2.0,
            )

    cache_root = tmp_path / "cache"
    run_index_inference([row], cache_root, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16", FixtureAdapter)
    observed_caps: list[int] = []
    original_sample = selective.sample_valid_pixels

    def observe_cap(mask: np.ndarray, cap: int, seed: int, frame_key: str) -> np.ndarray:
        observed_caps.append(cap)
        return original_sample(mask, cap, seed, frame_key)

    monkeypatch.setattr(selective, "sample_valid_pixels", observe_cap)
    result = audit_confidence_index(
        index, cache_root, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16",
        tmp_path / "large.json", tmp_path / "large.png", "debug", 0.3, 8.0, 0.22314355131420976, 20260727, 4096,
    )
    assert result.exit_code == 0
    assert observed_caps == [4096]
    assert json.loads((tmp_path / "large.json").read_text(encoding="utf-8"))["sampled_pixels"] == 4096


def test_audit_confidence_reports_one_malformed_cache_and_zero_sample_without_a_plot(tmp_path: Path) -> None:
    """Any malformed cache or all-invalid sample is a serializable nonzero audit, never a partial plot."""
    rows, index_path, _, cache_root = _write_detection_audit_fixture(tmp_path)
    identity = build_cache_key(
        Path(str(rows[1]["rgb_path"])), np.eye(3, dtype=np.float32), "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16"
    )
    (cache_root / "base" / identity.digest / "raw_confidence.npy").write_bytes(b"malformed")
    output, figure = tmp_path / "malformed.json", tmp_path / "malformed.png"
    result = audit_confidence_index(
        index_path, cache_root, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16",
        output, figure, "debug", 0.3, 8.0, 0.22314355131420976, 20260727, 2,
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert (result.total, result.succeeded, result.failed, result.exit_code) == (3, 2, 1, 1)
    assert payload["sampled_pixels"] == 4
    assert len(payload["failures"]) == 1 and "missing or invalid complete cache" in payload["failures"][0]["error"]
    assert payload["methods"] == {} and not figure.exists()

    zero_root = tmp_path / "zero"
    zero_root.mkdir()
    _, zero_index, _, zero_cache = _write_detection_audit_fixture(zero_root, zero_valid=True)
    zero_output, zero_figure = zero_root / "zero.json", zero_root / "zero.png"
    zero_result = audit_confidence_index(
        zero_index, zero_cache, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16",
        zero_output, zero_figure, "debug", 0.3, 8.0, 0.22314355131420976, 20260727, 2,
    )
    zero_payload = json.loads(zero_output.read_text(encoding="utf-8"))
    assert (zero_result.succeeded, zero_result.failed, zero_result.exit_code) == (0, 3, 1)
    assert zero_payload["sampled_pixels"] == 0
    assert zero_payload["audit_failures"] == ["zero sampled pixels"]
    assert not zero_figure.exists()


@pytest.mark.parametrize("stale", ("output", "figure"))
def test_audit_confidence_rejects_stale_destinations_and_alias_before_config_or_index(
    tmp_path: Path, stale: str
) -> None:
    """Freshness must fail before a missing config/index can obscure a stale scientific artifact."""
    output, figure = tmp_path / "audit.json", tmp_path / "audit.png"
    target = output if stale == "output" else figure
    target.write_bytes(b"stale")
    result = CliRunner().invoke(app, [
        "audit-confidence", "--split", "debug", "--index", str(tmp_path / "missing.jsonl"),
        "--config", str(tmp_path / "missing.yaml"), "--output", str(output), "--figure", str(figure),
    ])
    assert result.exit_code == 1
    assert f"{stale} path must be fresh" in result.stdout
    assert target.read_bytes() == b"stale"
    with pytest.raises(ValueError, match="output and figure paths must differ"):
        audit_confidence_index(
            tmp_path / "missing.jsonl", tmp_path / "cache", "x", "repo", 5, "float16", output, output,
            "debug", 0.3, 8.0, 0.2, 1, 1,
        )


def test_audit_confidence_cleans_first_stage_plot_promotion_failure_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A figure-promotion failure precedes JSON promotion and must leave both destinations retryable."""
    _, index_path, _, cache_root = _write_detection_audit_fixture(tmp_path)
    output, figure = tmp_path / "first-stage.json", tmp_path / "first-stage.png"
    real_replace = selective.os.replace
    monkeypatch.setattr(selective.os, "replace", lambda *_: (_ for _ in ()).throw(OSError("figure promotion failed")))
    with pytest.raises(OSError, match="figure promotion failed"):
        audit_confidence_index(
            index_path, cache_root, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16",
            output, figure, "debug", 0.3, 8.0, 0.22314355131420976, 20260727, 2,
        )
    assert not output.exists() and not figure.exists()
    assert not list(tmp_path.glob(".first-stage.*"))
    monkeypatch.setattr(selective.os, "replace", real_replace)
    retry = audit_confidence_index(
        index_path, cache_root, "fixture-sha", "lpiccinelli/unidepth-v2-vits14", 5, "float16",
        output, figure, "debug", 0.3, 8.0, 0.22314355131420976, 20260727, 2,
    )
    assert retry.exit_code == 0 and output.is_file() and figure.is_file()
