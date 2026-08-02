from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from trustdepth3d.metrics import detection
from trustdepth3d.metrics.detection import audit_labels_index, make_bad_depth_label, make_valid_mask
from trustdepth3d.pipelines.infer import CachedPrediction, run_index_inference
from trustdepth3d.types import DepthPrediction


def test_make_valid_mask_applies_frozen_gt_range_and_prediction_validity() -> None:
    """Removing any frozen validity clause must fail this protocol-boundary test."""
    pred = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, -1.0, np.nan, np.inf]])
    gt = np.array([[np.nan, 0.0, 0.2, 0.3, 1.0, 8.0, 9.0, np.inf, 8.0]])

    actual = make_valid_mask(pred, gt, 0.3, 8.0)

    np.testing.assert_array_equal(
        actual, np.array([[False, False, False, True, True, False, False, False, False]])
    )
    assert actual.dtype == np.bool_


@pytest.mark.parametrize("minimum, maximum", [(True, 8.0), (0.0, 8.0), (8.0, 0.3), (0.3, np.inf)])
def test_make_valid_mask_rejects_invalid_frozen_range(minimum: object, maximum: object) -> None:
    """Permitting a boolean, non-finite, or inverted depth bound changes the frozen protocol."""
    with pytest.raises((TypeError, ValueError)):
        make_valid_mask(np.ones(1), np.ones(1), minimum, maximum)  # type: ignore[arg-type]


def test_make_valid_mask_rejects_shape_mismatch_and_preserves_inputs() -> None:
    """Mutation or broadcasting would corrupt arrays supplied by a frozen cache audit."""
    pred = np.array([1.0, 2.0])
    gt = np.array([1.0, 2.0])
    pred_before, gt_before = pred.copy(), gt.copy()

    make_valid_mask(pred, gt, 0.3, 8.0)
    np.testing.assert_array_equal(pred, pred_before)
    np.testing.assert_array_equal(gt, gt_before)
    with pytest.raises(ValueError, match="identical shapes"):
        make_valid_mask(pred, gt[:1], 0.3, 8.0)


def test_make_bad_depth_label_uses_strict_symmetric_log_threshold_only_when_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing strictness, symmetry, or evaluating invalid pixels must fail this label test."""
    threshold = float(np.log(1.25))
    pred = np.array([1.24, 1.26, 1 / 1.24, 1 / 1.26, 1.25, 0.0, np.nan])
    gt = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, np.nan])
    valid = np.array([True, True, True, True, True, False, False])
    pred_before, gt_before, valid_before = pred.copy(), gt.copy(), valid.copy()
    logged: list[np.ndarray] = []
    original_log = detection.np.log

    def recording_log(values: np.ndarray) -> np.ndarray:
        logged.append(np.asarray(values).copy())
        return original_log(values)

    monkeypatch.setattr(detection.np, "log", recording_log)

    actual = make_bad_depth_label(pred, gt, valid, threshold)

    np.testing.assert_array_equal(actual, np.array([False, True, False, True, False, False, False]))
    np.testing.assert_allclose(pred, pred_before, equal_nan=True)
    np.testing.assert_allclose(gt, gt_before, equal_nan=True)
    np.testing.assert_array_equal(valid, valid_before)
    assert len(logged) == 2
    for values in logged:
        assert np.isfinite(values).all()
        assert np.all(values > 0)


@pytest.mark.parametrize("threshold", [True, -0.01, np.nan, np.inf])
def test_make_bad_depth_label_rejects_invalid_threshold(threshold: object) -> None:
    """The frozen log threshold cannot be non-finite, boolean, or negative."""
    with pytest.raises((TypeError, ValueError)):
        make_bad_depth_label(np.ones(1), np.ones(1), np.ones(1, dtype=bool), threshold)  # type: ignore[arg-type]


def test_make_bad_depth_label_requires_boolean_shape_aligned_mask() -> None:
    """A non-boolean or broadcast mask would silently alter label denominators."""
    pred = np.ones(2)
    gt = np.ones(2)
    with pytest.raises(ValueError, match="identical shapes"):
        make_bad_depth_label(pred, gt[:1], np.ones(2, dtype=bool), 0.1)
    with pytest.raises(TypeError, match="boolean"):
        make_bad_depth_label(pred, gt, np.ones(2, dtype=np.uint8), 0.1)


def _audit_row(tmp_path: Path, number: int) -> dict[str, object]:
    rgb_path = tmp_path / f"rgb-{number}.png"
    depth_path = tmp_path / f"depth-{number}.png"
    Image.fromarray(np.full((2, 2, 3), number, dtype=np.uint8)).save(rgb_path)
    Image.fromarray(np.array([[5000, 5000], [0, 45000]], dtype=np.uint16)).save(depth_path)
    return {
        "rgb_path": str(rgb_path),
        "depth_path": str(depth_path),
        "intrinsics": np.eye(3).tolist(),
        "pose_t_xyz_q_xyzw": np.zeros(7).tolist(),
        "sequence": "fixture",
        "split": "debug",
        "timestamp_s": float(number),
    }


def _write_audit_cache(rows: list[dict[str, object]], cache_root: Path, sha: str) -> None:
    values = iter((1.0, 1.3, 0.79))

    class FixtureAdapter:
        def predict(self, *_: object) -> DepthPrediction:
            return DepthPrediction(
                depth_m=np.full((2, 2), next(values), dtype=np.float32),
                raw_confidence=np.zeros((2, 2), dtype=np.float32),
                points_camera_m=np.zeros((2, 2, 3), dtype=np.float32),
                intrinsics=np.eye(3, dtype=np.float32),
                latency_ms=1.0,
                peak_vram_mb=2.0,
            )

    run_index_inference(
        rows, cache_root, sha, "fixture/repo", 5, "float16", FixtureAdapter, variant="base"
    )


def test_audit_labels_pools_uint16_gt_uses_exact_cache_and_writes_three_label_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing GT scaling, cache identity, counts, or labels/legend color semantics must fail."""
    rows = [_audit_row(tmp_path, number) for number in range(3)]
    index = tmp_path / "debug-sampled.jsonl"
    index.write_text("".join(__import__("json").dumps(row) + "\n" for row in rows), encoding="utf-8")
    cache_root = tmp_path / "cache"
    _write_audit_cache(rows, cache_root, "fixture-sha")
    output = tmp_path / "audit.json"
    figures = tmp_path / "figures"
    labels_drawn: list[str] = []
    original_draw = detection.ImageDraw.Draw

    class RecordingDraw:
        def __init__(self, wrapped) -> None:
            self.wrapped = wrapped

        def text(self, xy, text, *args, **kwargs) -> None:
            labels_drawn.append(text)
            self.wrapped.text(xy, text, *args, **kwargs)

        def __getattr__(self, name: str):
            return getattr(self.wrapped, name)

    monkeypatch.setattr(detection.ImageDraw, "Draw", lambda *args, **kwargs: RecordingDraw(original_draw(*args, **kwargs)))

    result = audit_labels_index(
        index, cache_root, "fixture-sha", "fixture/repo", 5, "float16", output, figures, "debug", 0.3, 8.0, float(np.log(1.25))
    )

    assert (result.total, result.succeeded, result.failed, result.exit_code) == (3, 3, 0, 0)
    payload = __import__("json").loads(output.read_text())
    assert payload["global"] == {
        "bad_pixels": 4,
        "bad_fraction": pytest.approx(4 / 6),
        "valid_pixels": 6,
    }
    assert [frame["valid_pixels"] for frame in payload["per_frame"]] == [2, 2, 2]
    assert [frame["bad_pixels"] for frame in payload["per_frame"]] == [0, 2, 2]
    assert payload["selected_figure_frame_ids"] == [frame["frame_id"] for frame in payload["per_frame"]]
    assert payload["label_semantics"] == {
        "invalid": {"color_rgb": [128, 128, 128], "meaning": "invalid"},
        "valid_bad": {"color_rgb": [255, 0, 0], "meaning": "valid bad"},
        "valid_good": {"color_rgb": [0, 0, 0], "meaning": "valid good"},
    }
    for frame_id in payload["selected_figure_frame_ids"]:
        image = np.asarray(Image.open(figures / f"{frame_id}-labels.png").convert("RGB"))
        colors = {tuple(color) for color in image.reshape(-1, 3)}
        assert {(128, 128, 128), (0, 0, 0), (255, 0, 0)} <= colors
        assert image.shape[0] >= 74 and image.shape[1] >= 220
        assert np.any(image[32:] != 255)
    assert labels_drawn == ["invalid", "valid good", "valid bad"] * 3
    assert len(list(figures.glob("*-labels.png"))) == 3


def test_audit_labels_records_missing_cache_and_returns_nonzero(tmp_path) -> None:
    """Silently dropping a missing frozen cache would change the frozen benchmark denominator."""
    row = _audit_row(tmp_path, 0)
    index = tmp_path / "debug-sampled.jsonl"
    index.write_text(__import__("json").dumps(row) + "\n", encoding="utf-8")
    output = tmp_path / "audit.json"

    result = audit_labels_index(
        index, tmp_path / "cache", "fixture-sha", "fixture/repo", 5, "float16", output, tmp_path / "figures", "debug", 0.3, 8.0, float(np.log(1.25))
    )

    assert (result.total, result.succeeded, result.failed, result.exit_code) == (1, 0, 1, 1)
    assert __import__("json").loads(output.read_text())["failures"][0]["error"] == "missing or invalid complete cache"


def test_audit_labels_returns_nonzero_when_all_frames_have_zero_valid_pixels(tmp_path: Path) -> None:
    """A completed cache audit with no valid denominator must not report success."""
    row = _audit_row(tmp_path, 0)
    Image.fromarray(np.zeros((2, 2), dtype=np.uint16)).save(Path(str(row["depth_path"])))
    index = tmp_path / "debug-sampled.jsonl"
    index.write_text(__import__("json").dumps(row) + "\n", encoding="utf-8")
    _write_audit_cache([row], tmp_path / "cache", "fixture-sha")

    result = audit_labels_index(
        index, tmp_path / "cache", "fixture-sha", "fixture/repo", 5, "float16", tmp_path / "audit.json", tmp_path / "figures", "debug", 0.3, 8.0, float(np.log(1.25))
    )

    payload = __import__("json").loads((tmp_path / "audit.json").read_text())
    assert (result.succeeded, result.failed, result.exit_code) == (1, 0, 1)
    assert payload["total_frames"] == payload["succeeded_frames"] + payload["failed_frames"]
    assert "zero global valid pixels" in payload["audit_failures"]


def test_audit_labels_records_empty_index_as_audit_failure_without_corrupting_frame_counts(tmp_path: Path) -> None:
    """Audit-level failures must not be fabricated as failed index rows."""
    index = tmp_path / "debug-sampled.jsonl"
    index.write_text("", encoding="utf-8")
    output = tmp_path / "audit.json"

    result = audit_labels_index(
        index, tmp_path / "cache", "fixture-sha", "fixture/repo", 5, "float16", output, tmp_path / "figures", "debug", 0.3, 8.0, float(np.log(1.25))
    )

    payload = __import__("json").loads(output.read_text())
    assert (result.total, result.succeeded, result.failed, result.exit_code) == (0, 0, 0, 1)
    assert payload["total_frames"] == payload["succeeded_frames"] + payload["failed_frames"] == 0
    assert "sampled index is empty" in payload["audit_failures"]


def test_audit_labels_rejects_fewer_than_three_successes_without_writing_partial_figure_set(tmp_path: Path) -> None:
    """A successful audit has exactly first/middle/last figures, never one or two."""
    row = _audit_row(tmp_path, 0)
    index = tmp_path / "debug-sampled.jsonl"
    index.write_text(__import__("json").dumps(row) + "\n", encoding="utf-8")
    _write_audit_cache([row], tmp_path / "cache", "fixture-sha")
    figures = tmp_path / "figures"

    result = audit_labels_index(
        index, tmp_path / "cache", "fixture-sha", "fixture/repo", 5, "float16", tmp_path / "audit.json", figures, "debug", 0.3, 8.0, float(np.log(1.25))
    )

    payload = __import__("json").loads((tmp_path / "audit.json").read_text())
    assert (result.succeeded, result.failed, result.exit_code) == (1, 0, 1)
    assert "fewer than three successful frames" in payload["audit_failures"]
    assert payload["selected_figure_frame_ids"] == []
    assert list(figures.glob("*-labels.png")) == []


def test_audit_labels_rejects_stale_figure_and_cache_identity_payload_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Neither stale figures nor a mismatched cached identity may be reported as a clean audit."""
    rows = [_audit_row(tmp_path, number) for number in range(3)]
    index = tmp_path / "debug-sampled.jsonl"
    index.write_text("".join(__import__("json").dumps(row) + "\n" for row in rows), encoding="utf-8")
    _write_audit_cache(rows, tmp_path / "cache", "fixture-sha")
    def stale_cached(cache_dir: Path) -> CachedPrediction:
        return CachedPrediction(
            np.ones((2, 2), dtype=np.float32),
            np.zeros((2, 2), dtype=np.float32),
            {"cache_key": cache_dir.name, "cache_identity": {"stale": True}},
        )

    monkeypatch.setattr(detection, "load_complete_cache", stale_cached)
    figures = tmp_path / "figures"
    figures.mkdir()
    Image.new("RGB", (1, 1)).save(figures / "stale-labels.png")

    result = audit_labels_index(
        index, tmp_path / "cache", "fixture-sha", "fixture/repo", 5, "float16", tmp_path / "audit.json", figures, "debug", 0.3, 8.0, float(np.log(1.25))
    )

    payload = __import__("json").loads((tmp_path / "audit.json").read_text())
    assert (result.succeeded, result.failed, result.exit_code) == (0, 3, 1)
    assert payload["total_frames"] == payload["succeeded_frames"] + payload["failed_frames"]
    assert all("cache identity mismatch" in failure["error"] for failure in payload["failures"])
    assert "fewer than three successful frames" in payload["audit_failures"]
    assert list(figures.glob("*-labels.png")) == [figures / "stale-labels.png"]


def test_audit_labels_records_stale_label_figures_as_an_audit_failure(tmp_path: Path) -> None:
    """An otherwise valid rerun cannot silently leave a fourth label figure behind."""
    rows = [_audit_row(tmp_path, number) for number in range(3)]
    index = tmp_path / "debug-sampled.jsonl"
    index.write_text("".join(__import__("json").dumps(row) + "\n" for row in rows), encoding="utf-8")
    _write_audit_cache(rows, tmp_path / "cache", "fixture-sha")
    figures = tmp_path / "figures"
    figures.mkdir()
    Image.new("RGB", (1, 1)).save(figures / "stale-labels.png")

    result = audit_labels_index(
        index, tmp_path / "cache", "fixture-sha", "fixture/repo", 5, "float16", tmp_path / "audit.json", figures, "debug", 0.3, 8.0, float(np.log(1.25))
    )

    payload = __import__("json").loads((tmp_path / "audit.json").read_text())
    assert (result.succeeded, result.failed, result.exit_code) == (3, 0, 1)
    assert payload["selected_figure_frame_ids"] == []
    assert payload["audit_failures"] == ["unexpected label figures: stale-labels.png"]
    assert list(figures.glob("*-labels.png")) == [figures / "stale-labels.png"]


def test_audit_labels_deterministically_overwrites_only_its_expected_three_figures(tmp_path: Path) -> None:
    """A rerun may replace its three known figure paths but must never retain a fourth path."""
    rows = [_audit_row(tmp_path, number) for number in range(3)]
    index = tmp_path / "debug-sampled.jsonl"
    index.write_text("".join(__import__("json").dumps(row) + "\n" for row in rows), encoding="utf-8")
    _write_audit_cache(rows, tmp_path / "cache", "fixture-sha")
    figures = tmp_path / "figures"
    output = tmp_path / "audit.json"
    args = (index, tmp_path / "cache", "fixture-sha", "fixture/repo", 5, "float16", output, figures, "debug", 0.3, 8.0, float(np.log(1.25)))
    first = audit_labels_index(*args)
    first_payload = __import__("json").loads(output.read_text())
    expected = {f"{frame_id}-labels.png" for frame_id in first_payload["selected_figure_frame_ids"]}
    Image.new("RGB", (1, 1), "white").save(figures / next(iter(expected)))

    second = audit_labels_index(*args)

    assert (first.exit_code, second.exit_code) == (0, 0)
    assert {path.name for path in figures.glob("*-labels.png")} == expected
    assert all(Image.open(figures / name).size[1] >= 74 for name in expected)
