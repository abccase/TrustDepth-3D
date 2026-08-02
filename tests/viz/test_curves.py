from __future__ import annotations

import os
from pathlib import Path

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pytest

from trustdepth3d.viz.curves import save_reliability_diagram, save_sparsification_curve


def _sparsification_curves() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    coverage = np.array([0.25, 0.5, 0.75, 1.0])
    return {
        "random": (coverage, np.array([0.3, 0.4, 0.5, 0.6])),
        "raw": (coverage, np.array([0.1, 0.2, 0.4, 0.6])),
        "percentile": (coverage, np.array([0.15, 0.25, 0.42, 0.6])),
        "oracle": (coverage, np.array([0.0, 0.1, 0.3, 0.6])),
    }


def test_sparsification_curve_has_exact_four_methods_and_protocol_axes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dropping a baseline or reversing removal fraction hides a required comparison."""
    captured: list[matplotlib.figure.Figure] = []
    original_savefig = matplotlib.figure.Figure.savefig

    def capture_figure(self: matplotlib.figure.Figure, *args: object, **kwargs: object) -> object:
        captured.append(self)
        return original_savefig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", capture_figure)
    output = tmp_path / "sparsification.png"
    save_sparsification_curve(_sparsification_curves(), output, "Synthetic debug only")

    axis = captured[0].axes[0]
    assert [line.get_label() for line in axis.lines] == ["random", "raw", "percentile", "oracle"]
    assert axis.get_xlim() == (0.0, 1.0)
    assert axis.get_xlabel() == "Removal fraction"
    assert axis.get_ylabel() == "Retained absolute log error"
    assert axis.get_title() == "Synthetic debug only"
    assert all(np.all(np.diff(line.get_xdata()) >= 0.0) for line in axis.lines)
    assert all(np.all(line.get_ydata() >= 0.0) for line in axis.lines)
    line_widths = {line.get_label(): line.get_linewidth() for line in axis.lines}
    assert line_widths["oracle"] > max(line_widths[name] for name in ("random", "raw", "percentile"))
    plt.close(captured[0])


def test_sparsification_curve_requires_fresh_complete_aligned_inputs_and_cleans_promotion_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Malformed curves or failed promotion must not leave a stale-looking scientific artifact."""
    output = tmp_path / "sparsification.png"
    incomplete = _sparsification_curves()
    incomplete.pop("oracle")
    with pytest.raises(ValueError):
        save_sparsification_curve(incomplete, output, "debug only")
    assert not output.exists()

    original_replace = os.replace
    monkeypatch.setattr(
        "trustdepth3d.viz.curves.os.replace", lambda *_: (_ for _ in ()).throw(OSError("promotion failed"))
    )
    with pytest.raises(OSError, match="promotion failed"):
        save_sparsification_curve(_sparsification_curves(), output, "debug only")
    assert not output.exists()
    assert list(tmp_path.glob(".sparsification.*")) == []
    monkeypatch.setattr("trustdepth3d.viz.curves.os.replace", original_replace)


def _bins() -> list[dict[str, float]]:
    return [
        {
            "mean_probability": 0.2,
            "fraction_positive": 0.1,
            "count": 2,
            "lower_probability": 0.1,
            "upper_probability": 0.3,
        },
        {
            "mean_probability": 0.8,
            "fraction_positive": 0.9,
            "count": 8,
            "lower_probability": 0.7,
            "upper_probability": 0.9,
        },
    ]


def test_reliability_diagram_has_fixed_axes_diagonal_and_count_weighted_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Removing any required chart encoding must fail this direct axes inspection test."""
    captured: list[matplotlib.figure.Figure] = []
    original_savefig = matplotlib.figure.Figure.savefig

    def capture_figure(self: matplotlib.figure.Figure, *args: object, **kwargs: object) -> object:
        captured.append(self)
        return original_savefig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", capture_figure)
    output_path = tmp_path / "reliability.png"
    save_reliability_diagram(_bins(), output_path, "Synthetic reliability")

    assert output_path.is_file()
    assert len(captured) == 1
    axis = captured[0].axes[0]
    assert axis.get_xlim() == (0.0, 1.0)
    assert axis.get_ylim() == (0.0, 1.0)
    assert axis.get_xlabel() == "Mean predicted bad-depth probability"
    assert axis.get_ylabel() == "Observed bad-depth frequency"
    assert axis.get_title() == "Synthetic reliability"
    assert len(axis.lines) == 1
    assert list(axis.lines[0].get_xdata()) == [0.0, 1.0]
    assert list(axis.lines[0].get_ydata()) == [0.0, 1.0]
    collection = axis.collections[0]
    assert collection.get_offsets().tolist() == [[0.2, 0.1], [0.8, 0.9]]
    sizes = collection.get_sizes().tolist()
    assert sizes[1] > sizes[0]
    assert sizes[1] / sizes[0] == pytest.approx(4.0)
    plt.close(captured[0])


def test_reliability_diagram_normalizes_large_equal_frequency_bin_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[matplotlib.figure.Figure] = []
    original_savefig = matplotlib.figure.Figure.savefig

    def capture_figure(self: matplotlib.figure.Figure, *args: object, **kwargs: object) -> object:
        captured.append(self)
        return original_savefig(self, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", capture_figure)
    bins = _bins()
    bins[0]["count"] = 200_000
    bins[1]["count"] = 800_000
    save_reliability_diagram(bins, tmp_path / "large.png", "Large bins")

    sizes = captured[0].axes[0].collections[0].get_sizes()
    assert sizes.max() <= 120.0
    assert sizes[1] / sizes[0] == pytest.approx(4.0)
    plt.close(captured[0])


def test_reliability_diagram_writes_through_a_same_directory_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writing directly to the scientific artifact path would fail this atomic-lifecycle test."""
    output_path = tmp_path / "reliability.png"
    promoted: list[tuple[Path, Path]] = []
    original_replace = os.replace

    def observe_replace(source: str | Path, target: str | Path) -> None:
        promoted.append((Path(source), Path(target)))
        original_replace(source, target)

    monkeypatch.setattr("trustdepth3d.viz.curves.os.replace", observe_replace)
    save_reliability_diagram(_bins(), output_path, "Atomic")

    assert output_path.is_file()
    assert promoted == [(promoted[0][0], output_path)]
    assert promoted[0][0].parent == output_path.parent
    assert promoted[0][0] != output_path
    assert not promoted[0][0].exists()
    assert list(tmp_path.glob(".reliability.*")) == []


def test_reliability_diagram_refuses_to_overwrite_an_existing_artifact(tmp_path: Path) -> None:
    """Replacing a pre-existing scientific PNG would violate the fresh-output contract."""
    output_path = tmp_path / "reliability.png"
    output_path.write_bytes(b"existing artifact")

    with pytest.raises(ValueError, match="output path must be fresh"):
        save_reliability_diagram(_bins(), output_path, "No overwrite")

    assert output_path.read_bytes() == b"existing artifact"


@pytest.mark.parametrize("field", ["mean_probability", "fraction_positive", "lower_probability", "upper_probability"])
@pytest.mark.parametrize("invalid_value", [-0.01, 1.01])
def test_reliability_diagram_rejects_out_of_range_probability_summaries_before_writing(
    tmp_path: Path, field: str, invalid_value: float
) -> None:
    """Allowing any invalid probability summary would silently clip scientific points."""
    bins = _bins()
    bins[0][field] = invalid_value
    output_path = tmp_path / "invalid-range.png"

    with pytest.raises(ValueError, match=r"bin probabilities must be within \[0, 1\]"):
        save_reliability_diagram(bins, output_path, "Invalid range")

    assert not output_path.exists()
    assert list(tmp_path.glob(".invalid-range.*")) == []


@pytest.mark.parametrize(
    "first, second",
    [
        (
            {
                "mean_probability": 0.6,
                "fraction_positive": 0.5,
                "count": 2,
                "lower_probability": 0.7,
                "upper_probability": 0.8,
            },
            {
                "mean_probability": 0.9,
                "fraction_positive": 0.8,
                "count": 2,
                "lower_probability": 0.8,
                "upper_probability": 1.0,
            },
        ),
        (
            {
                "mean_probability": 0.3,
                "fraction_positive": 0.2,
                "count": 2,
                "lower_probability": 0.1,
                "upper_probability": 0.4,
            },
            {
                "mean_probability": 0.5,
                "fraction_positive": 0.4,
                "count": 2,
                "lower_probability": 0.2,
                "upper_probability": 0.6,
            },
        ),
        (
            {
                "mean_probability": 0.9,
                "fraction_positive": 0.8,
                "count": 2,
                "lower_probability": 0.1,
                "upper_probability": 0.8,
            },
            {
                "mean_probability": 1.0,
                "fraction_positive": 0.9,
                "count": 2,
                "lower_probability": 0.8,
                "upper_probability": 1.0,
            },
        ),
    ],
)
def test_reliability_diagram_rejects_invalid_bin_intervals_or_order(
    tmp_path: Path, first: dict[str, float], second: dict[str, float]
) -> None:
    """Invalid bin bounds or overlapping score order would create an illegal reliability plot."""
    output_path = tmp_path / "invalid-order.png"

    with pytest.raises(ValueError):
        save_reliability_diagram([first, second], output_path, "Invalid order")

    assert not output_path.exists()
    assert list(tmp_path.glob(".invalid-order.*")) == []


@pytest.mark.parametrize("count", [True, 1.5])
def test_reliability_diagram_rejects_noninteger_or_boolean_bin_counts(
    tmp_path: Path, count: float | bool
) -> None:
    """Treating fractional or boolean counts as sample sizes would corrupt point weighting."""
    bins = _bins()
    bins[0]["count"] = count
    output_path = tmp_path / "invalid-count.png"

    with pytest.raises(ValueError, match="bin counts must be positive integers"):
        save_reliability_diagram(bins, output_path, "Invalid count")

    assert not output_path.exists()
    assert list(tmp_path.glob(".invalid-count.*")) == []


def test_reliability_diagram_cleans_up_after_promotion_failure_and_can_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Removing failure cleanup would leave an orphan temp artifact and block retry."""
    output_path = tmp_path / "retryable.png"
    original_replace = os.replace

    def fail_promotion(source: str | Path, target: str | Path) -> None:
        raise OSError("injected promotion failure")

    monkeypatch.setattr("trustdepth3d.viz.curves.os.replace", fail_promotion)
    with pytest.raises(OSError, match="injected promotion failure"):
        save_reliability_diagram(_bins(), output_path, "Failure")

    assert not output_path.exists()
    assert list(tmp_path.glob(".retryable.*")) == []

    monkeypatch.setattr("trustdepth3d.viz.curves.os.replace", original_replace)
    save_reliability_diagram(_bins(), output_path, "Retry")

    assert output_path.is_file()
    assert list(tmp_path.glob(".retryable.*")) == []


@pytest.mark.parametrize(
    "bins",
    [
        [],
        [{"mean_probability": 0.5, "fraction_positive": 0.5, "count": 0}],
        [{"mean_probability": float("nan"), "fraction_positive": 0.5, "count": 1}],
        [
            {
                "mean_probability": 0.5,
                "fraction_positive": 0.5,
                "count": 1,
                "lower_probability": float("nan"),
                "upper_probability": 0.5,
            }
        ],
        [{"mean_probability": 0.5, "fraction_positive": 0.5}],
    ],
)
def test_reliability_diagram_rejects_empty_or_invalid_bins(
    tmp_path: Path, bins: list[dict[str, float]]
) -> None:
    """Drawing invalid summaries would hide an upstream calibration failure."""
    with pytest.raises(ValueError):
        save_reliability_diagram(bins, tmp_path / "invalid.png", "Invalid")


def test_reliability_diagram_does_not_mutate_bin_summaries(tmp_path: Path) -> None:
    """In-place normalization or sorting of caller-owned bins would fail this boundary test."""
    bins = _bins()
    before = [entry.copy() for entry in bins]

    save_reliability_diagram(bins, tmp_path / "immutable.png", "Immutable")

    assert bins == before
