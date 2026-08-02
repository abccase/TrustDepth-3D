from __future__ import annotations

import os
import tempfile
from numbers import Real
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_REQUIRED_BIN_KEYS = (
    "mean_probability",
    "fraction_positive",
    "count",
    "lower_probability",
    "upper_probability",
)


def _validated_bin_values(bins: list[dict[str, float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not bins:
        raise ValueError("bins must be non-empty")
    probabilities: list[float] = []
    fractions: list[float] = []
    counts: list[float] = []
    previous_upper: float | None = None
    previous_mean: float | None = None
    for entry in bins:
        if not all(key in entry for key in _REQUIRED_BIN_KEYS):
            raise ValueError("bins missing required values")
        probability_values = [
            entry["mean_probability"],
            entry["fraction_positive"],
            entry["lower_probability"],
            entry["upper_probability"],
        ]
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in probability_values):
            raise ValueError("bin values must be finite real numbers")
        if not all(np.isfinite(value) for value in probability_values):
            raise ValueError("bin values must be finite real numbers")
        if not all(0.0 <= value <= 1.0 for value in probability_values):
            raise ValueError("bin probabilities must be within [0, 1]")
        count = entry["count"]
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count <= 0:
            raise ValueError("bin counts must be positive integers")
        mean_probability = float(entry["mean_probability"])
        lower_probability = float(entry["lower_probability"])
        upper_probability = float(entry["upper_probability"])
        if not lower_probability <= mean_probability <= upper_probability:
            raise ValueError("bin bounds must contain mean_probability")
        if (
            previous_upper is not None
            and (previous_upper > lower_probability or previous_mean is not None and previous_mean > mean_probability)
        ):
            raise ValueError("bins must be in non-decreasing probability order")
        probabilities.append(mean_probability)
        fractions.append(float(entry["fraction_positive"]))
        counts.append(float(count))
        previous_upper = upper_probability
        previous_mean = mean_probability
    return (
        np.asarray(probabilities, dtype=np.float64),
        np.asarray(fractions, dtype=np.float64),
        np.asarray(counts, dtype=np.float64),
    )


def _temporary_output_path(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{output_path.stem}.", suffix=".png.tmp", dir=output_path.parent, delete=False
    ) as temporary:
        return Path(temporary.name)


def save_reliability_diagram(
    bins: list[dict[str, float]],
    output_path: Path,
    title: str,
) -> None:
    """Atomically save a fresh reliability diagram from equal-frequency bin summaries."""
    path = Path(output_path)
    if path.exists() or path.is_symlink():
        raise ValueError("output path must be fresh")
    probabilities, fractions, counts = _validated_bin_values(bins)

    figure, axis = plt.subplots(figsize=(6, 6))
    temporary_path: Path | None = None
    try:
        axis.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="black", label="Perfect calibration")
        axis.scatter(probabilities, fractions, s=30.0 * counts / counts.min(), alpha=0.8)
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_xlabel("Mean predicted bad-depth probability")
        axis.set_ylabel("Observed bad-depth frequency")
        axis.set_title(title)
        temporary_path = _temporary_output_path(path)
        figure.tight_layout()
        figure.savefig(temporary_path, dpi=150, format="png")
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    finally:
        plt.close(figure)


def save_sparsification_curve(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: Path,
    title: str,
) -> None:
    """Atomically save a fresh four-method risk-coverage sparsification plot."""
    path = Path(output_path)
    if path.exists() or path.is_symlink():
        raise ValueError("output path must be fresh")
    required = ("random", "raw", "percentile", "oracle")
    if set(curves) != set(required):
        raise ValueError("curves must contain exactly random, raw, percentile, oracle")
    validated: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in required:
        pair = curves[name]
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError(f"{name} curve must be a coverage/risk tuple")
        coverage, risk = pair
        if not isinstance(coverage, np.ndarray) or not isinstance(risk, np.ndarray):
            raise TypeError(f"{name} curve arrays must be NumPy arrays")
        if coverage.ndim != 1 or risk.ndim != 1 or coverage.shape != risk.shape or coverage.size == 0:
            raise ValueError(f"{name} curve arrays must be aligned and non-empty")
        if not np.isfinite(coverage).all() or not np.isfinite(risk).all():
            raise ValueError(f"{name} curve arrays must be finite")
        if np.any((coverage <= 0.0) | (coverage > 1.0)) or np.any(risk < 0.0):
            raise ValueError(f"{name} curve values are outside the selective protocol range")
        if np.any(np.diff(coverage) < 0.0):
            raise ValueError(f"{name} coverage must be non-decreasing")
        validated[name] = (coverage.astype(np.float64, copy=False), risk.astype(np.float64, copy=False))

    figure, axis = plt.subplots(figsize=(7, 5))
    temporary_path: Path | None = None
    try:
        for name in required:
            coverage, risk = validated[name]
            axis.plot(1.0 - coverage[::-1], risk[::-1], label=name, linewidth=2.5 if name == "oracle" else 1.5)
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel("Removal fraction")
        axis.set_ylabel("Retained absolute log error")
        axis.set_title(title)
        axis.legend()
        temporary_path = _temporary_output_path(path)
        figure.tight_layout()
        figure.savefig(temporary_path, dpi=150, format="png")
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    finally:
        plt.close(figure)
