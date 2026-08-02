import numpy as np
import pytest

from trustdepth3d.calibration.direction import infer_risk_direction


def test_infer_risk_direction_preserves_positive_and_negative_train_correlations() -> None:
    """Flipping either non-weak train direction must fail this calibration gate test."""
    positive = infer_risk_direction(np.arange(6.0), np.arange(6.0), "train")
    negative = infer_risk_direction(np.arange(6.0), np.arange(5.0, -1.0, -1.0), "train")

    assert (positive.multiplier, positive.spearman_rho, positive.samples, positive.weak_direction) == (
        1,
        pytest.approx(1.0),
        6,
        False,
    )
    assert (negative.multiplier, negative.spearman_rho, negative.samples, negative.weak_direction) == (
        -1,
        pytest.approx(-1.0),
        6,
        False,
    )


def test_infer_risk_direction_forces_positive_for_weak_rho(monkeypatch: pytest.MonkeyPatch) -> None:
    """A train rho below abs(0.02) must be recorded as weak and use +1."""
    from trustdepth3d.calibration import direction

    monkeypatch.setattr(direction.stats, "spearmanr", lambda *_: (0.019, 0.7))

    actual = infer_risk_direction(np.arange(4.0), np.arange(4.0), "train")

    assert actual.multiplier == 1
    assert actual.weak_direction is True
    assert actual.spearman_rho == pytest.approx(0.019)
    assert actual.p_value == pytest.approx(0.7)


@pytest.mark.parametrize("rho, expected_multiplier", [(0.02, 1), (-0.02, -1)])
def test_infer_risk_direction_keeps_exact_weak_boundary(monkeypatch: pytest.MonkeyPatch, rho: float, expected_multiplier: int) -> None:
    """Treating exactly abs(0.02) as weak changes the pre-registered fallback rule."""
    from trustdepth3d.calibration import direction

    monkeypatch.setattr(direction.stats, "spearmanr", lambda *_: (rho, 0.7))

    actual = infer_risk_direction(np.arange(4.0), np.arange(4.0), "train")

    assert actual.multiplier == expected_multiplier
    assert actual.weak_direction is False


def test_infer_risk_direction_rejects_non_train_before_calling_correlation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Debug, validation, and test samples must never be consumed by the direction gate."""
    from trustdepth3d.calibration import direction

    monkeypatch.setattr(direction.stats, "spearmanr", lambda *_: (_ for _ in ()).throw(AssertionError("must not correlate")))

    with pytest.raises(ValueError, match="risk direction may only be inferred from train split"):
        infer_risk_direction(np.arange(2.0), np.arange(2.0), "debug")


def test_infer_risk_direction_rejects_constant_input_before_correlation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Undefined constant correlations must not leak SciPy warnings into the audit workflow."""
    from trustdepth3d.calibration import direction

    monkeypatch.setattr(direction.stats, "spearmanr", lambda *_: (_ for _ in ()).throw(AssertionError("must not correlate constants")))

    with pytest.raises(ValueError, match="constant"):
        infer_risk_direction(np.ones(3), np.arange(3.0), "train")


@pytest.mark.parametrize(
    "scores, errors",
    [
        (np.ones(2), np.ones(3)),
        (np.array([]), np.array([])),
        (np.array([[1.0]]), np.array([[1.0]])),
        (np.array([1.0, np.nan]), np.array([1.0, 2.0])),
        (np.ones(3), np.ones(3)),
    ],
)
def test_infer_risk_direction_rejects_invalid_or_constant_inputs(scores: np.ndarray, errors: np.ndarray) -> None:
    """The gate must reject malformed and undefined Spearman inputs rather than invent a direction."""
    with pytest.raises(ValueError):
        infer_risk_direction(scores, errors, "train")
