"""Tests for forecasting evaluation metrics, capacity validation, and daylight masking."""

from __future__ import annotations

import numpy as np
import pytest

from forecasting import metrics


def test_deterministic_and_normalized_metrics() -> None:
    """MAE, RMSE, nMAE, and nRMSE compute exact analytical values and validate capacity."""
    y_true = np.array([100.0, 200.0, 300.0, 0.0])
    y_pred = np.array([110.0, 180.0, 330.0, 0.0])
    daylight = np.array([True, True, True, False])

    # All rows: errors [10, 20, 30, 0] -> MAE = 15, RMSE = sqrt(1400/4) = sqrt(350)
    assert metrics.mae(y_true, y_pred) == pytest.approx(15.0)
    assert metrics.rmse(y_true, y_pred) == pytest.approx(np.sqrt(350.0))
    assert metrics.nmae(y_true, y_pred, capacity_kw=1000.0) == pytest.approx(0.015)
    expected_nrmse = np.sqrt(350.0) / 1000.0
    assert metrics.nrmse(y_true, y_pred, capacity_kw=1000.0) == pytest.approx(expected_nrmse)

    # Daylight-only rows: errors [10, 20, 30] -> MAE = 20
    assert metrics.mae(y_true, y_pred, daylight_mask=daylight) == pytest.approx(20.0)

    with pytest.raises(ValueError, match="capacity_kw must be > 0"):
        metrics.nmae(y_true, y_pred, capacity_kw=0.0)
    with pytest.raises(ValueError, match="capacity_kw must be > 0"):
        metrics.nrmse(y_true, y_pred, capacity_kw=-10.0)


def test_skill_score_and_zero_baseline_handling() -> None:
    """Skill score computes 1 - model/baseline and handles zero baseline explicitly."""
    assert metrics.skill_score(10.0, 20.0) == pytest.approx(0.5)
    assert metrics.skill_score(25.0, 20.0) == pytest.approx(-0.25)
    assert metrics.skill_score(0.0, 0.0) == 0.0
    assert metrics.skill_score(5.0, 0.0) == float("-inf")

    with pytest.raises(ValueError):
        metrics.skill_score(-1.0, 10.0)


def test_pinball_loss_and_interval_coverage() -> None:
    """Pinball loss and interval coverage match analytical definitions."""
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 30.0, 35.0])
    # For q=0.5, pinball loss = 0.5 * MAE = 0.5 * (2 + 2 + 0 + 5) / 4 = 1.125
    assert metrics.pinball_loss(y_true, y_pred, quantile=0.5) == pytest.approx(1.125)

    # Asymmetric check at q=0.9: diff = [-2, +2, 0, +5] -> losses = [0.2, 1.8, 0.0, 4.5]
    assert metrics.pinball_loss(y_true, y_pred, quantile=0.9) == pytest.approx(1.625)

    lower = np.array([5.0, 25.0, 25.0, 35.0])
    upper = np.array([15.0, 30.0, 35.0, 45.0])
    # Covered: [True (10 in [5,15]), False (20 not in [25,30]), True, True] -> 0.75
    assert metrics.interval_coverage(y_true, lower, upper) == pytest.approx(0.75)


def test_metrics_reject_nan_and_inf_inputs() -> None:
    """capacity_kw and skill_score errors must reject NaN and infinite values."""
    y_true = np.array([10.0, 20.0])
    y_pred = np.array([12.0, 18.0])

    for bad_cap in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="capacity_kw must be > 0"):
            metrics.nmae(y_true, y_pred, capacity_kw=bad_cap)
        with pytest.raises(ValueError, match="capacity_kw must be > 0"):
            metrics.nrmse(y_true, y_pred, capacity_kw=bad_cap)

    for bad_m, bad_b in (
        (float("nan"), 1.0),
        (1.0, float("nan")),
        (1.0, float("inf")),
        (float("inf"), 1.0),
    ):
        with pytest.raises(ValueError, match="finite"):
            metrics.skill_score(bad_m, bad_b)

    with pytest.raises(ValueError, match="quantile"):
        metrics.pinball_loss(y_true, y_pred, quantile=float("nan"))
