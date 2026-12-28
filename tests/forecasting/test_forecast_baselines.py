"""Tests for persistence and solar smart-persistence baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecasting import baselines


def test_persistence_forecast_shifts_and_does_not_mutate() -> None:
    """Persistence shifts values forward by horizon_steps without mutating input."""
    s = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    orig = s.copy()
    pred = baselines.persistence_forecast(s, horizon_steps=2)

    pd.testing.assert_series_equal(s, orig)
    assert pred.iloc[:2].isna().all()
    assert pred.iloc[2:].tolist() == [10.0, 20.0, 30.0]

    with pytest.raises(ValueError, match="horizon_steps"):
        baselines.persistence_forecast(s, horizon_steps=0)


def test_smart_persistence_clearsky_scaling_and_night_gating() -> None:
    """Smart persistence scales bounded k* by target clear-sky and gates low irradiance."""
    idx = pd.date_range("2024-06-15 04:00", periods=6, freq="1h", tz="UTC")
    # Night (04:00, 05:00), dawn (06:00), morning (07:00), noon (08:00), huge spike at 07:00
    clear_sky = pd.Series([0.0, 10.0, 200.0, 400.0, 800.0, 0.0], index=idx)
    actual = pd.Series([0.0, 50.0, 100.0, 800.0, 400.0, 0.0], index=idx)

    pred = baselines.smart_persistence_forecast(
        actual=actual,
        clear_sky=clear_sky,
        horizon_steps=1,
        min_clear_sky=50.0,
        max_clearsky_index=1.5,
    )

    assert np.isnan(pred.iloc[0])
    # 04:00 clear_sky=0 -> k*=0 -> 05:00 forecast=0.0
    assert pred.iloc[1] == 0.0
    # 05:00 clear_sky=10 < min_clear_sky(50) -> k*=0 (gated, not 50/10=5x200!) -> 06:00 forecast=0.0
    assert pred.iloc[2] == 0.0
    # 06:00 k*=100/200=0.5 -> 07:00 forecast = 0.5 * 400 = 200.0
    assert pred.iloc[3] == pytest.approx(200.0)
    # 07:00 raw ratio 800/400=2.0 clipped to 1.5 -> 08:00 forecast = 1.5 * 800 = 1200.0
    assert pred.iloc[4] == pytest.approx(1200.0)
    # 09:00 night target (clear_sky=0 < 50) -> 0.0
    assert pred.iloc[5] == 0.0
