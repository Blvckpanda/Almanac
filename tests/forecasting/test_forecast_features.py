"""Tests for cyclical time, circular wind direction, zero-leakage lags, and clear-sky features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecasting import config, features


def test_circular_wind_direction_continuity() -> None:
    """359 deg and 1 deg must map close together in (sin, cos) space, preserving NaN."""
    df = pd.DataFrame(
        {
            config.CANONICAL_WIND_DIR_DEG: [359.0, 1.0, 180.0, np.nan],
        }
    )
    orig = df.copy()
    out = features.add_circular_wind_features(df)
    pd.testing.assert_frame_equal(df, orig)

    dist_wrap = np.hypot(
        out.loc[0, "wind_dir_sin"] - out.loc[1, "wind_dir_sin"],
        out.loc[0, "wind_dir_cos"] - out.loc[1, "wind_dir_cos"],
    )
    assert dist_wrap < 0.05
    assert np.isnan(out.loc[3, "wind_dir_sin"])
    assert np.isnan(out.loc[3, "wind_dir_cos"])


def test_lag_and_rolling_features_zero_leakage_and_group_isolation() -> None:
    """Lags and rolling windows must shift by >= horizon_steps and never cross groups."""
    df = pd.DataFrame(
        {
            config.CANONICAL_PLANT_ID: ["P1"] * 8 + ["P1"] * 8,
            config.CANONICAL_ASSET_ID: ["A1"] * 8 + ["A2"] * 8,
            config.CANONICAL_TARGET_POWER_KW: [
                10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0,
                100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0,
            ],
            config.CANONICAL_WIND_SPEED_MS: list(range(1, 17)),
        }
    )
    horizon = 3
    out = features.add_lag_and_rolling_features(
        df,
        horizon_steps=horizon,
        lag_offsets=(0, 1),
        rolling_windows=(2,),
        exogenous_cols=(config.CANONICAL_WIND_SPEED_MS,),
        group_cols=[config.CANONICAL_PLANT_ID, config.CANONICAL_ASSET_ID],
    )

    # For asset A1 at index 3 (value=40), lag_3 must equal index 0 (value=10), not 30 or 40
    assert out.loc[3, f"{config.CANONICAL_TARGET_POWER_KW}_lag_3"] == 10.0
    assert np.isnan(out.loc[2, f"{config.CANONICAL_TARGET_POWER_KW}_lag_3"])

    # For asset A1 at index 4 (value=50), rolling mean(2) on shifted(3) uses [10, 20] -> 15.0
    assert out.loc[4, f"{config.CANONICAL_TARGET_POWER_KW}_roll_mean_2"] == pytest.approx(15.0)

    # For asset A2 at start index 8..10, lag_3 must be NaN (never leaked from A1)
    assert out.loc[8:10, f"{config.CANONICAL_TARGET_POWER_KW}_lag_3"].isna().all()
    assert out.loc[11, f"{config.CANONICAL_TARGET_POWER_KW}_lag_3"] == 100.0

    # Negative lag offset or horizon < 1 must raise ValueError
    with pytest.raises(ValueError, match="horizon_steps"):
        features.add_lag_and_rolling_features(df, horizon_steps=0)
    with pytest.raises(ValueError, match="Lag offset"):
        features.add_lag_and_rolling_features(df, horizon_steps=2, lag_offsets=(-1,))


def test_cyclical_time_and_clear_sky_profile() -> None:
    """Cyclical time wraps cleanly at midnight and clear-sky profile is zero at night."""
    ts = pd.to_datetime(
        ["2024-06-21 00:00:00", "2024-06-21 12:00:00", "2024-06-21 23:59:59"],
        utc=True,
    )
    df = pd.DataFrame({config.CANONICAL_TIMESTAMP: ts})
    timed = features.add_cyclical_time_features(df)

    # 00:00 and 23:59:59 are nearly identical in (hour_sin, hour_cos)
    assert abs(timed.loc[0, "hour_cos"] - timed.loc[2, "hour_cos"]) < 1e-4
    assert abs(timed.loc[0, "hour_sin"] - timed.loc[2, "hour_sin"]) < 1e-3

    clr = features.compute_clear_sky_profile(df)
    assert clr.iloc[0] == 0.0
    assert clr.iloc[1] > 900.0
    assert clr.iloc[2] == 0.0


def test_build_feature_matrix_sorts_unsorted_timestamps_without_leakage() -> None:
    """Direct calls to features.py with reverse-sorted frames must never leak future targets."""
    ts = pd.date_range("2025-01-01 00:00", periods=10, freq="15min", tz="UTC")
    ordered = pd.DataFrame(
        {
            config.CANONICAL_TIMESTAMP: ts,
            config.CANONICAL_PLANT_ID: ["P1"] * 10,
            config.CANONICAL_ASSET_ID: ["INV_1"] * 10,
            config.CANONICAL_TARGET_POWER_KW: [100.0 + float(i) for i in range(10)],
        }
    )
    reversed_df = ordered.iloc[::-1].reset_index(drop=True)
    reversed_copy = reversed_df.copy()

    featured, _ = features.build_feature_matrix(
        reversed_df,
        schema_name="solar",
        horizon_steps=2,
        group_cols=[config.CANONICAL_PLANT_ID, config.CANONICAL_ASSET_ID],
    )
    pd.testing.assert_frame_equal(reversed_df, reversed_copy)

    # First chronological row (t[0]) must have NaN lag_2; t[2] must have t[0]'s power (100.0)
    assert featured[config.CANONICAL_TIMESTAMP].is_monotonic_increasing
    assert np.isnan(featured.loc[0, f"{config.CANONICAL_TARGET_POWER_KW}_lag_2"])
    assert featured.loc[2, f"{config.CANONICAL_TARGET_POWER_KW}_lag_2"] == 100.0

    # Direct add_lag_and_rolling_features also sorts deterministically by group + timestamp
    lagged = features.add_lag_and_rolling_features(
        reversed_df,
        horizon_steps=2,
        group_cols=[config.CANONICAL_PLANT_ID, config.CANONICAL_ASSET_ID],
    )
    assert lagged[config.CANONICAL_TIMESTAMP].is_monotonic_increasing
    assert np.isnan(lagged.loc[0, f"{config.CANONICAL_TARGET_POWER_KW}_lag_2"])
    assert lagged.loc[2, f"{config.CANONICAL_TARGET_POWER_KW}_lag_2"] == 100.0

    # Interleaved groups without timestamp_col and with duplicate index never misalign rolling stats
    interleaved = pd.DataFrame(
        {
            config.CANONICAL_PLANT_ID: ["P1", "P2", "P1", "P2", "P1", "P2"],
            config.CANONICAL_TARGET_POWER_KW: [10.0, 100.0, 20.0, 200.0, 30.0, 300.0],
        },
        index=[0, 0, 0, 0, 0, 0],
    )
    rolled = features.add_lag_and_rolling_features(
        interleaved,
        horizon_steps=1,
        lag_offsets=(0,),
        rolling_windows=(2,),
        group_cols=[config.CANONICAL_PLANT_ID],
    )
    assert np.isnan(rolled.loc[1, f"{config.CANONICAL_TARGET_POWER_KW}_roll_mean_2"])
    assert rolled.loc[4, f"{config.CANONICAL_TARGET_POWER_KW}_roll_mean_2"] == pytest.approx(15.0)
    assert rolled.loc[5, f"{config.CANONICAL_TARGET_POWER_KW}_roll_mean_2"] == pytest.approx(150.0)
