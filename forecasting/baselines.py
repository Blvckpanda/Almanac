"""
baselines.py

Reference forecasting baselines (Persistence and Solar Smart Persistence)
used as non-ML benchmarks and Skill Score denominators.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting import config


def persistence_forecast(series: pd.Series, horizon_steps: int) -> pd.Series:
    """
    Compute naive persistence forecast: y_hat(t + h) = y(t).

    Parameters:
        series (pd.Series): Chronologically ordered target power series.
        horizon_steps (int): Forecast lead time in steps (>= 1).

    Returns:
        pd.Series: Non-mutated persistence forecast aligned to target timestamps,
            with NaN for the initial horizon_steps warm-up rows.

    Assumptions:
        - series is ordered chronologically at uniform cadence.
    """
    if horizon_steps < 1:
        raise ValueError(f"horizon_steps must be >= 1, got {horizon_steps}.")
    return series.copy().astype("float64").shift(horizon_steps)


def smart_persistence_forecast(
    actual: pd.Series,
    clear_sky: pd.Series,
    horizon_steps: int,
    min_clear_sky: float = config.DEFAULT_MIN_CLEARSKY_WM2,
    max_clearsky_index: float = config.DEFAULT_CLEARSKY_INDEX_MAX,
) -> pd.Series:
    """
    Compute solar smart-persistence forecast using a bounded clear-sky index k*.

    Computes k*(t) = clip(actual(t) / clear_sky(t), 0, max_clearsky_index) when
    clear_sky(t) >= min_clear_sky (0.0 otherwise), shifts k* by horizon_steps,
    and projects y_hat(t + h) = k*(t) * clear_sky(t + h).

    Parameters:
        actual (pd.Series): Observed solar power series.
        clear_sky (pd.Series): Clear-sky expected power (or irradiance) series on
            the same scale and index as actual.
        horizon_steps (int): Forecast lead time in steps (>= 1).
        min_clear_sky (float): Minimum clear-sky threshold (> 0) below which
            k* is gated to 0.0 to avoid night/dawn division blowup.
        max_clearsky_index (float): Upper physical bound on k* (> 0).

    Returns:
        pd.Series: Non-mutated smart-persistence forecast aligned to target timestamps.

    Assumptions:
        - actual and clear_sky share an identical index and chronological order.
    """
    if horizon_steps < 1:
        raise ValueError(f"horizon_steps must be >= 1, got {horizon_steps}.")
    if min_clear_sky <= 0.0:
        raise ValueError(f"min_clear_sky must be > 0, got {min_clear_sky}.")
    if max_clearsky_index <= 0.0:
        raise ValueError(f"max_clearsky_index must be > 0, got {max_clearsky_index}.")
    if not actual.index.equals(clear_sky.index):
        raise ValueError("actual and clear_sky must have identical indices.")

    act = actual.copy().astype("float64")
    clr = clear_sky.copy().astype("float64")

    valid_inputs = act.notna() & clr.notna()
    daylight_origin = clr >= min_clear_sky

    k_star = pd.Series(np.nan, index=act.index, dtype="float64")
    k_star.loc[valid_inputs & ~daylight_origin] = 0.0

    active_mask = valid_inputs & daylight_origin
    if active_mask.any():
        ratio = act.loc[active_mask] / clr.loc[active_mask]
        k_star.loc[active_mask] = np.clip(ratio, 0.0, max_clearsky_index)

    k_origin = k_star.shift(horizon_steps)
    forecast = k_origin * clr

    night_target = clr < min_clear_sky
    forecast.loc[night_target & k_origin.notna()] = 0.0
    forecast.name = "smart_persistence_forecast"
    return forecast
