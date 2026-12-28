"""Shared pytest fixtures for energy-generation-forecasting tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecasting import config


@pytest.fixture
def synthetic_wind_raw_df() -> pd.DataFrame:
    """Return a realistic 10-minute wind SCADA DataFrame matching dashboard columns."""
    rng = np.random.default_rng(42)
    n_rows = 120
    timestamps = pd.date_range("2024-01-01 00:00", periods=n_rows, freq="10min")
    wind_speed = 6.0 + 3.0 * np.sin(np.linspace(0, 6 * np.pi, n_rows)) + rng.normal(0, 0.3, n_rows)
    wind_speed = np.clip(wind_speed, 0.0, 25.0)
    theoretical = np.clip(20.0 * (wind_speed ** 2), 0.0, 3600.0)
    active_power = np.clip(theoretical * 0.92 + rng.normal(0, 25.0, n_rows), 0.0, 3600.0)
    wind_dir = (np.linspace(340.0, 390.0, n_rows)) % 360.0

    return pd.DataFrame(
        {
            config.COL_DATETIME: timestamps.strftime(config.DATE_FORMAT),
            config.COL_ACTIVE_POWER: active_power,
            config.COL_WIND_SPEED: wind_speed,
            config.COL_THEORETICAL: theoretical,
            config.COL_WIND_DIRECTION: wind_dir,
        }
    )


@pytest.fixture
def synthetic_solar_weather_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return realistic 15-minute solar generation and weather DataFrames."""
    rng = np.random.default_rng(7)
    n_steps = 96
    timestamps = pd.date_range("2024-06-15 00:00", periods=n_steps, freq="15min")
    hours = timestamps.hour + timestamps.minute / 60.0
    diurnal = np.where((hours >= 6.0) & (hours <= 18.0), np.sin(np.pi * (hours - 6.0) / 12.0), 0.0)
    irradiation_kwm2 = np.clip(0.95 * diurnal + rng.normal(0, 0.02, n_steps), 0.0, 1.2)
    ambient_temp = 20.0 + 8.0 * diurnal
    module_temp = ambient_temp + 20.0 * irradiation_kwm2

    gen_rows: list[dict] = []
    for inv_idx, inv_id in enumerate(("INV_A", "INV_B")):
        scale = 1.0 if inv_idx == 0 else 0.95
        raw_ac = 500.0 * irradiation_kwm2 * scale + rng.normal(0, 5.0, n_steps)
        ac_power = np.clip(raw_ac, 0.0, None)
        ac_power = np.where(irradiation_kwm2 < 0.02, 0.0, ac_power)
        dc_power = ac_power * 1.05 * 10.0  # 10x DC scale like Kaggle Plant 1
        daily_yield = np.cumsum(ac_power * 0.25)
        total_yield = 10000.0 + daily_yield
        for i in range(n_steps):
            gen_rows.append(
                {
                    config.COL_SOLAR_DATETIME: timestamps[i].strftime(config.SOLAR_DATE_FORMAT),
                    config.COL_PLANT_ID: 4135001,
                    config.COL_SOURCE_KEY: inv_id,
                    config.COL_DC_POWER: float(dc_power[i]),
                    config.COL_AC_POWER: float(ac_power[i]),
                    config.COL_DAILY_YIELD: float(daily_yield[i]),
                    config.COL_TOTAL_YIELD: float(total_yield[i]),
                }
            )

    weather_df = pd.DataFrame(
        {
            config.COL_SOLAR_DATETIME: timestamps.strftime(config.ISO_DATE_FORMAT),
            config.COL_PLANT_ID: 4135001,
            config.COL_SOURCE_KEY: "WEATHER_SENSOR_1",
            config.COL_AMBIENT_TEMPERATURE: ambient_temp,
            config.COL_MODULE_TEMPERATURE: module_temp,
            config.COL_IRRADIATION: irradiation_kwm2,
        }
    )
    return pd.DataFrame(gen_rows), weather_df
