"""Tests for strict per-file datetime parsing, solar_weather join, and canonical conversion."""

from __future__ import annotations

import pandas as pd
import pytest

from forecasting import config, ingest


def test_parse_strict_timestamps_accepts_alternate_and_rejects_mixed() -> None:
    """Strict parser accepts a uniform alternate format and rejects mixed-format rows."""
    iso_df = pd.DataFrame(
        {
            config.COL_DATETIME: ["2024-01-01 00:00:00", "2024-01-01 00:10:00"],
            "val": [1.0, 2.0],
        }
    )
    logs: list[str] = []
    parsed = ingest.parse_strict_timestamps(
        iso_df,
        datetime_col=config.COL_DATETIME,
        date_format=config.DATE_FORMAT,
        alternate_date_formats=[config.ISO_DATE_FORMAT],
        role="wind",
        log=logs.append,
    )
    assert pd.api.types.is_datetime64_any_dtype(parsed[config.COL_DATETIME])
    assert any("alternate format" in msg for msg in logs)
    assert isinstance(iso_df.loc[0, config.COL_DATETIME], str)  # non-mutating

    mixed_df = pd.DataFrame(
        {
            config.COL_DATETIME: ["01 01 2024 00:00", "2024-01-01 00:10:00"],
        }
    )
    with pytest.raises(ValueError, match="format='mixed'"):
        ingest.parse_strict_timestamps(
            mixed_df,
            datetime_col=config.COL_DATETIME,
            date_format=config.DATE_FORMAT,
            alternate_date_formats=[config.ISO_DATE_FORMAT],
        )


def test_solar_weather_join_scaling_and_non_mutation(
    synthetic_solar_weather_raw: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Verify solar_weather (PLANT_ID, DATE_TIME) join, IRRADIATION scaling, and dc_scale."""
    gen_df, wx_df = synthetic_solar_weather_raw
    wx_with_neg = wx_df.copy()
    wx_with_neg.loc[0, config.COL_IRRADIATION] = -0.05

    gen_orig = gen_df.copy()
    wx_orig = wx_with_neg.copy()

    merged = ingest.merge_solar_weather(gen_df, wx_with_neg, schema_name="solar_weather")
    pd.testing.assert_frame_equal(gen_df, gen_orig)
    pd.testing.assert_frame_equal(wx_with_neg, wx_orig)

    # First interval across both inverters had negative irradiation -> NaN
    min_dt = merged[config.COL_SOLAR_DATETIME].min()
    first_ts_rows = merged[merged[config.COL_SOLAR_DATETIME] == min_dt]
    assert first_ts_rows[config.COL_IRRADIATION].isna().all()
    assert merged[config.COL_IRRADIATION].max() > 500.0  # converted from kW/m2 to W/m2

    canonical = ingest.to_canonical_frame(merged, schema_name="solar_weather", dc_scale=0.1)
    assert canonical[config.CANONICAL_TIMESTAMP].dt.tz is not None
    assert str(canonical[config.CANONICAL_TIMESTAMP].dt.tz) == "UTC"
    assert canonical[config.CANONICAL_IRRADIANCE_WM2].max() > 500.0

    # Check dc_scale=0.1 applied: DC should be ~1.05x AC rather than ~10.5x AC
    daylight = canonical[canonical[config.CANONICAL_TARGET_POWER_KW] > 100.0]
    dc_col = daylight[config.CANONICAL_DC_POWER_KW]
    ac_col = daylight[config.CANONICAL_TARGET_POWER_KW]
    ratio = (dc_col / ac_col).median()
    assert 0.9 < ratio < 1.2


def test_wind_to_canonical_frame(synthetic_wind_raw_df: pd.DataFrame) -> None:
    """Wind SCADA converts cleanly to canonical UTC frame without mutating input."""
    orig = synthetic_wind_raw_df.copy()
    canonical = ingest.to_canonical_frame(synthetic_wind_raw_df, schema_name="wind")
    pd.testing.assert_frame_equal(synthetic_wind_raw_df, orig)

    assert config.CANONICAL_TIMESTAMP in canonical.columns
    assert config.CANONICAL_TARGET_POWER_KW in canonical.columns
    assert config.CANONICAL_WIND_SPEED_MS in canonical.columns
    assert config.CANONICAL_WIND_DIR_DEG in canonical.columns
    assert len(canonical) == len(synthetic_wind_raw_df)
