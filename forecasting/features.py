"""
features.py

Leakage-safe feature engineering for wind and solar forecasting:
cyclical calendar features, circular wind direction (sin/cos),
horizon-shifted lags and rolling statistics, and clear-sky physical hooks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting import config


def add_cyclical_time_features(
    df: pd.DataFrame,
    timestamp_col: str = config.CANONICAL_TIMESTAMP,
) -> pd.DataFrame:
    """
    Add cyclical sin/cos encodings of hour-of-day and day-of-year.

    Parameters:
        df (pd.DataFrame): Input DataFrame containing a datetime64 column.
        timestamp_col (str): Name of the timestamp column.

    Returns:
        pd.DataFrame: Non-mutated copy with hour_sin, hour_cos, doy_sin, doy_cos.

    Assumptions:
        - timestamp_col is already parsed as datetime64.
    """
    if timestamp_col not in df.columns:
        raise ValueError(f"Missing timestamp column '{timestamp_col}'.")

    work = df.copy()
    ts = work[timestamp_col]
    if not pd.api.types.is_datetime64_any_dtype(ts):
        raise ValueError(f"Column '{timestamp_col}' must be datetime64.")

    utc_ts = ts.dt.tz_convert("UTC") if ts.dt.tz is not None else ts
    hour_frac = (
        utc_ts.dt.hour.astype("float64")
        + utc_ts.dt.minute.astype("float64") / 60.0
        + utc_ts.dt.second.astype("float64") / 3600.0
    )
    hour_angle = 2.0 * np.pi * hour_frac / 24.0
    doy_angle = 2.0 * np.pi * utc_ts.dt.dayofyear.astype("float64") / 365.25

    work["hour_sin"] = np.sin(hour_angle)
    work["hour_cos"] = np.cos(hour_angle)
    work["doy_sin"] = np.sin(doy_angle)
    work["doy_cos"] = np.cos(doy_angle)
    return work


def add_circular_wind_features(
    df: pd.DataFrame,
    direction_col: str = config.CANONICAL_WIND_DIR_DEG,
) -> pd.DataFrame:
    """
    Encode circular wind direction in degrees as unit-circle sin/cos components.

    Avoids the 0 deg / 360 deg discontinuity that breaks tree splits and linear
    interpolation on raw degree values.

    Parameters:
        df (pd.DataFrame): Input DataFrame.
        direction_col (str): Wind direction column in degrees.

    Returns:
        pd.DataFrame: Non-mutated copy with wind_dir_sin and wind_dir_cos if
            direction_col is present.

    Assumptions:
        - direction_col values are in degrees (0-360); NaNs remain NaN.
    """
    work = df.copy()
    if direction_col not in work.columns:
        return work

    radians = np.deg2rad(pd.to_numeric(work[direction_col], errors="coerce").astype("float64"))
    work["wind_dir_sin"] = np.sin(radians)
    work["wind_dir_cos"] = np.cos(radians)
    return work


def add_lag_and_rolling_features(
    df: pd.DataFrame,
    horizon_steps: int,
    target_col: str = config.CANONICAL_TARGET_POWER_KW,
    lag_offsets: tuple[int, ...] = config.DEFAULT_LAG_OFFSETS,
    rolling_windows: tuple[int, ...] = config.DEFAULT_ROLLING_WINDOWS,
    exogenous_cols: list[str] | tuple[str, ...] = (),
    group_cols: list[str] | None = None,
    timestamp_col: str = config.CANONICAL_TIMESTAMP,
) -> pd.DataFrame:
    """
    Create strictly causal lag and rolling features shifted by >= horizon_steps.

    Deterministically sorts by group_cols + [timestamp_col] (when timestamp_col is
    present) before shifting so unsorted caller frames never leak future values.
    Row index tau represents target time (t + horizon_steps), so all historical
    observations available at forecast origin t are shifted forward by at least
    horizon_steps. This prevents any target-interval leakage.

    Parameters:
        df (pd.DataFrame): Input DataFrame (sorted deterministically if timestamp_col
            is present).
        horizon_steps (int): Forecast lead time in steps (>= 1).
        target_col (str): Target power column name.
        lag_offsets (tuple[int, ...]): Non-negative offsets added to horizon_steps
            (e.g. offset=0 creates lag_{horizon_steps}).
        rolling_windows (tuple[int, ...]): Rolling window sizes computed strictly on
            series shifted by horizon_steps.
        exogenous_cols (list[str] | tuple[str, ...]): Observed SCADA covariate columns
            to lag by horizon_steps (skipping missing columns).
        group_cols (list[str] | None): Optional grouping columns (e.g. ['plant_id',
            'asset_id']) so lags never cross asset boundaries.
        timestamp_col (str): Timestamp column used for chronological sorting when present.

    Returns:
        pd.DataFrame: Non-mutated copy with lagged and rolling feature columns.

    Assumptions:
        - Every offset in lag_offsets is >= 0 and every window in rolling_windows >= 1.
    """
    if horizon_steps < 1:
        raise ValueError(f"horizon_steps must be >= 1, got {horizon_steps}.")
    if target_col not in df.columns:
        raise ValueError(f"Missing target column '{target_col}'.")
    for offset in lag_offsets:
        if offset < 0:
            raise ValueError(
                f"Lag offset must be >= 0 to guarantee shift >= horizon_steps; got {offset}."
            )
    for window in rolling_windows:
        if window < 1:
            raise ValueError(f"Rolling window size must be >= 1, got {window}.")

    work = df.copy()
    valid_groups = [col for col in (group_cols or []) if col in work.columns]
    if timestamp_col in work.columns:
        sort_cols = [*valid_groups, timestamp_col]
        work = work.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    else:
        work = work.reset_index(drop=True)

    def _shift_series(series: pd.Series, steps: int) -> pd.Series:
        if valid_groups:
            return series.groupby(
                [work[col] for col in valid_groups], sort=False
            ).shift(steps)
        return series.shift(steps)

    for offset in lag_offsets:
        lag_steps = horizon_steps + offset
        work[f"{target_col}_lag_{lag_steps}"] = _shift_series(work[target_col], lag_steps)

    base_shifted = _shift_series(work[target_col], horizon_steps)
    for window in rolling_windows:
        if valid_groups:
            grouped_roll = base_shifted.groupby(
                [work[col] for col in valid_groups], sort=False
            ).rolling(window=window, min_periods=1)
            work[f"{target_col}_roll_mean_{window}"] = grouped_roll.mean().reset_index(
                level=list(range(len(valid_groups))), drop=True
            )
            grouped_std = base_shifted.groupby(
                [work[col] for col in valid_groups], sort=False
            ).rolling(window=window, min_periods=2)
            work[f"{target_col}_roll_std_{window}"] = grouped_std.std().reset_index(
                level=list(range(len(valid_groups))), drop=True
            )
        else:
            work[f"{target_col}_roll_mean_{window}"] = base_shifted.rolling(
                window=window, min_periods=1
            ).mean()
            work[f"{target_col}_roll_std_{window}"] = base_shifted.rolling(
                window=window, min_periods=2
            ).std()

    for col in exogenous_cols:
        if col in work.columns:
            work[f"{col}_lag_{horizon_steps}"] = _shift_series(work[col], horizon_steps)

    return work


def compute_clear_sky_profile(
    df: pd.DataFrame,
    latitude: float | None = None,
    longitude: float | None = None,
    altitude_m: float = 0.0,
    timestamp_col: str = config.CANONICAL_TIMESTAMP,
    peak_ghi_wm2: float = config.DEFAULT_PEAK_CLEARSKY_WM2,
) -> pd.Series:
    """
    Compute deterministic clear-sky irradiance (W/m2) for solar forecasting hooks.

    Uses pvlib.location.Location.get_clearsky when pvlib is installed and
    latitude/longitude are supplied. Falls back to a deterministic smooth
    diurnal clear-sky envelope when pvlib or site coordinates are unavailable.

    Parameters:
        df (pd.DataFrame): DataFrame containing timestamp_col.
        latitude (float | None): Site latitude in degrees.
        longitude (float | None): Site longitude in degrees.
        altitude_m (float): Site elevation in meters.
        timestamp_col (str): Name of the UTC timestamp column.
        peak_ghi_wm2 (float): Peak daytime envelope irradiance in W/m2 for fallback.

    Returns:
        pd.Series: Non-negative clear-sky irradiance series aligned to df.index.

    Assumptions:
        - timestamp_col is datetime64 (UTC or naive treated as UTC).
    """
    if timestamp_col not in df.columns:
        raise ValueError(f"Missing timestamp column '{timestamp_col}'.")

    ts = df[timestamp_col]
    if not pd.api.types.is_datetime64_any_dtype(ts):
        raise ValueError(f"Column '{timestamp_col}' must be datetime64.")

    utc_index = pd.DatetimeIndex(ts)
    if utc_index.tz is None:
        utc_index = utc_index.tz_localize("UTC")
    else:
        utc_index = utc_index.tz_convert("UTC")

    if latitude is not None and longitude is not None:
        try:
            from pvlib.location import Location

            loc = Location(latitude=latitude, longitude=longitude, altitude=altitude_m)
            clearsky = loc.get_clearsky(utc_index)
            ghi = np.clip(clearsky["ghi"].to_numpy(dtype="float64"), 0.0, None)
            return pd.Series(ghi, index=df.index, name=config.CANONICAL_CLEARSKY_GHI_WM2)
        except ImportError:
            pass

    lon_offset_hours = (longitude / 15.0) if longitude is not None else 0.0
    solar_hour = (
        utc_index.hour.to_numpy(dtype="float64")
        + utc_index.minute.to_numpy(dtype="float64") / 60.0
        + lon_offset_hours
    ) % 24.0
    daylight = (solar_hour >= 6.0) & (solar_hour <= 18.0)
    envelope = np.where(
        daylight,
        peak_ghi_wm2 * np.sin(np.pi * (solar_hour - 6.0) / 12.0),
        0.0,
    )
    envelope = np.clip(envelope, 0.0, None)
    return pd.Series(envelope, index=df.index, name=config.CANONICAL_CLEARSKY_GHI_WM2)


def build_feature_matrix(
    df: pd.DataFrame,
    schema_name: str,
    horizon_steps: int,
    latitude: float | None = None,
    longitude: float | None = None,
    altitude_m: float = 0.0,
    group_cols: list[str] | None = None,
    timestamp_col: str = config.CANONICAL_TIMESTAMP,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build the full leakage-safe feature DataFrame and return feature column names.

    Deterministically sorts by group_cols + [timestamp_col] before engineering
    features so unsorted caller DataFrames never leak future values.

    Parameters:
        df (pd.DataFrame): Canonical UTC DataFrame.
        schema_name (str): Registered schema name in config.SCHEMA_REGISTRY.
        horizon_steps (int): Forecast lead time in cadence steps (>= 1).
        latitude (float | None): Optional site latitude for clear-sky physics.
        longitude (float | None): Optional site longitude for clear-sky physics.
        altitude_m (float): Optional site elevation in meters.
        group_cols (list[str] | None): Optional asset grouping columns.
        timestamp_col (str): Timestamp column name for chronological sorting.

    Returns:
        tuple[pd.DataFrame, list[str]]: (featured_df, feature_columns).

    Assumptions:
        - timestamp_col is present and datetime64.
    """
    cfg = config.get_schema_config(schema_name)
    work = add_cyclical_time_features(df, timestamp_col=timestamp_col)
    valid_groups = [col for col in (group_cols or []) if col in work.columns]
    work = work.sort_values([*valid_groups, timestamp_col], kind="mergesort").reset_index(
        drop=True
    )
    work = add_circular_wind_features(work)

    exogenous_cols = list(cfg.get("exogenous_feature_cols", []))
    if "wind_dir_sin" in work.columns and "wind_dir_cos" in work.columns:
        exogenous_cols.extend(["wind_dir_sin", "wind_dir_cos"])

    feature_cols: list[str] = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]

    if cfg["asset_type"] == "solar":
        work[config.CANONICAL_CLEARSKY_GHI_WM2] = compute_clear_sky_profile(
            work,
            latitude=latitude,
            longitude=longitude,
            altitude_m=altitude_m,
            timestamp_col=timestamp_col,
        )
        feature_cols.append(config.CANONICAL_CLEARSKY_GHI_WM2)

    work = add_lag_and_rolling_features(
        work,
        horizon_steps=horizon_steps,
        target_col=config.CANONICAL_TARGET_POWER_KW,
        exogenous_cols=exogenous_cols,
        group_cols=group_cols,
        timestamp_col=timestamp_col,
    )

    unshifted_engineered = {
        "hour_sin",
        "hour_cos",
        "doy_sin",
        "doy_cos",
        "wind_dir_sin",
        "wind_dir_cos",
        config.CANONICAL_CLEARSKY_GHI_WM2,
    }
    generated_lag_cols = [
        col
        for col in work.columns
        if col not in df.columns and col not in unshifted_engineered
    ]
    feature_cols.extend(generated_lag_cols)
    return work, feature_cols
