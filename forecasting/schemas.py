"""
schemas.py

Pydantic v2 boundary contracts (SiteMetadata, ForecastConfig) and
non-mutating canonical DataFrame validation.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from forecasting import config


class SiteMetadata(BaseModel):
    """
    Physical site and asset metadata for wind turbines and solar PV plants.

    Parameters:
        site_id (str): Unique site identifier.
        asset_type (Literal["wind", "solar"]): Generation technology type.
        latitude (float | None): WGS84 latitude in [-90, 90].
        longitude (float | None): WGS84 longitude in [-180, 180].
        altitude_m (float): Site elevation above sea level in meters.
        timezone (str): IANA timezone string for naive local timestamps.
        nameplate_kw (float | None): Documented rated capacity in kW.
        hub_height_m (float | None): Wind turbine hub height in meters.
        surface_tilt_deg (float | None): PV array tilt angle in [0, 90] degrees.
        surface_azimuth_deg (float | None): PV array azimuth in [0, 360] degrees.
    """

    site_id: str = Field(min_length=1)
    asset_type: Literal["wind", "solar"]
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    altitude_m: float = 0.0
    timezone: str = "UTC"
    nameplate_kw: float | None = Field(default=None, gt=0.0)
    hub_height_m: float | None = Field(default=None, gt=0.0)
    surface_tilt_deg: float | None = Field(default=None, ge=0.0, le=90.0)
    surface_azimuth_deg: float | None = Field(default=None, ge=0.0, le=360.0)

    @model_validator(mode="after")
    def _validate_coordinate_pair(self) -> SiteMetadata:
        """Require latitude and longitude to be provided together when present."""
        has_lat = self.latitude is not None
        has_lon = self.longitude is not None
        if has_lat != has_lon:
            raise ValueError(
                "Both latitude and longitude must be provided together (or both omitted)."
            )
        return self


class ForecastConfig(BaseModel):
    """
    Validated configuration for a forecasting and backtesting run.

    Parameters:
        schema_name (str): Registered schema name in config.SCHEMA_REGISTRY.
        horizon_steps (int): Forecast lead time in discrete cadence steps (>= 1).
        quantiles (tuple[float, ...]): Monotonic quantile levels in (0, 1).
        dc_scale (float): Explicit multiplier applied to DC_POWER (> 0).
        exclude_anomalies (bool): Whether to filter flagged anomaly rows if present.
        n_splits (int): Number of chronological TimeSeriesSplit folds (>= 2).
        random_state (int): Seed for deterministic model training.
    """

    schema_name: str
    horizon_steps: int = Field(default=config.DEFAULT_HORIZON_STEPS, ge=1)
    quantiles: tuple[float, ...] = config.DEFAULT_QUANTILES
    dc_scale: float = Field(default=1.0, gt=0.0)
    exclude_anomalies: bool = True
    n_splits: int = Field(default=config.DEFAULT_N_SPLITS, ge=2)
    random_state: int = 42

    @field_validator("schema_name")
    @classmethod
    def _validate_schema_name(cls, value: str) -> str:
        """Ensure schema_name is registered in config.SCHEMA_REGISTRY."""
        config.get_schema_config(value)
        return value

    @field_validator("quantiles")
    @classmethod
    def _validate_quantiles(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        """Ensure quantiles are non-empty, strictly in (0, 1), and sorted."""
        if not value:
            raise ValueError("quantiles must contain at least one probability level.")
        for q in value:
            if not (0.0 < q < 1.0):
                raise ValueError(f"All quantiles must lie strictly in (0, 1); got {q}.")
        unique_sorted = tuple(sorted(set(float(q) for q in value)))
        if len(unique_sorted) != len(value):
            raise ValueError("quantiles must not contain duplicate values.")
        return unique_sorted


def validate_canonical_frame(
    df: pd.DataFrame,
    require_utc: bool = True,
) -> pd.DataFrame:
    """
    Validate and return a non-mutated copy of a canonical forecasting DataFrame.

    Checks required canonical columns (timestamp_utc, plant_id, asset_id, power_kw),
    ensures UTC datetime dtype, enforces numeric power_kw, and sorts chronologically.

    Parameters:
        df (pd.DataFrame): Candidate canonical DataFrame.
        require_utc (bool): If True, reject timezone-naive timestamps; if False,
            localize naive timestamps to UTC.

    Returns:
        pd.DataFrame: Validated, chronologically sorted copy of df.

    Assumptions:
        - Input contains non-empty rows and canonical column names from config.py.
    """
    required = [
        config.CANONICAL_TIMESTAMP,
        config.CANONICAL_PLANT_ID,
        config.CANONICAL_ASSET_ID,
        config.CANONICAL_TARGET_POWER_KW,
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Canonical DataFrame missing required columns: {missing}. Expected: {required}."
        )
    if df.empty:
        raise ValueError("Canonical DataFrame is empty; at least one row is required.")

    work = df.copy()

    ts = work[config.CANONICAL_TIMESTAMP]
    if not pd.api.types.is_datetime64_any_dtype(ts):
        raise ValueError(
            f"Column '{config.CANONICAL_TIMESTAMP}' must have datetime64 dtype; "
            f"got '{ts.dtype}'."
        )

    if ts.isna().any():
        bad_count = int(ts.isna().sum())
        raise ValueError(
            f"Column '{config.CANONICAL_TIMESTAMP}' contains {bad_count} missing timestamp(s)."
        )

    if ts.dt.tz is None:
        if require_utc:
            raise ValueError(
                f"Column '{config.CANONICAL_TIMESTAMP}' must be timezone-aware UTC."
            )
        work[config.CANONICAL_TIMESTAMP] = ts.dt.tz_localize("UTC")
    else:
        work[config.CANONICAL_TIMESTAMP] = ts.dt.tz_convert("UTC")

    work[config.CANONICAL_PLANT_ID] = work[config.CANONICAL_PLANT_ID].astype(str).str.strip()
    work[config.CANONICAL_ASSET_ID] = work[config.CANONICAL_ASSET_ID].astype(str).str.strip()
    work[config.CANONICAL_TARGET_POWER_KW] = pd.to_numeric(
        work[config.CANONICAL_TARGET_POWER_KW], errors="coerce"
    )
    if work[config.CANONICAL_TARGET_POWER_KW].isna().all():
        raise ValueError(
            f"Column '{config.CANONICAL_TARGET_POWER_KW}' contains no valid numeric values."
        )

    work = work.sort_values(
        [config.CANONICAL_PLANT_ID, config.CANONICAL_ASSET_ID, config.CANONICAL_TIMESTAMP]
    ).reset_index(drop=True)
    return work
