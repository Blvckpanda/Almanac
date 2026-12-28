"""
config.py

Forecasting-facing view of the single product schema registry.

Schema contracts live once, in the repository-root ``config.py``: this
module re-exports the shared column constants and derives the
forecasting registry from that one source (each entry's ``forecast``
sub-dict merged over its shared contract). Only constants that exist
for forecasting alone — quantile defaults, lag/rolling windows and
clear-sky thresholds — are defined here.
"""

from __future__ import annotations

from config import (
    CANONICAL_AMBIENT_TEMP_C,
    CANONICAL_ASSET_ID,
    CANONICAL_CLEARSKY_GHI_WM2,
    CANONICAL_DC_POWER_KW,
    CANONICAL_IRRADIANCE_WM2,
    CANONICAL_MODULE_TEMP_C,
    CANONICAL_PLANT_ID,
    CANONICAL_QUALITY_FLAG,
    CANONICAL_TARGET_POWER_KW,
    CANONICAL_THEORETICAL_KW,
    CANONICAL_TIMESTAMP,
    CANONICAL_WIND_DIR_DEG,
    CANONICAL_WIND_SPEED_MS,
    COL_AC_POWER,
    COL_ACTIVE_POWER,
    COL_AMBIENT_TEMPERATURE,
    COL_DAILY_YIELD,
    COL_DATETIME,
    COL_DC_POWER,
    COL_IRRADIATION,
    COL_MODULE_TEMPERATURE,
    COL_PLANT_ID,
    COL_SOLAR_DATETIME,
    COL_SOURCE_KEY,
    COL_THEORETICAL,
    COL_TOTAL_YIELD,
    COL_WIND_DIRECTION,
    COL_WIND_SPEED,
    DEFAULT_ASSET_ID,
    DEFAULT_PLANT_ID,
    IRRADIANCE_MIN_FOR_RATIO,
    ISO_DATE_FORMAT,
    SOLAR_DATE_FORMAT,
    SOLAR_WEATHER_IRRADIANCE_SCALE_TO_WM2,
    SOLAR_WEATHER_MEASURE_COLUMNS,
    DATE_FORMAT,
)
from config import SCHEMA_REGISTRY as _PRODUCT_SCHEMA_REGISTRY

__all__ = [
    "CANONICAL_AMBIENT_TEMP_C",
    "CANONICAL_ASSET_ID",
    "CANONICAL_CLEARSKY_GHI_WM2",
    "CANONICAL_DC_POWER_KW",
    "CANONICAL_IRRADIANCE_WM2",
    "CANONICAL_MODULE_TEMP_C",
    "CANONICAL_PLANT_ID",
    "CANONICAL_QUALITY_FLAG",
    "CANONICAL_TARGET_POWER_KW",
    "CANONICAL_THEORETICAL_KW",
    "CANONICAL_TIMESTAMP",
    "CANONICAL_WIND_DIR_DEG",
    "CANONICAL_WIND_SPEED_MS",
    "COL_AC_POWER",
    "COL_ACTIVE_POWER",
    "COL_AMBIENT_TEMPERATURE",
    "COL_DAILY_YIELD",
    "COL_DATETIME",
    "COL_DC_POWER",
    "COL_IRRADIATION",
    "COL_MODULE_TEMPERATURE",
    "COL_PLANT_ID",
    "COL_SOLAR_DATETIME",
    "COL_SOURCE_KEY",
    "COL_THEORETICAL",
    "COL_TOTAL_YIELD",
    "COL_WIND_DIRECTION",
    "COL_WIND_SPEED",
    "DATE_FORMAT",
    "DEFAULT_ASSET_ID",
    "DEFAULT_PLANT_ID",
    "IRRADIANCE_MIN_FOR_RATIO",
    "ISO_DATE_FORMAT",
    "SCHEMA_REGISTRY",
    "SOLAR_DATE_FORMAT",
    "SOLAR_WEATHER_IRRADIANCE_SCALE_TO_WM2",
    "SOLAR_WEATHER_MEASURE_COLUMNS",
    "get_schema_config",
    "quantile_col_name",
]

# ── Forecasting Defaults & Physical Thresholds ───────────────────────────────
DEFAULT_QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
DEFAULT_HORIZON_STEPS = 4
DEFAULT_N_SPLITS = 5
DEFAULT_LAG_OFFSETS: tuple[int, ...] = (0, 1, 2, 4)
DEFAULT_ROLLING_WINDOWS: tuple[int, ...] = (4, 12)
DEFAULT_CLEARSKY_INDEX_MAX = 1.5
DEFAULT_MIN_CLEARSKY_WM2 = 50.0
DEFAULT_SOLAR_ZENITH_MAX_DEG = 85.0
DEFAULT_PEAK_CLEARSKY_WM2 = 1000.0

# ── Schema Registry (derived from the one product registry) ──────────────────
# Only schemas that carry a "forecast" sub-dict can be forecast.
SCHEMA_REGISTRY: dict[str, dict] = {
    name: {**entry, **entry["forecast"]}
    for name, entry in _PRODUCT_SCHEMA_REGISTRY.items()
    if "forecast" in entry
}


def get_schema_config(schema_name: str) -> dict:
    """
    Return the registry contract dictionary for a supported schema.

    Parameters:
        schema_name (str): Name of the schema in SCHEMA_REGISTRY.

    Returns:
        dict: Schema contract configuration dictionary.

    Assumptions:
        - schema_name matches one of the keys in SCHEMA_REGISTRY.
    """
    if schema_name not in SCHEMA_REGISTRY:
        supported = ", ".join(sorted(SCHEMA_REGISTRY))
        raise ValueError(
            f"Unsupported schema '{schema_name}'. Supported schemas: {supported}."
        )
    return dict(SCHEMA_REGISTRY[schema_name])


def quantile_col_name(quantile: float) -> str:
    """
    Convert a quantile level in (0, 1) to a canonical column label (e.g. 0.1 -> 'p10').

    Parameters:
        quantile (float): Quantile probability in (0.0, 1.0).

    Returns:
        str: Column label such as 'p10', 'p50', or 'p90'.

    Assumptions:
        - quantile is strictly between 0 and 1.
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"Quantile must be strictly between 0 and 1, got {quantile}.")
    pct = round(quantile * 100.0, 4)
    if pct.is_integer():
        return f"p{int(pct):02d}"
    return f"p{pct:g}"
