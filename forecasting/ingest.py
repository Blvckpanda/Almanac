"""
ingest.py

Strict CSV loading, schema validation, solar_weather plant-interval joins,
explicit dc_scale / irradiance scaling, and mapping to canonical UTC frames.
Mirrors energy-data-dashboard/ingest.py without lateral imports.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from forecasting import config


def _noop_log(_: str) -> None:
    """Silent default log sink."""


def load_csv(file_path: Path) -> pd.DataFrame:
    """
    Load a CSV file into a raw DataFrame with plain-English boundary errors.

    Parameters:
        file_path (Path): Path to the CSV file.

    Returns:
        pd.DataFrame: Raw CSV contents.

    Assumptions:
        - file_path points to a readable UTF-8 or standard CSV file.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    try:
        return pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Could not read CSV file '{path}': {exc}") from exc


def validate_raw_schema(
    df: pd.DataFrame,
    schema_name: str,
    role: str = "generation",
) -> None:
    """
    Validate that df contains every required column for the given schema and role.

    Parameters:
        df (pd.DataFrame): Raw input DataFrame.
        schema_name (str): Registered schema name in config.SCHEMA_REGISTRY.
        role (str): 'generation' or 'weather'.

    Returns:
        None

    Assumptions:
        - role is either 'generation' or 'weather'.
    """
    cfg = config.get_schema_config(schema_name)
    key = "weather_required_columns" if role == "weather" else "required_columns"
    if key not in cfg:
        raise ValueError(f"Schema '{schema_name}' does not define a '{role}' file contract.")

    required = cfg[key]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"Schema validation failed for '{schema_name}' ({role}). "
            f"Missing columns: {missing}. Expected columns: {required}."
        )


def parse_strict_timestamps(
    df: pd.DataFrame,
    datetime_col: str,
    date_format: str,
    alternate_date_formats: list[str] | tuple[str, ...] = (),
    role: str = "SCADA",
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """
    Parse timestamps strictly using one registered format per file (never format='mixed').

    Parameters:
        df (pd.DataFrame): Input DataFrame containing datetime_col.
        datetime_col (str): Name of the timestamp column.
        date_format (str): Primary strptime format string.
        alternate_date_formats (list[str] | tuple[str, ...]): Fallback strict formats
            tried in order only if the primary format does not parse 100% of rows.
        role (str): Human-readable file role for error/log messages.
        log (Callable[[str], None] | None): Optional log callback.

    Returns:
        pd.DataFrame: Non-mutated copy of df with datetime_col parsed to datetime64.

    Assumptions:
        - Every row in a single file shares one consistent timestamp format.
    """
    if datetime_col not in df.columns:
        raise ValueError(f"Missing datetime column '{datetime_col}' in {role} data.")
    if df.empty:
        raise ValueError(f"Cannot parse timestamps from empty {role} DataFrame.")

    emit = _noop_log if log is None else log
    work = df.copy()
    if pd.api.types.is_datetime64_any_dtype(work[datetime_col]):
        if work[datetime_col].isna().any():
            raise ValueError(f"{role} timestamps contain missing values.")
        return work

    formats = [date_format, *list(alternate_date_formats)]
    parsed: pd.Series | None = None
    used_format: str | None = None

    raw_series = work[datetime_col].astype(str).str.strip()
    for candidate_fmt in formats:
        candidate = pd.to_datetime(raw_series, format=candidate_fmt, errors="coerce")
        if candidate.notna().all():
            parsed = candidate
            used_format = candidate_fmt
            break

    if parsed is None:
        examples = work[datetime_col].astype(str).head(3).tolist()
        raise ValueError(
            f"{role} timestamps do not match any strict format in {formats}. "
            f"Examples: {examples}. Fix mixed or malformed timestamps instead of "
            "using format='mixed'."
        )

    if used_format != date_format:
        emit(f"[INGEST] {role} timestamps parsed using alternate format '{used_format}'.")

    work[datetime_col] = parsed
    return work


def merge_solar_weather(
    generation_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    schema_name: str = "solar_weather",
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """
    Join plant-level weather readings onto inverter-level generation on (PLANT_ID, DATE_TIME).

    SOURCE_KEY is excluded from the join because generation rows identify inverters
    while weather rows identify sensor panels. Irradiance is scaled explicitly to W/m2.

    Parameters:
        generation_df (pd.DataFrame): Raw solar generation DataFrame.
        weather_df (pd.DataFrame): Raw plant weather sensor DataFrame.
        schema_name (str): Schema name declaring weather_required_columns.
        log (Callable[[str], None] | None): Optional log callback.

    Returns:
        pd.DataFrame: Merged DataFrame with parsed timestamps and W/m2 irradiance.

    Assumptions:
        - Every plant in generation_df has matching weather rows in weather_df.
    """
    emit = _noop_log if log is None else log
    cfg = config.get_schema_config(schema_name)
    if "weather_required_columns" not in cfg:
        raise ValueError(f"Schema '{schema_name}' does not accept a weather file.")

    validate_raw_schema(generation_df, schema_name, role="generation")
    validate_raw_schema(weather_df, schema_name, role="weather")

    datetime_col = cfg["datetime_col"]
    plant_col = cfg["plant_col"]
    asset_col = cfg["asset_id_col"]
    measure_cols = cfg["weather_measure_columns"]
    irradiance_col = cfg["reference_col"]
    scale = float(cfg.get("irradiance_scale_to_wm2", 1.0))

    generation = parse_strict_timestamps(
        generation_df,
        datetime_col=datetime_col,
        date_format=cfg["date_format"],
        alternate_date_formats=cfg.get("alternate_date_formats", []),
        role="generation",
        log=emit,
    )
    weather = parse_strict_timestamps(
        weather_df,
        datetime_col=datetime_col,
        date_format=cfg["date_format"],
        alternate_date_formats=cfg.get("alternate_date_formats", []),
        role="weather",
        log=emit,
    )

    generation[plant_col] = generation[plant_col].astype(str).str.strip()
    weather[plant_col] = weather[plant_col].astype(str).str.strip()
    generation[asset_col] = generation[asset_col].astype(str).str.strip()

    if (generation[plant_col] == "").any():
        raise ValueError("Generation file contains blank PLANT_ID values.")

    gen_dups = generation.duplicated()
    if gen_dups.any():
        emit(f"[MERGE] Dropped {int(gen_dups.sum())} exact duplicate generation row(s).")
        generation = generation.loc[~gen_dups].copy()

    wx_dups = weather.duplicated()
    if wx_dups.any():
        emit(f"[MERGE] Dropped {int(wx_dups.sum())} exact duplicate weather row(s).")
        weather = weather.loc[~wx_dups].copy()

    key_dups = generation.duplicated([plant_col, asset_col, datetime_col], keep=False)
    if key_dups.any():
        raise ValueError(
            f"Generation data has {int(key_dups.sum())} conflicting rows sharing "
            f"({plant_col}, {asset_col}, {datetime_col})."
        )

    gen_plants = set(generation[plant_col])
    wx_plants = set(weather[plant_col])
    if gen_plants != wx_plants:
        only_gen = sorted(gen_plants - wx_plants)
        only_wx = sorted(wx_plants - gen_plants)
        raise ValueError(
            "Plant mismatch between generation and weather files. "
            f"Only in generation: {only_gen}; only in weather: {only_wx}."
        )

    for col in measure_cols:
        weather[col] = pd.to_numeric(weather[col], errors="coerce")

    if scale != 1.0:
        weather[irradiance_col] = weather[irradiance_col] * scale
        emit(f"[MERGE] Scaled {irradiance_col} by x{scale:g} to W/m2.")

    neg_irr = weather[irradiance_col] < 0
    if neg_irr.any():
        weather.loc[neg_irr, irradiance_col] = float("nan")
        emit(f"[MERGE] Set {int(neg_irr.sum())} negative irradiance reading(s) to NaN.")

    aggregated_weather = weather.groupby([plant_col, datetime_col], as_index=False)[
        measure_cols
    ].mean()

    merged = generation.merge(
        aggregated_weather,
        on=[plant_col, datetime_col],
        how="left",
        validate="many_to_one",
        sort=False,
    )

    usable = merged.groupby(plant_col)[irradiance_col].apply(lambda s: s.notna().any())
    unusable = sorted(usable[~usable].index.tolist())
    if unusable:
        raise ValueError(
            f"Plant(s) {unusable} have zero matched weather timestamps after joining on "
            f"({plant_col}, {datetime_col})."
        )

    return merged.sort_values([plant_col, datetime_col, asset_col]).reset_index(drop=True)


def to_canonical_frame(
    df: pd.DataFrame,
    schema_name: str,
    dc_scale: float = 1.0,
    timezone: str = "UTC",
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """
    Transform a raw or merged schema DataFrame into a canonical UTC forecasting DataFrame.

    Parameters:
        df (pd.DataFrame): Raw (or solar_weather-merged) DataFrame.
        schema_name (str): Registered schema name in config.SCHEMA_REGISTRY.
        dc_scale (float): Explicit multiplier applied to DC_POWER when present (> 0).
        timezone (str): Source timezone applied when timestamps are naive.
        log (Callable[[str], None] | None): Optional log callback.

    Returns:
        pd.DataFrame: Canonical UTC-normalized DataFrame sorted by
            (plant_id, asset_id, timestamp_utc).

    Assumptions:
        - Input DataFrame satisfies the schema's required columns (and weather columns
          if schema_name == 'solar_weather').
    """
    if dc_scale <= 0.0:
        raise ValueError(f"dc_scale must be strictly positive, got {dc_scale}.")

    emit = _noop_log if log is None else log
    cfg = config.get_schema_config(schema_name)
    validate_raw_schema(df, schema_name, role="generation")
    if "weather_measure_columns" in cfg:
        missing_wx = [c for c in cfg["weather_measure_columns"] if c not in df.columns]
        if missing_wx:
            raise ValueError(
                f"Schema '{schema_name}' requires merged weather columns {missing_wx}. "
                "Call merge_solar_weather() before to_canonical_frame()."
            )

    datetime_col = cfg["datetime_col"]
    work = parse_strict_timestamps(
        df,
        datetime_col=datetime_col,
        date_format=cfg["date_format"],
        alternate_date_formats=cfg.get("alternate_date_formats", []),
        role=schema_name,
        log=emit,
    )

    dc_col = cfg.get("dc_power_col")
    if dc_col and dc_col in work.columns:
        work[dc_col] = pd.to_numeric(work[dc_col], errors="coerce")
        if dc_scale != 1.0:
            work[dc_col] = work[dc_col] * dc_scale
            emit(f"[INGEST] Applied explicit dc_scale={dc_scale:g} to {dc_col}.")

    column_map: dict[str, str] = cfg["column_map"]
    selected_raw = [col for col in column_map if col in work.columns]
    canonical = work[selected_raw].rename(columns=column_map).copy()

    if config.CANONICAL_PLANT_ID not in canonical.columns:
        canonical[config.CANONICAL_PLANT_ID] = config.DEFAULT_PLANT_ID
    if config.CANONICAL_ASSET_ID not in canonical.columns:
        canonical[config.CANONICAL_ASSET_ID] = config.DEFAULT_ASSET_ID

    canonical[config.CANONICAL_PLANT_ID] = (
        canonical[config.CANONICAL_PLANT_ID].astype(str).str.strip()
    )
    canonical[config.CANONICAL_ASSET_ID] = (
        canonical[config.CANONICAL_ASSET_ID].astype(str).str.strip()
    )

    ts = canonical[config.CANONICAL_TIMESTAMP]
    if ts.dt.tz is None:
        canonical[config.CANONICAL_TIMESTAMP] = ts.dt.tz_localize(timezone).dt.tz_convert("UTC")
    else:
        canonical[config.CANONICAL_TIMESTAMP] = ts.dt.tz_convert("UTC")

    numeric_cols = [
        col
        for col in canonical.columns
        if col
        not in {
            config.CANONICAL_TIMESTAMP,
            config.CANONICAL_PLANT_ID,
            config.CANONICAL_ASSET_ID,
            config.CANONICAL_QUALITY_FLAG,
        }
    ]
    for col in numeric_cols:
        canonical[col] = pd.to_numeric(canonical[col], errors="coerce").astype("float64")

    missing_target = canonical[config.CANONICAL_TARGET_POWER_KW].isna()
    if missing_target.any():
        dropped = int(missing_target.sum())
        emit(f"[INGEST] Dropped {dropped} row(s) with missing {config.CANONICAL_TARGET_POWER_KW}.")
        canonical = canonical.loc[~missing_target].copy()

    if canonical.empty:
        raise ValueError("No valid rows remain after canonical conversion.")

    return canonical.sort_values(
        [config.CANONICAL_PLANT_ID, config.CANONICAL_ASSET_ID, config.CANONICAL_TIMESTAMP]
    ).reset_index(drop=True)


def ingest_from_paths(
    file_path: Path,
    schema_name: str,
    weather_path: Path | None = None,
    dc_scale: float = 1.0,
    timezone: str = "UTC",
    log: Callable[[str], None] | None = None,
) -> pd.DataFrame:
    """
    Load CSV path(s), optionally join solar weather, and return a canonical UTC DataFrame.

    Parameters:
        file_path (Path): Primary SCADA CSV file path.
        schema_name (str): Registered schema name in config.SCHEMA_REGISTRY.
        weather_path (Path | None): Optional weather sensor CSV path (required for
            solar_weather).
        dc_scale (float): Explicit DC power multiplier (> 0).
        timezone (str): Source timezone for naive timestamps.
        log (Callable[[str], None] | None): Optional log callback.

    Returns:
        pd.DataFrame: Canonical UTC DataFrame ready for feature engineering.

    Assumptions:
        - solar_weather requires weather_path to be provided.
    """
    cfg = config.get_schema_config(schema_name)
    raw_df = load_csv(file_path)

    if "weather_required_columns" in cfg:
        if weather_path is None:
            raise ValueError(
                f"Schema '{schema_name}' requires --weather-file to be provided."
            )
        weather_df = load_csv(weather_path)
        raw_df = merge_solar_weather(raw_df, weather_df, schema_name=schema_name, log=log)

    return to_canonical_frame(
        raw_df,
        schema_name=schema_name,
        dc_scale=dc_scale,
        timezone=timezone,
        log=log,
    )
