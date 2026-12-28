# Data contracts

Every schema's column names, date formats, thresholds, labels and analysis
settings live in one place: `SCHEMA_REGISTRY` in `config.py`. Adding a
schema means adding column constants and one registry entry — no pipeline
module changes.

## Registered schemas

| Schema | Rows | Interval | Primary measure | Reference |
| --- | --- | --- | --- | --- |
| `wind` | One turbine | 10 min | `LV ActivePower (kW)` | `Theoretical_Power_Curve (KWh)` (instantaneous kW despite the header) |
| `solar` | One row per inverter | 15 min | `AC_POWER` | `DC_POWER` |
| `solar_weather` | Generation + plant weather sensor file | 15 min | `AC_POWER` | `IRRADIATION` |
| `hydro` | One turbine | 10 min | `Generated_Power (kW)` | `Theoretical_Potential (kW)` |

## `wind` columns

`Date/Time`, `LV ActivePower (kW)`, `Wind Speed (m/s)`,
`Theoretical_Power_Curve (KWh)`, `Wind Direction (°)`.

Timestamps: day-first `%d %m %Y %H:%M`, ISO `%Y-%m-%d %H:%M:%S` accepted
as an alternate format. Rows with nulls in `Date/Time` or
`LV ActivePower (kW)` are dropped; wind speed and theoretical power are
median-filled; wind direction is never median-filled (it is circular).

## `solar` columns

`DATE_TIME`, `PLANT_ID`, `SOURCE_KEY` (inverter id), `DC_POWER`,
`AC_POWER`, `DAILY_YIELD`, `TOTAL_YIELD`.

Timestamps: `%d-%m-%Y %H:%M` primary, ISO alternate. Cumulative yield
counters are coerced but never median-filled.

`DC_POWER` recorded at ~10× AC scale (Kaggle Plant 1) is corrected only
by an explicit `--dc-scale`; the plausibility check flags an AC/DC ratio
outside the band in `config.py` (`AC_DC_RATIO_MIN_PLAUSIBLE` to
`AC_DC_RATIO_MAX_PLAUSIBLE`) and never guesses a scale.

## `solar_weather` columns

The generation file above plus a weather file with `DATE_TIME`,
`PLANT_ID`, `SOURCE_KEY` (sensor id), `IRRADIATION`, `AMBIENT_TEMPERATURE`,
`MODULE_TEMPERATURE`.

- Files are joined on `(PLANT_ID, DATE_TIME)` only — never on `SOURCE_KEY`
  (generation ids are inverters, weather ids are sensors).
- `IRRADIATION` is recorded in kW/m² and scaled to W/m² by the registry's
  `irradiance_scale_to_wm2` (1000.0 for this dataset; use 1.0 for a source
  already in W/m²).
- The real files are mixed: each file parses completely under one format,
  primary or alternate.

## `hydro` columns

`Timestamp`, `Water_Flow_Rate (m3/s)`, `Generated_Power (kW)`,
`Theoretical_Potential (kW)`. No public dataset ships with the repo; the
schema exists to prove the registry design.

## Parsing rules (all schemas)

- **Strict per-file datetime parsing.** A file must parse 100% of its
  timestamps under the registered `date_format` or one of its
  `alternate_date_formats`. `format="mixed"` is forbidden; unparseable
  rows are an error, never silently dropped.
- **Non-mutation.** Stage functions never modify the caller's frame.
- **Explicit scaling.** `dc_scale` is always a caller parameter.
- **Circular values stay circular.** Wind direction is binned and
  encoded as (sin, cos), never median-filled or regressed as degrees.

## Canonical forecasting frame

`forecasting/ingest.py` maps each schema to a canonical UTC frame:

| Canonical column | Meaning |
| --- | --- |
| `timestamp_utc` | UTC-aware, sorted timestamp |
| `plant_id`, `asset_id` | Identifiers (defaults: `default_plant`, `default_asset`) |
| `power_kw` | Target power in kW |
| `dc_power_kw` | DC power where present |
| `wind_speed_ms`, `wind_direction_deg`, `theoretical_power_kw` | Wind covariates |
| `irradiance_wm2`, `ambient_temp_c`, `module_temp_c` | Weather covariates |
| `clearsky_ghi_wm2` | Clear-sky GHI computed with pvlib when available, deterministic diurnal envelope otherwise |
| `quality_flag` | Anomaly label when an upstream mask is present |

The mapping from raw column to canonical column is each schema's
`forecast.column_map` inside `config.SCHEMA_REGISTRY`; `forecasting/config.py`
derives its registry from that same dictionary, so there is one source of
truth.
