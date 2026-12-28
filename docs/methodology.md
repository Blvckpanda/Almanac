# Methodology

How each number in a report is produced, where the rule comes from, and
where its limits are. Threshold values themselves live in `config.py` —
this document names them rather than copying them.

## 1. Ingest, clean, log

- CSV loaded, required columns validated against the schema contract.
- **Data Trust grade** computed over the raw upload before cleaning:
  - completeness — share of non-empty cells across the required columns;
  - timestamp integrity — share of timestamps that parse under the
    registered format × share of the expected cadence grid that is
    present (gaps cost points);
  - sensor plausibility — share of numeric values inside the schema's
    registry bounds (`trust.bounds` in `config.py`);
  - duplicates — share of rows that are exact duplicates.
  The four are weighted (`TRUST_WEIGHTS`), mapped to a letter grade
  (`TRUST_GRADE_BOUNDS`) and printed with a plain-English fix list. The
  grade is a confidence statement about the upload, not a verdict on the
  plant.
- Clean order: deduplicate → coerce numerics → explicit `--dc-scale`
  (solar only) → null strategy (drop rows missing a critical column,
  median-fill scalar non-critical columns, never fill circular or
  cumulative columns) → strict datetime parse → AC/DC plausibility check.
- Every decision is appended to `logs/data_quality.log` (append-only,
  keyed by `run_id` and `run_timestamp`) and summarised in the report's
  Data Quality note. The log is never truncated.

## 2. Performance measures

- **Energy**: kW × interval hours, per schema interval (10 min wind/hydro,
  15 min solar).
- **Efficiency ratio** (wind, hydro): actual power ÷ reference power on
  rows where both are positive.
- **AC/DC conversion ratio** (solar): AC ÷ DC on daylight rows.
- **Irradiance-normalised output** (solar_weather): plant AC power ÷
  concurrent irradiance, kW per W/m², daylight rows only (irradiance above
  the threshold in `config.py`). No standard-based performance-ratio claim
  is made unless a documented `nameplate_kw` is supplied; with it the
  performance ratio is gated behind that value.
- **Measured power curve** (wind): IEC 61400-12-1-style bins of 0.5 m/s
  **centred** on multiples of 0.5 m/s (`[v − 0.25, v + 0.25)`), bins with
  fewer samples than the registry minimum marked data-insufficient. The
  binning arithmetic is cross-checked against an independent OpenOA-style
  numpy implementation and a separate pandas reference on the same frame
  (`scripts/crosscheck_power_curve.py`, result recorded in
  `context/power-curve-crosscheck.md`).
- **Disclosed deviation**: SCADA data uses nacelle anemometer wind speed,
  no air-density normalisation, 10-minute pre-aggregated rows and
  operational filtering — not a full IEC test campaign.

## 3. Findings (anomaly detection)

Strategies are per-schema, chosen in `config.SCHEMA_REGISTRY[schema]["anomaly"]`.
Every finding carries `lost_energy_kwh = max(0, expected − actual) × interval_hours`,
so over-performance never subtracts from lost energy.

**Priced in money.** Each finding's lost energy is priced at the tariff
(`--tariff`, default `config.DEFAULT_TARIFF_PER_KWH`) and printed in the
currency (`--currency`, default `config.DEFAULT_CURRENCY`):
`lost_cost = lost_energy_kwh × tariff`. Fault types are ranked by cost;
the report opens with the three highest-cost findings, and the ledger
carries the cost column. The tariff is an assumption the report states —
it is not a market claim.

**`power_curve_residual`** (wind, hydro):
- expected power interpolated from the measured power curve when
  sufficient IEC bins exist, otherwise from the reference column;
- `curtailment_or_downtime` — output far below expected while the driver
  is in range (wind skips the cut-in hysteresis band below
  `ANOMALY_WIND_CURTAILMENT_MIN_WS`);
- `point_underperformance` / `point_overperformance` — deviation beyond
  `ANOMALY_MAD_K × ANOMALY_MAD_SCALE × MAD`, at least
  `ANOMALY_MIN_REL_DEVIATION` relative deviation, expected above
  `ANOMALY_MIN_EXPECTED_KW`;
- `sustained_underperformance` — a time-indexed rolling window
  (`ANOMALY_ROLLING_WINDOW_DURATION`) whose mean falls more than
  `ANOMALY_ROLLING_DROP_PCT` below expected, isolated per source file so
  gaps are never bridged.

**`inverter_peer`** (solar, solar_weather):
- peers = inverters reporting at the same `(PLANT_ID, DATE_TIME)`, only
  when at least `ANOMALY_SOLAR_MIN_PEERS` report and the peer median AC is
  at least `ANOMALY_SOLAR_MIN_PEER_MEDIAN_KW`;
- `inverter_offline`, `peer_underperformance` (more than
  `ANOMALY_SOLAR_PEER_UNDERPERF_PCT` below the peer median);
- `solar_weather` additionally enables an irradiance-residual check
  (binned by `ANOMALY_IRRADIANCE_BIN_WIDTH`, minimum samples per bin),
  deduplicated against peer findings.

## 4. Forecast (`--forecast STEPS`)

Ultra-short-term probabilistic forecasting from SCADA history only.

- **Horizon** is expressed in cadence steps: `STEPS × interval_minutes`.
- **Features**: cyclical time (sin/cos), circular wind direction (sin/cos),
  lag and rolling summaries shifted by at least the horizon (no leakage),
  and a clear-sky irradiance profile for solar (pvlib when latitude,
  longitude and the `[physics]` extra are present; a deterministic
  diurnal envelope otherwise).
- **Baselines**: persistence everywhere; clear-sky smart persistence for
  solar (`k* = clip(actual / clear-sky, 0, 1.5)` carried forward, gated
  by the clear-sky minimum).
- **Model**: `HistGradientBoostingQuantileForecaster` for P10/P50/P90
  (default quantiles from `config.py`), post-processed so quantiles never
  cross and are clipped to `[0, nameplate_kw]`.
- **Validation**: chronological `TimeSeriesSplit` with a purge gap of at
  least the horizon. Random K-fold is forbidden.
- **Metrics**: MAE, RMSE, nMAE, nRMSE, skill score against the baseline,
  pinball loss per quantile, and interval coverage (share of outcomes
  inside the P10–P90 band, nominal 80%).
- **The skill gate**: a skill score above zero means the model reduced
  error against the baseline. The report states the score and says
  plainly when the model does not beat persistence. The committed
  numbers for the public datasets live in
  [forecast-benchmark.md](forecast-benchmark.md); no accuracy claim is
  made without them.

## 5. Limits, stated plainly

- No weather forecast feed (NWP) is integrated: this is not day-ahead
  forecasting.
- Without a documented `nameplate_kw`, nMAE/nRMSE are normalised by the
  observed peak power, and the report says so.
- The report's numbers describe the data that was uploaded. Data quality
  limits what can be concluded — which is why the Trust grade is the next
  milestone.

## Sources

- IEC 61400-12-1:2022 — wind turbine power performance (binning method).
- IEC 61724-1 / 61724-3 — PV system performance monitoring and
  performance-ratio reporting.
- NREL OpenOA — open operational assessment reference implementation.
- pvlib-python — solar position and clear-sky modelling.
- windpowerlib — turbine power curves (planned).
- Kaggle Wind Turbine SCADA Dataset; Kaggle Solar Power Generation Data.
