# Changelog

Version history of the product. `APP_VERSION` in `config.py` is the
machine-readable twin of the latest entry here.

## 2.5.0 — Verifiable, shareable report (2026-12-30)

**Added**
- Report fingerprint: `report_fingerprint(dataset_fp, params)` hashes
  the dataset fingerprint with the run's parameters (schema, dc_scale,
  tariff, currency, forecast steps). The Proof block now carries the
  parameters, the report fingerprint, the run timestamp and a
  machine-readable `application/json` payload (`id="almanac-proof"`).
- `python main.py --verify REPORT.html --file INPUT.csv --schema wind
  [--tariff … --currency … --forecast …]`: recomputes the dataset
  fingerprint and the report fingerprint from the inputs and parameters
  and exits 0 (`VERIFIED`) or 1 (`MISMATCH` with the differences).
- Method note appendix in the HTML report: how the Trust grade,
  performance, findings and forecast are computed, with their sources.
- The Excel Summary sheet gains a **Proof** block (tool, dataset and
  report fingerprints, generated-at).
- Print stylesheet for clean PDF output: A4 page margins, table headers
  repeat across pages, rows and KPI cards do not split.
- `tests/test_verify.py`.

**Changed**
- `pipeline.run_from_paths` records parameters, timestamp and report
  fingerprint in the provenance passed to both exporters;
  `export.export` accepts `provenance=`.
- The demo-freshness comparison ignores the volatile proof lines.

## 2.4.0 — Fleet roll-up (2026-12-30)

**Added**
- `fleet.py`: `build_fleet()` turns a `--folder` batch run into a
  per-plant table (one row per source file) with rows, energy, mean
  power, observed peak, anomalies, lost energy, lost cost and **lost kWh
  per MW of observed peak**, ranked by that last column.
- The HTML report gains a **Fleet** block for batch runs: a card per
  plant (lost kWh/MW), the ranked table and a fleet-totals footer. The
  Trust block already carries the row-weighted combined grade, and the
  Findings, Forecast and Proof blocks apply to the whole run.
- `tests/test_fleet.py`.

**Changed**
- `pipeline.run_post_clean` adds `results["fleet"]` when the clean frame
  carries `source_file`; the import-graph test now covers `fleet`.

## 2.3.0 — Published forecast benchmark (2026-12-30)

**Added**
- `scripts/run_forecast_benchmark.py`: runs the chronological backtest on
  the committed public datasets — Kaggle wind SCADA (`data/turbine.csv`)
  at 1 h, 6 h and 24 h, and Kaggle solar Plant 1 with its weather sensors
  (`Plant_1_Generation_Data.csv` + `Plant_1_Weather_Sensor_Data.csv`) at
  the same three horizons — and writes `docs/forecast-benchmark.md` and
  its machine-readable twin `docs/forecast-benchmark.json` (nMAE, nRMSE,
  skill vs persistence, pinball P10/P50/P90, P10–P90 coverage, gate
  verdict per horizon).
- `.github/workflows/forecast-benchmark.yml`: recomputes the benchmark on
  a push to main and commits the refreshed table; on a pull request it
  fails when the table is stale or when skill regressed against the
  committed numbers.
- `tests/test_forecast_benchmark.py` for the formatting, gate-verdict,
  Markdown and regression-detection helpers.
- Solar Plant 1 generation and weather CSVs committed under `data/`
  alongside the wind demo dataset (`.gitignore` exceptions).

## 2.2.0 — Findings priced in money (2026-12-30)

**Added**
- `findings.py`: prices the anomaly ledger — `lost_cost = lost_energy_kwh
  × tariff` — ranks fault types by cost, totals what the period cost, and
  formats money with the currency symbol (or the code when unknown).
- `--tariff PER_KWH` and `--currency CODE` flags with defaults from
  `config.py` (`DEFAULT_TARIFF_PER_KWH = 0.10`, `DEFAULT_CURRENCY = "USD"`).
- The HTML report opens with a **"Fix these three this week"** box: the
  three highest-cost findings, priced, with the tariff stated.
- The HTML fault-breakdown table gains a **Lost Cost (currency)** column
  and a cost total.
- The Excel Summary sheet gains a **Top Findings by Cost** block, and the
  Anomaly Report sheet gains a **Lost Cost (currency)** column.
- `tests/test_findings.py`.

**Changed**
- `pipeline.run_post_clean` prices `results["anomalies"]` before export;
  `export.export` and `html_export.export_html` accept `currency=`
  (`export_html` also takes `tariff=`).
- The export import contract is now `config`, `narrative` and `findings`.

## 2.1.0 — Data Trust grade (2026-12-30)

**Added**
- `trust.py`: the Data Trust grade computed over the raw upload before
  cleaning — four sub-scores (completeness 35%, timestamp integrity 25%,
  sensor plausibility 25%, duplicates 15%), a 0–100 score, an A–F grade
  and a plain-English fix list (max five lines).
- Per-schema physical plausibility bounds in `config.SCHEMA_REGISTRY`
  (`trust.bounds`), plus `TRUST_WEIGHTS`, `TRUST_GRADE_BOUNDS` and
  `TRUST_SUBSCORE_LABELS` in `config.py`.
- The HTML report's Trust block now shows the real scorecard (grade,
  score, sub-scores, fix list) instead of the placeholder.
- The Excel Summary sheet carries the Data Trust grade and its four
  sub-scores.
- Batch runs combine per-file trust results (row-weighted) into one
  scorecard.
- `tests/test_trust.py`.

**Changed**
- `pipeline.run_from_frames`, `run_from_paths` and `run_batch` compute
  the trust grade right after ingestion and pass it to both exporters;
  `export.export` and `html_export.export_html` accept `trust=`.

## 2.0.0 — Almanac (2026-12-29)

The unification release: the diagnostic pipeline and the forecasting
package become one product, one registry, one report.

**Added**
- `forecasting/` package: probabilistic P10/P50/P90 forecasting with
  leakage-safe features, persistence and clear-sky smart-persistence
  baselines, a quantile forecaster, a chronological `TimeSeriesSplit`
  backtest and operations-grade metrics.
- `--forecast STEPS` flag: runs the backtest and adds the **Forecast**
  block (nMAE, skill score against persistence, P10–P90 coverage, pinball
  loss) to the HTML report.
- **Trust** block placeholder at the top of the report (graded data-trust
  scorecard ships next).
- **Proof** block: tool name and version, dataset fingerprint
  (SHA-256 of the input bytes, first 16 hex characters), run IDs.
- `config.APP_NAME` (`"Almanac"`) and `config.APP_VERSION`.
- Documentation set under `docs/`: concepts, setup, data contracts,
  methodology, research, changelog and a documentation map.

**Changed**
- One schema registry: every forecast contract is a `forecast` sub-dict
  of its entry in `config.SCHEMA_REGISTRY`. `forecasting/config.py`
  derives its view from that one dictionary — the mirrored registry and
  duplicated column constants are deleted.
- `pipeline.py` gained `forecast_steps` and `provenance` parameters and
  passes them to the HTML exporter.
- `requirements.txt` now carries the forecasting dependencies
  (`numpy`, `pydantic`, `scikit-learn`).

**Removed**
- The Streamlit web UI (`ui/app.py`, `ui/requirements.txt`,
  `requirements-ui.txt`, `.streamlit/config.toml`), its 17 `AppTest`
  tests and its CI job. The self-contained HTML report is the single
  presentation surface. The UI spec is archived at
  `docs/archive/streamlit-ui-spec.md`.

## 1.x — Energy Operations Data Dashboard

Registry-driven SCADA ETL, cleaning, analysis, anomaly detection and
Excel/HTML reporting for wind, solar, solar-weather and hydro schemas;
append-only quality log; batch mode; Docker; CI; live demo. See git
history and `context/decisions.md`.
