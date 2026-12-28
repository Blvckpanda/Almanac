# Changelog

Version history of the product. `APP_VERSION` in `config.py` is the
machine-readable twin of the latest entry here.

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
