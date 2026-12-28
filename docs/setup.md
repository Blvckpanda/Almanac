# Setup and running

## Requirements

- Python 3.11 or newer (CI runs 3.11 and 3.12; Docker uses `python:3.12-slim`).
- No database, no service, no account. Everything runs locally.

## Install

```bash
git clone https://github.com/Blvckpanda/energy-data-dashboard.git
cd energy-data-dashboard

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Runtime dependencies live in `requirements.txt`; test and lint tools in
`requirements-dev.txt`.

## Your first run

```bash
# A wind-turbine SCADA CSV (Kaggle "Wind Turbine SCADA Dataset" layout)
python main.py --file data/turbine.csv --schema wind --format both

# The self-contained HTML report with the forecast block
python main.py --file data/turbine.csv --schema wind --format html --forecast 24
```

The expected column layout for each schema is in
[data-contracts.md](data-contracts.md). Outputs go to `output/`:
`report_YYYY-MM-DD.xlsx`, `report_YYYY-MM-DD.html`, `charts/`, and an
append-only `logs/data_quality.log`. Same-day runs never overwrite.

## Command-line flags

| Flag | Meaning |
| --- | --- |
| `--file PATH` | One SCADA CSV (or the generation file for `solar_weather`) |
| `--folder PATH` | Batch: every `.csv` in a folder into one consolidated report |
| `--schema NAME` | A schema in `config.SCHEMA_REGISTRY` (default `wind`) |
| `--weather-file PATH` | The plant weather sensor CSV, required for `solar_weather` |
| `--dc-scale FACTOR` | Explicit DC multiplier for solar DC exports recorded at ~10× AC scale |
| `--forecast STEPS` | Run the probabilistic backtest at this horizon (in cadence steps) and add the Forecast block |
| `--tariff PER_KWH` | Money per kWh used to price estimated lost energy (default from `config.py`) |
| `--currency CODE` | Currency code printed beside every cost (default from `config.py`) |
| `--verify REPORT.html` | Check a report's Proof fingerprint against the `--file` and parameters given |
| `--format excel\|html\|both` | Which report(s) to write (default `excel`) |
| `--output DIR` | Where reports and charts go (default `output/`) |
| `--log-path PATH` | Override the quality log path |

## Docker

```bash
docker build -t almanac .
docker run --rm \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/output:/app/output \
  -v $(pwd)/logs:/app/logs \
  almanac --file data/turbine.csv --schema wind --format both
```

## Tests and lint

```bash
pip install -r requirements-dev.txt
pytest -v
ruff check .
```

The suite is fully synthetic — no dataset is required. `tests/forecasting/`
holds the forecasting half's tests.

## CI

`.github/workflows/tests.yml` runs ruff, then pytest on Python 3.11 and
3.12 on every push and pull request to `main`.

`.github/workflows/demo-freshness.yml` keeps the committed live demo
(`docs/index.html`) in step with report-producing code. The demo dataset
is committed at `data/turbine.csv`, so CI regenerates the report with
`scripts/refresh_demo.py` and commits it back on a push to main; on a
pull request it fails when the committed demo is stale. Locally:

```bash
python scripts/refresh_demo.py
```

## Troubleshooting

| Symptom | Why | Fix |
| --- | --- | --- |
| `Schema validation failed … Missing columns` | The CSV does not match the schema's column contract | Check [data-contracts.md](data-contracts.md); the error lists what is missing and what was expected |
| `timestamps do not match any strict format` | The date column is mixed or malformed | Fix the export; the pipeline never guesses (`format="mixed"` is forbidden) |
| `--dc-scale is only valid for schemas with a DC power column` | Passed for wind or hydro | Remove the flag |
| `--forecast is not available for schema 'hydro'` | Forecasting covers `wind`, `solar`, `solar_weather` only | Use a forecastable schema |
| `AC/DC conversion ratio is implausible` warning | The DC export is on a different scale from AC | Pass `--dc-scale` explicitly (the report logs the scaling) |
| Demo-freshness job fails on CI | A pull request changed report code and `docs/index.html` is stale | Run `python scripts/refresh_demo.py` and commit; a push to main refreshes it automatically |
