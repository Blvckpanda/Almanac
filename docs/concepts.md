# Concepts

## What Almanac is

Almanac is the report a renewable plant would write if it could read its
own SCADA data: **what it made, what it lost, why, and what is coming** —
in one self-contained file you can send to a board, a lender or an O&M
contractor.

It runs as a command-line tool. One command reads a SCADA CSV (or a
folder of them), cleans and validates it, analyses it, detects anomalies,
optionally runs a probabilistic forecast backtest, and writes a report.

## Who it is for

Small and independent operators, and the people who serve them: C&I solar
O&M firms, mini-grid operators, hydro and thermal genco performance teams,
independent engineers and due-diligence consultants. They cannot buy a
full asset-performance platform, and today they work in spreadsheets and
whatever portal came with the inverters.

The report is written for a reader who has never used Python: plain-English
labels, no raw column keys, no unexplained numbers.

## The one workflow

```
python main.py --file data/turbine.csv --schema wind --format html --forecast 24
```

1. Put the CSV in `data/` (or anywhere, and pass the path).
2. Choose the schema the file matches — see [data-contracts.md](data-contracts.md).
3. Read the report that lands in `output/`.

## The report's blocks

Every HTML report is built around five blocks, in this order:

1. **Trust** — can this data be trusted? A letter grade (A–F), a score out
   of 100, four sub-scores (completeness, timestamp integrity, sensor
   plausibility, duplicates) and a plain-English fix list, computed over
   the raw upload before any cleaning.
2. **Performance** — what the plant produced against what it should have.
3. **Findings** — every anomaly as a row: what, when, estimated lost
   energy, and what it cost at the tariff you set. Ranked by cost, with
   the three most expensive findings called out at the top of the report.
4. **Forecast** — P10/P50/P90 quantile forecasts and an honest verdict
   against the persistence baseline. Present when `--forecast` is passed.
5. **Proof** — tool version, dataset and report fingerprints, run
   parameters, run timestamp, run ID: enough for a third party to tie the
   report to the exact data and version that produced it, and to re-check
   it with `python main.py --verify REPORT.html --file INPUT.csv
   --schema …`. A **Method note** appendix explains every calculation and
   its source, and the report prints cleanly to PDF.

A `--folder` batch run adds a **Fleet** block: one card per plant, the
portfolio totals and the ranking by lost kWh per MW of observed peak —
the Trust grade is the row-weighted fleet grade, and the Findings and
Forecast blocks cover the whole run.

The same run also writes an Excel workbook (multi-sheet: Summary, Clean
Data, Trend Analysis, Efficiency Analysis, Charts, Anomaly Report, Data
Quality Log, plus schema-specific sheets) and four chart images.

## What Almanac is not

- **Not a dashboard or a live feed.** It runs over exported CSV files;
  there is no connection to a historian, no scheduler, no login.
- **Not an IEC certification.** The measured power curve uses IEC
  61400-12-1-style bins over SCADA data; the deviations from a full test
  campaign are stated in the report and in [methodology.md](methodology.md).
- **Not a performance-ratio claim** where nameplate capacity is
  undocumented: the PR calculation stays gated behind a documented
  `nameplate_kw`.
- **Not a day-ahead forecaster.** The forecast is a SCADA-history
  backtest (ultra-short-term); no NWP feed is integrated yet.

## Words used in the reports

| Term | Meaning |
| --- | --- |
| SCADA | The plant's own operational data record: power, wind speed, irradiance, temperatures, timestamps. |
| Lost energy (kWh) | `max(0, expected − actual) × interval hours` over flagged intervals. Never negative. |
| Skill score | `1 − model error / baseline error`. Above zero means the forecast beat the baseline. |
| Persistence | "What happens next equals what is happening now" — the baseline every forecast must beat. |
| Smart persistence (solar) | Persistence scaled by the sun's clear-sky curve: `k* = clip(actual/clear-sky, 0, 1.5)` carried forward. |
| Power curve | Measured power as a function of wind speed, binned on centred 0.5 m/s intervals (IEC 61400-12-1-style). |
| P10 / P50 / P90 | The 10th, 50th and 90th percentile of the forecast distribution. `P10 ≤ P50 ≤ P90`, clipped to physical bounds. |
| Quality log | Append-only CSV record of every cleaning decision, keyed by run ID. |
