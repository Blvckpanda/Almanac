"""
test_findings.py

Tests for the money view of the anomaly ledger: pricing, ranking by
cost, totals, and the money surfaces in both report formats.
"""

import openpyxl
import pandas as pd

import config
import export
import findings
import html_export


def _ledger() -> pd.DataFrame:
    """Three anomalies across two fault types, with deviations."""
    return pd.DataFrame(
        {
            "anomaly_type": [
                config.ANOMALY_TYPE_CURTAILMENT,
                config.ANOMALY_TYPE_CURTAILMENT,
                config.ANOMALY_TYPE_POINT_UNDER,
            ],
            "deviation": [-10.0, -5.0, -2.0],
            "lost_energy_kwh": [100.0, 50.0, 25.0],
        }
    )


def test_format_money_uses_symbols_and_falls_back_to_codes():
    """Known currencies get a symbol; unknown codes keep the code prefix."""
    assert findings.format_money(1234.5, "NGN") == "₦1,234.50"
    assert findings.format_money(10, "USD") == "$10.00"
    assert findings.format_money(5, "CHF") == "CHF 5.00"


def test_price_ledger_adds_cost_and_does_not_mutate():
    """Pricing adds the cost column to a copy, at tariff × lost kWh."""
    ledger = _ledger()
    priced = findings.price_ledger(ledger, 0.20)
    assert config.FINDINGS_COST_COLUMN not in ledger.columns
    assert priced[config.FINDINGS_COST_COLUMN].tolist() == [20.0, 10.0, 5.0]
    assert findings.total_cost(priced) == 35.0


def test_price_ledger_handles_empty_and_none():
    """Missing or empty ledgers never raise and report zero cost."""
    assert findings.price_ledger(None, 0.1).empty
    assert findings.price_ledger(pd.DataFrame(), 0.1).empty
    assert findings.total_cost(None) == 0.0
    assert findings.top_findings(None) == []


def test_top_findings_ranks_by_cost_and_respects_limit():
    """Findings are ranked by cost, highest first, capped at the limit."""
    priced = findings.price_ledger(_ledger(), 1.0)
    top = findings.top_findings(priced)
    assert [item["label"] for item in top] == [
        "Curtailment / Downtime",
        "Point Underperformance",
    ]
    assert top[0]["cost"] == 150.0
    assert top[0]["intervals"] == 2
    assert len(findings.top_findings(priced, limit=1)) == 1


def test_fix_first_box_lists_findings_with_money():
    """The cover box shows the top findings and the tariff in currency."""
    priced = findings.price_ledger(_ledger(), 0.5)
    html = html_export._render_fix_first(
        {"anomalies": priced}, tariff=0.5, currency="NGN"
    )
    assert "Fix these three this week" in html
    assert "₦75.00" in html
    assert "Curtailment / Downtime" in html
    assert "0.50 per kWh" in html


def test_anomaly_summary_adds_cost_column_when_priced():
    """The HTML fault breakdown carries a Lost Cost column when priced."""
    priced = findings.price_ledger(_ledger(), 0.5)
    html = html_export._render_anomaly_summary({"anomalies": priced}, "NGN")
    assert "Lost Cost (NGN)" in html
    assert "₦75.00" in html


def test_excel_summary_and_anomaly_sheet_carry_costs(
    wind_df, wind_harness, tmp_path
):
    """Excel Summary lists top findings by cost and the ledger has a cost column."""
    build, output_dir, _ = wind_harness
    clean_df, run_id, results, chart_paths = build(wind_df)
    results["anomalies"] = findings.price_ledger(_ledger(), 0.10)
    path = export.export(
        clean_df, results, chart_paths, [run_id], tmp_path, "wind",
        currency="NGN",
    )
    wb = openpyxl.load_workbook(path)
    summary_cells = {
        cell.value
        for row in wb["Summary"].iter_rows()
        for cell in row
        if cell.value is not None
    }
    assert "Top Findings by Cost" in summary_cells
    assert any(
        isinstance(v, str) and v.startswith("₦")
        for v in summary_cells
    )
    report_headers = [
        cell.value for row in wb["Anomaly Report"].iter_rows(max_row=1)
        for cell in row
    ]
    assert "Lost Cost (NGN)" in report_headers
