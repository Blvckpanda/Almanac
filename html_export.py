"""
html_export.py

Owns self-contained HTML report generation.
Produces a single .html file with all chart images embedded as
base64 data URIs — no external CSS, JS, or image file dependencies.
The file opens correctly offline and is safe to share as a single
attachment or deploy to GitHub Pages.

Fully registry-driven: statistics labels and the report title come
from config.SCHEMA_REGISTRY — adding a schema requires no changes
here.

Side effect: writes one .html file to the output directory.
"""

import base64
import csv
import html as html_lib
import json
from datetime import date
from pathlib import Path

import pandas as pd

import config
import findings
import narrative


def _esc(value: object) -> str:
    """Escape a value for safe insertion into HTML text or attributes."""
    return html_lib.escape(str(value), quote=True)


def export_html(
    clean_df: pd.DataFrame,
    results: dict[str, pd.DataFrame],
    chart_paths: list[Path],
    schema: str,
    output_dir: Path,
    run_ids: list[str] | None = None,
    log_path: Path | None = None,
    forecast: dict | None = None,
    provenance: dict | None = None,
    trust: dict | None = None,
    tariff: float | None = None,
    currency: str | None = None,
) -> Path:
    """
    Generate and save the self-contained HTML report.

    Parameters:
        clean_df (pd.DataFrame): clean DataFrame for this run
        results (dict): analysis results, including 'anomalies'
        chart_paths (list[Path]): four chart .png paths from visualise()
        schema (str): a schema name from config.SCHEMA_REGISTRY
        output_dir (Path): directory to write the report to
        run_ids (list[str] | None): run UUIDs, normalised to a list at
            the pipeline boundary (pipeline.py) — one for
            single-file runs, one per file for batch runs. Used to
            include this run's quality-log entries as the report's
            Data Quality note. None omits the section.
        log_path (Path | None): optional quality-log CSV path override;
            defaults to config.LOG_PATH when None.

    Returns:
        Path: path to the saved .html file

    Assumptions:
        - All paths in chart_paths exist on disk
    """
    cfg = config.SCHEMA_REGISTRY[schema]
    currency_code = (currency or config.DEFAULT_CURRENCY).upper()
    tariff_value = (
        config.DEFAULT_TARIFF_PER_KWH if tariff is None else float(tariff)
    )
    narrative_text = narrative.build_narrative(results, clean_df, schema)
    stats_html = _render_stats_cards(results, clean_df, cfg, run_ids)
    fleet_html = (
        _render_fleet(results["fleet"], currency_code)
        if "fleet" in results else ""
    )
    anomaly_html = _render_anomaly_summary(results, currency_code)
    fix_html = _render_fix_first(results, tariff_value, currency_code)
    quality_html = _render_quality_note(run_ids, log_path=log_path)
    has_power_curve = "power_curve" in results
    has_plant_summary = "plant_summary" in results
    power_curve_html = (
        _render_power_curve_table(results["power_curve"], cfg)
        if has_power_curve else ""
    )
    plant_summary_html = (
        _render_plant_summary(results["plant_summary"], cfg)
        if has_plant_summary else ""
    )
    images_b64 = [_encode_image(p) for p in chart_paths]

    scatter_x_label = cfg.get("scatter_x_label", cfg["secondary_label"])
    chart_titles = [
        "Daily Energy Trend (kWh)",
        f"{scatter_x_label} vs {cfg['primary_label']}",
        "Monthly Mean Power",
        "Power Output with Anomalies Highlighted",
    ]

    html = _build_html(
        _render_hero(cfg), _render_nav(has_power_curve, has_plant_summary),
        narrative_text, stats_html, plant_summary_html, anomaly_html,
        quality_html, power_curve_html, images_b64, chart_titles, schema,
        trust_html=(
            _render_trust_scorecard(trust)
            if trust else _render_trust_placeholder()
        ),
        fix_html=fix_html,
        fleet_html=fleet_html,
        method_html=_render_method_note(cfg),
        forecast_html=_render_forecast_section(forecast, cfg) if forecast else "",
        proof_html=_render_proof_block(provenance, run_ids),
    )

    base_filename = f"report_{date.today().isoformat()}.html"
    out_path = output_dir / base_filename

    # Unique-per-day filenames — Invariant 6: never overwrite a
    # previous report (same counter pattern as export.py)
    counter = 1
    while out_path.exists():
        filename = f"report_{date.today().isoformat()}_{counter}.html"
        out_path = output_dir / filename
        counter += 1

    out_path.write_text(html, encoding="utf-8")

    return out_path


def _render_quality_note(
    run_ids: list[str] | None,
    log_path: Path | None = None,
) -> str:
    """
    Build the Data Quality note: cleaning decisions logged for the
    given run IDs, grouped by issue type and action taken.

    Parameters:
        run_ids (list[str] | None): current run UUIDs. None or empty
            yields a note saying no log data is attached.
        log_path (Path | None): optional quality-log CSV path override;
            defaults to config.LOG_PATH when None.

    Returns:
        str: HTML block, either a summary table or a plain paragraph
    """
    target_log = config.LOG_PATH if log_path is None else Path(log_path)
    normalized_ids = (
        [run_ids] if isinstance(run_ids, str) else list(run_ids or [])
    )
    if not normalized_ids or not target_log.exists():
        return "<p>No data quality log entries are attached to this report.</p>"

    with open(target_log, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [
            r for r in reader
            if r.get(config.LOG_FIELD_RUN_ID) in normalized_ids
            and int(r.get(config.LOG_FIELD_ROW_COUNT, 0) or 0) > 0
        ]

    if not rows:
        return (
            "<p>Data quality checks ran for this report; no cleaning "
            "actions were required — all rows passed validation.</p>"
        )

    summary_rows = narrative.summarize_quality_rows(rows)
    rows_html = "".join(
        f"<tr><td>{_esc(check)}</td><td>{_esc(affected)}</td></tr>"
        for check, affected in summary_rows
    )
    return (
        '<div class="table-wrap">'
        "<table><thead><tr><th>Cleaning Check</th>"
        f"<th>Rows Affected</th></tr></thead><tbody>{rows_html}</tbody></table>"
        "</div>"
    )


# ── Internal helpers ──────────────────────────────────────────────


def _encode_image(path: Path) -> str:
    """
    Read a .png file and return a base64 data URI string.

    Parameters:
        path (Path): path to the .png file

    Returns:
        str: complete data URI, e.g. "data:image/png;base64,iVBOR..."

    Assumptions:
        - path exists and is a valid PNG file
    """
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def _render_stats_cards(
    results: dict,
    clean_df: pd.DataFrame,
    cfg: dict,
    run_ids: list[str] | None,
) -> str:
    """
    Build the headline statistics as a responsive KPI card band.

    Cards come from the shared builder in narrative.py — identical
    row set and order as the Excel Summary sheet; only the value
    formatting differs (percent-suffixed ratio, thousands-comma
    counts).

    Parameters:
        results (dict): analysis results dict
        clean_df (pd.DataFrame): the clean DataFrame for this run
        cfg (dict): schema config from SCHEMA_REGISTRY
        run_ids (list[str] | None): normalised run IDs; more than
            one adds the Source Files Processed card

    Returns:
        str: HTML <div class="kpi-band"> block of cards
    """
    ratio_rows = {
        label: value
        for label, value in narrative.build_headline_stats(
            results, clean_df, cfg, run_ids
        )
    }
    cards = "".join(
        f'<div class="kpi"><div class="kpi-label">{_esc(label)}</div>'
        f'<div class="kpi-value">'
        f'{_esc(narrative.format_kpi_value(label, value, cfg))}</div></div>'
        for label, value in ratio_rows.items()
    )
    return f'<div class="kpi-band">{cards}</div>'


def _render_hero(cfg: dict) -> str:
    """
    Build the hero header: gradient title band with a SCADA meta line.

    Parameters:
        cfg (dict): schema config from SCHEMA_REGISTRY, supplying the
            asset label and the analysis interval

    Returns:
        str: hero <header> block
    """
    return (
        "<header class=\"hero\">"
        f"<h1>{_esc(cfg['asset_label'])} Operations Report</h1>"
        "<p class=\"hero-meta\">"
        f"Generated {date.today().isoformat()} "
        f"&middot; {cfg['interval_minutes']}-minute SCADA interval"
        "</p>"
        "</header>"
    )


def _render_nav(has_power_curve: bool, has_plant_summary: bool = False) -> str:
    """
    Build the sticky section navigation.

    Pure anchor links: no JavaScript keeps the report self-contained
    and safe to open offline. Optional links appear only when the
    run's schema produces those sections.

    Parameters:
        has_power_curve (bool): whether the power-curve section exists
        has_plant_summary (bool): whether the plant summary exists

    Returns:
        str: sticky <nav> block
    """
    links = [
        ("Headline Statistics", "headline-statistics"),
        ("Anomaly Summary", "anomaly-summary"),
        ("Data Quality", "data-quality"),
        ("Charts", "charts"),
    ]
    if has_plant_summary:
        links.insert(1, (config.PLANT_SUMMARY_SHEET_NAME, "plant-summary"))
    if has_power_curve:
        links.insert(-1, ("Power Curve", "power-curve"))
    items = "".join(
        f'<a href="#{slug}">{_esc(label)}</a>' for label, slug in links
    )
    return f'<nav class="section-nav">{items}</nav>'


def _render_anomaly_summary(results: dict, currency: str | None = None) -> str:
    """
    Build a structured HTML fault-breakdown table and summary for
    detected anomalies.

    Parameters:
        results (dict): must contain 'anomalies' key from detect.detect()
        currency (str | None): currency code for the lost-cost column
            (default from config)

    Returns:
        str: HTML snippet with summary paragraph and fault-breakdown
            table, or a plain paragraph when no anomalies exist

    Assumptions:
        - anomalies DataFrame contains 'anomaly_type', 'deviation', and
          'lost_energy_kwh' when non-empty
    """
    total, total_lost_kwh, breakdown_df = narrative.build_fault_breakdown(
        results.get("anomalies")
    )
    if total == 0:
        return "<p>No anomalies were flagged during this period.</p>"

    currency_code = (currency or config.DEFAULT_CURRENCY).upper()
    costs = findings.cost_by_type(results.get("anomalies"))
    has_cost = bool(costs)

    lost_str = narrative.format_lost_energy(total_lost_kwh)
    noun = "anomaly" if total == 1 else "anomalies"
    summary_p = (
        f"<p>{total:,} {noun} flagged across the reporting period "
        f"({_esc(lost_str)} estimated lost energy).</p>"
    )

    header_cells = "".join(
        f"<th>{_esc(col)}</th>" for col in breakdown_df.columns
    )
    if has_cost:
        header_cells += f"<th>Lost Cost ({_esc(currency_code)})</th>"
    row_list: list[str] = []
    for _, row in breakdown_df.iterrows():
        cost_cell = ""
        if has_cost:
            amount = costs.get(row["Fault Type"], 0.0)
            cost_cell = (
                f"<td>{_esc(findings.format_money(amount, currency_code))}</td>"
            )
        row_list.append(
            f"<tr><td>{_esc(row['Fault Type'])}</td>"
            f"<td>{int(row['Intervals Flagged']):,}</td>"
            f"<td>{float(row['Share (%)']):.1f}%</td>"
            f"<td>{float(row['Mean Deviation (kW)']):+,.1f}</td>"
            f"<td>{float(row['Estimated Lost Energy (kWh)']):,.1f}</td>"
            f"{cost_cell}</tr>"
        )
    rows_html = "".join(row_list)
    total_cost_cell = (
        f"<th>{_esc(findings.format_money(sum(costs.values()), currency_code))}</th>"
        if has_cost
        else ""
    )
    return (
        f"{summary_p}"
        '<div class="table-wrap">'
        "<table>"
        f"<thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{rows_html}</tbody>"
        "<tfoot><tr>"
        "<th>Total</th>"
        f"<th>{total:,}</th>"
        "<th>100.0%</th>"
        "<th>—</th>"
        f"<th>{total_lost_kwh:,.1f}</th>"
        f"{total_cost_cell}"
        "</tr></tfoot>"
        "</table>"
        "</div>"
    )


def _render_fix_first(results: dict, tariff: float, currency: str) -> str:
    """
    Build the report-cover box: the three highest-cost findings.

    Parameters:
        results (dict): analysis results; 'anomalies' is the priced ledger
        tariff (float): money per kWh used in the pricing
        currency (str): currency code

    Returns:
        str: HTML block, or "" when there are no priced findings
    """
    top = findings.top_findings(results.get("anomalies"))
    if not top:
        return ""
    items = "".join(
        f"<li><strong>{_esc(item['label'])}</strong> — "
        f"{item['intervals']:,} intervals, "
        f"{item['lost_kwh']:,.1f} kWh, "
        f"<strong>{_esc(findings.format_money(item['cost'], currency))}</strong></li>"
        for item in top
    )
    return (
        '<section id="fix-first">'
        '<div class="callout">'
        "<h2>Fix these three this week</h2>"
        f"<ol>{items}</ol>"
        f"<p>Priced at {_esc(currency)} {tariff:,.2f} per kWh "
        "(set it with --tariff).</p>"
        "</div>"
        "</section>"
    )


def _render_plant_summary(plant_df: pd.DataFrame, cfg: dict) -> str:
    """
    Build the plant summary HTML section.

    Small runs (<= HTML_PLANT_SUMMARY_MAX_INTERVAL_ROWS) show every plant
    interval directly. Larger multi-day runs aggregate to one row per
    (plant, day) so the HTML report remains scannable, while full
    interval-level detail stays in the Excel Plant Summary sheet.

    Parameters:
        plant_df (pd.DataFrame): analyse's plant-level result
        cfg (dict): schema config from config.SCHEMA_REGISTRY

    Returns:
        str: complete HTML section, or "" when no rows exist
    """
    if plant_df.empty:
        return ""

    if len(plant_df) > config.HTML_PLANT_SUMMARY_MAX_INTERVAL_ROWS:
        return _render_daily_plant_summary(plant_df, cfg)

    headers = narrative.plant_summary_headers(cfg)
    columns = [col for col in headers if col in plant_df.columns]
    header_cells = "".join(
        f"<th>{_esc(headers[col])}</th>" for col in columns
    )

    rows_html = ""
    for _, row in plant_df.iterrows():
        cells = []
        for col in columns:
            value = row[col]
            if pd.isna(value):
                text = ""
            elif isinstance(value, pd.Timestamp):
                text = value.strftime("%Y-%m-%d %H:%M")
            elif col == cfg["ratio_name"]:
                text = f"{float(value):,.3f}"
            elif isinstance(value, float):
                text = f"{value:,.2f}"
            else:
                text = str(value)
            cells.append(f"<td>{_esc(text)}</td>")
        rows_html += "<tr>" + "".join(cells) + "</tr>"

    return (
        f'<h2 id="plant-summary">{_esc(config.PLANT_SUMMARY_SHEET_NAME)}</h2>'
        '<div class="table-wrap">'
        f"<table><thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
        "</div>"
    )


def _render_daily_plant_summary(plant_df: pd.DataFrame, cfg: dict) -> str:
    """
    Render a compact daily roll-up of plant_df for large HTML reports.

    Parameters:
        plant_df (pd.DataFrame): interval-level plant summary
        cfg (dict): schema config from config.SCHEMA_REGISTRY

    Returns:
        str: complete HTML section with a daily summary table
    """
    daily = narrative.rollup_plant_summary(plant_df, cfg)
    header_cells = "".join(f"<th>{_esc(h)}</th>" for h in daily.columns)

    rows_html = ""
    for _, row in daily.iterrows():
        ratio_val = row.iloc[5]
        ref_val = row.iloc[3]
        ratio_txt = "" if pd.isna(ratio_val) else f"{float(ratio_val):,.3f}"
        ref_txt = "" if pd.isna(ref_val) else f"{float(ref_val):,.1f}"
        rows_html += (
            "<tr>"
            f"<td>{_esc(row.iloc[0])}</td>"
            f"<td>{_esc(row.iloc[1])}</td>"
            f"<td>{float(row.iloc[2]):,.1f}</td>"
            f"<td>{ref_txt}</td>"
            f"<td>{int(row.iloc[4])}</td>"
            f"<td>{ratio_txt}</td>"
            "</tr>"
        )

    note = (
        f"<p>Showing daily roll-up ({len(daily):,} plant-day rows from "
        f"{len(plant_df):,} {cfg['interval_minutes']}-minute intervals). "
        "Full interval rows are exported in the Excel workbook's "
        f"{_esc(config.PLANT_SUMMARY_SHEET_NAME)} sheet.</p>"
    )
    return (
        f'<h2 id="plant-summary">{_esc(config.PLANT_SUMMARY_SHEET_NAME)}</h2>'
        f"{note}"
        '<div class="table-wrap">'
        f"<table><thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
        "</div>"
    )


def _render_power_curve_table(power_curve_df: pd.DataFrame, cfg: dict) -> str:
    """
    Build the measured power curve table (IEC 61400-12-1 bins), with
    the data-sufficiency flag rendered as Yes/No. Headers come from
    narrative.power_curve_headers — one definition shared with the
    Excel sheet.

    Parameters:
        power_curve_df (pd.DataFrame): analyse's power-curve result
        cfg (dict): schema config from config.SCHEMA_REGISTRY

    Returns:
        str: complete HTML section, or "" for an empty curve
    """
    if power_curve_df.empty:
        return ""

    headers = narrative.power_curve_headers(cfg)
    bin_header = narrative.power_curve_bin_header(cfg)

    header_cells = f"<th>{_esc(bin_header)}</th>" + "".join(
        f"<th>{_esc(label)}</th>" for label in headers.values()
    )
    rows_html = "".join(
        f"<tr><td>{_esc(interval)}</td>"
        + f"<td>{row['mean_secondary']:.2f}</td>"
        + f"<td>{row['mean_primary']:,.1f}</td>"
        + f"<td>{row['mean_reference']:,.1f}</td>"
        + f"<td>{int(row['count']):,}</td>"
        + f"<td>{'Yes' if row['sufficient'] else 'No'}</td></tr>"
        for interval, row in power_curve_df.iterrows()
    )
    section = config.POWER_CURVE_SHEET_NAME
    return (
        f'<h2 id="power-curve">{_esc(section)}</h2>'
        '<div class="table-wrap">'
        f"<table><thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{rows_html}</tbody></table>"
        "</div>"
    )


def _build_html(
    hero_html: str,
    nav_html: str,
    narrative_text: str,
    stats_cards_html: str,
    plant_summary_html: str,
    anomaly_html: str,
    quality_html: str,
    power_curve_html: str,
    images_b64: list[str],
    chart_titles: list[str],
    schema: str,
    trust_html: str = "",
    fix_html: str = "",
    fleet_html: str = "",
    method_html: str = "",
    forecast_html: str = "",
    proof_html: str = "",
) -> str:
    """
    Assemble the full HTML document as a single string.

    Parameters:
        hero_html (str): gradient hero header block
        nav_html (str): sticky section navigation block
        narrative_text (str): narrative paragraph
        stats_cards_html (str): KPI card band from _render_stats_cards
        plant_summary_html (str): plant-interval table, or "" when the
            schema produces no plant summary
        anomaly_html (str): anomaly summary HTML block
        quality_html (str): data quality note HTML block
        power_curve_html (str): measured power curve section, or ""
            when the schema has no power-curve analysis
        images_b64 (list[str]): base64 data URIs, one per chart
        chart_titles (list[str]): plain-English titles, same order
        schema (str): active schema name — used via the registry's
                      asset_label in the page title

    Returns:
        str: complete, valid, self-contained HTML document
    """
    schema_label = _esc(config.SCHEMA_REGISTRY[schema]["asset_label"])
    charts_html = "".join(
        f'<div class="chart"><h3>{_esc(title)}</h3>'
        f'<img src="{img}" alt="{_esc(title)}"></div>'
        for title, img in zip(chart_titles, images_b64)
    )
    safe_narrative = _esc(narrative_text)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{schema_label} Operations Report</title>
<style>
  :root {{ --bg: #F4F7FA; --card: #FFFFFF; --ink: #17233B;
          --muted: #5B6B85; --navy: #14263F; --deep: #1B3A5C;
          --teal: #2A7F8F; --line: #E3EAF2; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: system-ui, -apple-system, "Segoe UI", Roboto,
         Arial, sans-serif; max-width: 960px; margin: 40px auto;
         padding: 0 20px; color: var(--ink);
         background: var(--bg); line-height: 1.55; }}
  header.hero {{ background: linear-gradient(135deg, var(--navy) 0%,
                var(--deep) 55%, var(--teal) 100%); color: #FFFFFF;
                border-radius: 14px; padding: 34px 36px;
                margin-bottom: 24px; }}
  header.hero h1 {{ color: #FFFFFF; border: none; padding: 0; margin: 0 0 8px;
                   font-size: 1.9em; letter-spacing: -0.01em; }}
  .hero-meta {{ margin: 0; color: #BFD9E2; font-size: 0.9em;
              text-transform: uppercase; letter-spacing: 0.08em; }}
  nav.section-nav {{ position: sticky; top: 0; z-index: 10; display: flex;
                   flex-wrap: wrap; gap: 10px 22px;
                   background: rgba(255, 255, 255, 0.95);
                   border: 1px solid var(--line); border-radius: 12px;
                   padding: 12px 18px; margin-bottom: 8px; }}
  nav.section-nav a {{ color: var(--muted); text-decoration: none;
                     font-weight: 600; font-size: 0.92em;
                     white-space: nowrap; }}
  nav.section-nav a:hover {{ color: var(--teal); }}
  p.narrative {{ font-size: 1.05em; line-height: 1.65;
                background: var(--card); padding: 20px 22px;
                border-radius: 12px; border: 1px solid var(--line); }}
  .kpi-band {{ display: grid; gap: 14px;
             grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
             margin: 18px 0; }}
  .kpi {{ background: var(--card); border: 1px solid var(--line);
        border-radius: 12px; padding: 14px 16px; }}
  .kpi-label {{ font-size: 0.76em; font-weight: 700;
              text-transform: uppercase; letter-spacing: 0.07em;
              color: var(--muted); margin-bottom: 6px; }}
  .kpi-value {{ font-size: 1.4em; font-weight: 700;
              letter-spacing: -0.01em; }}
  .callout {{ background: var(--card); border: 1px solid var(--line);
             border-radius: 12px; padding: 14px 16px; margin: 18px 0; }}
  .trust-grade {{ display: inline-block; font-size: 1.6em; font-weight: 700;
                 color: var(--deep); margin-right: 10px;
                 vertical-align: middle; }}
  h2 {{ color: var(--deep); margin-top: 40px; }}
  h3 {{ color: var(--deep); }}
  .table-wrap {{ overflow-x: auto; margin: 20px 0;
                border-radius: 10px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 0;
          background: var(--card); border-radius: 10px; }}
  th, td {{ border: 1px solid var(--line); padding: 9px 12px;
          text-align: left; }}
  th {{ background: var(--deep); color: white; }}
  tr:nth-child(even) td {{ background: #FAFCFE; }}
  .chart {{ margin: 30px 0; background: var(--card);
          border: 1px solid var(--line); border-radius: 12px;
          padding: 16px; }}
  .chart img {{ max-width: 100%; border-radius: 8px; display: block; }}
  footer {{ margin-top: 50px; font-size: 0.85em; color: var(--muted);
          text-align: center; }}
  @page {{ size: A4; margin: 14mm; }}
  tr, .kpi {{ page-break-inside: avoid; }}
  thead {{ display: table-header-group; }}
  @media print {{
    nav.section-nav {{ display: none; }}
    body {{ background: #FFFFFF; margin: 0; }}
    .chart, .kpi {{ page-break-inside: avoid; }}
  }}


  @media (max-width: 640px) {{
    header.hero {{ padding: 24px; }}
    header.hero h1 {{ font-size: 1.4em; }}
  }}
</style>
</head>
<body>
  {hero_html}
  {nav_html}
  <p id="summary" class="narrative">{safe_narrative}</p>

  {fix_html}

  {trust_html}

  <h2 id="headline-statistics">Headline Statistics</h2>
  {stats_cards_html}

  {fleet_html}

  {plant_summary_html}

  <h2 id="anomaly-summary">Anomaly Summary</h2>
  {anomaly_html}

  <h2 id="data-quality">Data Quality</h2>
  {quality_html}

  {power_curve_html}

  {forecast_html}

  <h2 id="charts">Charts</h2>
  {charts_html}

  {method_html}

  {proof_html}

  <footer>Generated by {_esc(config.APP_NAME)}</footer>
</body>
</html>"""


def _render_trust_placeholder() -> str:
    """
    Build the Trust block placeholder.

    The graded data-trust scorecard (completeness, timestamp integrity,
    sensor plausibility, duplicates) is the next milestone; this block
    reserves its place at the top of the report.

    Returns:
        str: Trust section HTML block
    """
    return (
        '<section id="trust">'
        "<h2>Trust</h2>"
        '<div class="callout"><strong>Data Trust grade — next release.</strong> '
        "This version reports its cleaning decisions under Data Quality. The "
        "graded trust scorecard (completeness, timestamp integrity, sensor "
        "plausibility, duplicates) ships in the next milestone.</div>"
        "</section>"
    )


def _render_forecast_section(forecast: dict, cfg: dict) -> str:
    """
    Build the Forecast section: probabilistic backtest metrics and an
    honest verdict against the persistence baseline.

    Parameters:
        forecast (dict): {'horizon_steps', 'metrics', 'n_predictions'}
        cfg (dict): SCHEMA_REGISTRY entry for the active schema

    Returns:
        str: Forecast section HTML block
    """
    metrics = forecast["metrics"]
    horizon_steps = int(forecast["horizon_steps"])
    interval_minutes = int(cfg.get("interval_minutes") or 0)
    hours = horizon_steps * interval_minutes / 60.0
    skill = float(metrics.get("skill_score_mae", 0.0))
    verdict = (
        "beats persistence"
        if skill > 0
        else "does not beat persistence yet — read it as persistence"
    )
    rows = [
        (
            "Horizon",
            f"{horizon_steps} step(s) = {hours:.1f} h at a "
            f"{interval_minutes}-min cadence",
        ),
        ("Out-of-fold predictions", f"{int(metrics.get('n_predictions', 0)):,}"),
        ("MAE (P50)", f"{float(metrics.get('mae', 0.0)):,.2f} kW"),
        ("nMAE (P50)", f"{float(metrics.get('nmae', 0.0)):.3%}"),
        ("RMSE (P50)", f"{float(metrics.get('rmse', 0.0)):,.2f} kW"),
        ("nRMSE (P50)", f"{float(metrics.get('nrmse', 0.0)):.3%}"),
        ("Skill vs persistence (MAE)", f"{skill:+.1%} — {verdict}"),
        (
            "P10–P90 interval coverage",
            f"{float(metrics.get('coverage', 0.0)):.1%} of outcomes fell inside the band",
        ),
    ]
    for q_col in ("pinball_p10", "pinball_p50", "pinball_p90"):
        if q_col in metrics:
            label = q_col.replace("pinball_", "Pinball ").upper()
            rows.append((label, f"{float(metrics[q_col]):,.3f}"))
    body = "".join(
        f"<tr><td>{_esc(label)}</td><td>{_esc(value)}</td></tr>"
        for label, value in rows
    )
    return (
        '<section id="forecast">'
        "<h2>Forecast</h2>"
        f'<div class="table-wrap"><table>{body}</table></div>'
        "<p>Backtest only: chronological TimeSeriesSplit with a purge gap "
        "equal to the horizon, and every lag and rolling feature shifted by "
        "at least the horizon. P10/P50/P90 are quantile forecasts of power. "
        "Skill above 0% means the P50 forecast reduced error against the "
        "persistence baseline; that is the only claim this report makes.</p>"
        "</section>"
    )


def _render_proof_block(provenance: dict | None, run_ids: list[str] | None) -> str:
    """
    Build the Proof section: tool version, fingerprints, parameters,
    run timestamp, run IDs, and the machine-readable proof payload the
    --verify command reads.

    Parameters:
        provenance (dict | None): {'app', 'version', 'dataset_fingerprint',
            'parameters', 'report_fingerprint', 'generated_at'}
        run_ids (list[str] | None): quality-log UUIDs for this run

    Returns:
        str: Proof section HTML block
    """
    info = provenance or {}
    run_text = ", ".join(run_ids) if run_ids else "n/a"
    params = info.get("parameters") or {}
    param_text = ", ".join(f"{key}={value}" for key, value in params.items())
    rows = [
        (
            "Tool",
            f"{info.get('app', config.APP_NAME)} "
            f"{info.get('version', config.APP_VERSION)}",
        ),
        (
            "Dataset fingerprint",
            info.get("dataset_fingerprint") or "n/a (in-memory input)",
        ),
        ("Parameters", param_text or "n/a"),
        ("Report fingerprint", info.get("report_fingerprint") or "n/a"),
        ("Generated at", info.get("generated_at") or "n/a"),
        ("Run ID(s)", run_text),
    ]
    body = "".join(
        f"<tr><td>{_esc(label)}</td><td>{_esc(value)}</td></tr>"
        for label, value in rows
    )
    proof_html = ""
    if provenance:
        payload = json.dumps(
            {
                "dataset_fingerprint": info.get("dataset_fingerprint"),
                "parameters": params,
                "report_fingerprint": info.get("report_fingerprint"),
            },
            sort_keys=True,
        ).replace("<", "\\u003c")
        proof_html = (
            f'<script type="application/json" id="almanac-proof">'
            f"{payload}</script>"
        )
    return (
        '<section id="proof">'
        "<h2>Proof</h2>"
        f'<div class="table-wrap"><table>{body}</table></div>'
        "<p>Re-check this report with <code>python main.py --verify "
        "REPORT.html --file INPUT.csv --schema SCHEMA</code>.</p>"
        f"{proof_html}"
        "</section>"
    )


def _render_method_note(cfg: dict) -> str:
    """
    Build the Method note appendix: how each number is produced, with
    its source, in plain English.

    Parameters:
        cfg (dict): schema config from config.SCHEMA_REGISTRY

    Returns:
        str: Method section HTML block
    """
    weights = ", ".join(
        f"{config.TRUST_SUBSCORE_LABELS[key]} {config.TRUST_WEIGHTS[key]:.0%}"
        for key in config.TRUST_WEIGHTS
    )
    strategy = cfg.get("anomaly", {}).get("strategy", "n/a")
    notes = [
        (
            "Data Trust grade",
            "Computed over the raw upload before cleaning: completeness "
            "(share of non-empty cells in the schema contract), timestamp "
            "integrity (share of timestamps that parse under the registered "
            "format × share of the expected cadence grid), sensor "
            "plausibility (values inside the registry bounds) and duplicates. "
            f"Weights: {weights}. Grade bounds live in config.TRUST_GRADE_BOUNDS.",
        ),
        (
            "Performance",
            "Energy is power × interval hours. The efficiency ratio is actual "
            "÷ reference on operational rows. "
            + (cfg.get("methodology_note") or ""),
        ),
        (
            "Findings",
            f"Anomaly strategy '{strategy}' — thresholds, rolling windows and "
            "peer rules live in config.SCHEMA_REGISTRY[schema]['anomaly'] and "
            "the ANOMALY_* constants. Lost energy is max(0, expected − "
            "actual) × interval hours; its cost is lost kWh × the tariff "
            "shown in the Proof block.",
        ),
        (
            "Forecast",
            "Backtest only: chronological TimeSeriesSplit with a purge gap "
            "equal to the horizon, lags and rolling features shifted by at "
            "least the horizon, P10/P50/P90 quantiles clipped to physical "
            "bounds, skill scored against persistence (wind) or clear-sky "
            "smart persistence (solar).",
        ),
        (
            "Sources",
            "IEC 61400-12-1:2022 (wind power curve), IEC 61724-1/61724-3 "
            "(PV performance monitoring), NREL OpenOA and pvlib-python.",
        ),
    ]
    blocks = "".join(
        f"<h3>{_esc(title)}</h3><p>{_esc(text)}</p>" for title, text in notes
    )
    return (
        '<section id="method">'
        "<h2>Method note</h2>"
        f"{blocks}"
        "</section>"
    )



def _render_trust_scorecard(trust: dict) -> str:
    """
    Build the Trust block: letter grade, four sub-scores and the fix list
    for the raw upload.

    Parameters:
        trust (dict): output of trust.assess_trust() or trust.combine_trust()

    Returns:
        str: Trust section HTML block
    """
    grade = _esc(trust["grade"])
    score = float(trust["score"])
    rows = "".join(
        f"<tr><td>{_esc(config.TRUST_SUBSCORE_LABELS[key])}</td>"
        f"<td>{float(trust['subscores'][key]):.1f} / 100</td></tr>"
        for key in config.TRUST_SUBSCORE_LABELS
    )
    findings = trust.get("findings") or []
    items = "".join(f"<li>{_esc(finding)}</li>" for finding in findings)
    return (
        '<section id="trust">'
        "<h2>Trust</h2>"
        '<div class="callout">'
        f'<span class="trust-grade">{grade}</span>'
        f"<strong>Data Trust score {score:.1f} / 100</strong> — graded over "
        f"{int(trust.get('rows', 0)):,} raw rows before cleaning."
        "</div>"
        f'<div class="table-wrap"><table>{rows}</table></div>'
        "<h3>What to fix first</h3>"
        f"<ul>{items}</ul>"
        "</section>"
    )



def _render_fleet(fleet_df, currency: str | None = None) -> str:
    """
    Build the Fleet block: one card per plant, portfolio totals and the
    ranking by lost energy per MW of observed peak output.

    Parameters:
        fleet_df (pd.DataFrame): output of fleet.build_fleet()
        currency (str | None): currency code for the cost column

    Returns:
        str: Fleet section HTML block, or "" when the frame is empty
    """
    if fleet_df is None or len(fleet_df) == 0:
        return ""
    currency_code = (currency or config.DEFAULT_CURRENCY).upper()
    cost_col = f"Lost Cost ({currency_code})"

    def _cell(value: object) -> str:
        """Format one fleet-table cell for HTML."""
        if isinstance(value, float):
            return _esc(f"{value:,.1f}")
        return _esc(value)

    cards = "".join(
        f'<div class="kpi"><div class="kpi-label">{_esc(row["Plant"])}</div>'
        f'<div class="kpi-value">{float(row["Lost per MW (kWh/MW)"]):,.1f}'
        " kWh/MW lost</div></div>"
        for _, row in fleet_df.iterrows()
    )
    header = "".join(f"<th>{_esc(col)}</th>" for col in fleet_df.columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{_cell(v)}</td>" for v in row.tolist()) + "</tr>"
        for _, row in fleet_df.iterrows()
    )
    totals = {
        "Plant": "Fleet total",
        "Rows": f"{int(fleet_df['Rows'].sum()):,}",
        "Energy (kWh)": f"{float(fleet_df['Energy (kWh)'].sum()):,.1f}",
        "Anomalies": f"{int(fleet_df['Anomalies'].sum()):,}",
        "Lost Energy (kWh)": f"{float(fleet_df['Lost Energy (kWh)'].sum()):,.1f}",
        cost_col: (
            findings.format_money(float(fleet_df[cost_col].sum()), currency_code)
            if cost_col in fleet_df.columns else "—"
        ),
    }
    footer = "".join(
        f"<th>{_esc(totals.get(col, '—'))}</th>" for col in fleet_df.columns
    )
    return (
        '<section id="fleet">'
        "<h2>Fleet</h2>"
        f'<div class="kpi-band">{cards}</div>'
        '<div class="table-wrap"><table>'
        f"<thead><tr>{header}</tr></thead>"
        f"<tbody>{body}</tbody>"
        f"<tfoot><tr>{footer}</tr></tfoot>"
        "</table></div>"
        "<p>Ranked by estimated lost energy per MW of observed peak output "
        "across the plants in this run.</p>"
        "</section>"
    )
