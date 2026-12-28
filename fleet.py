"""
fleet.py

Portfolio roll-up for batch runs: one row per plant (each source file)
plus the fleet ranking by lost energy per MW of observed peak output.
The table is the input of the HTML Fleet block.
"""

from __future__ import annotations

import pandas as pd

import config


def build_fleet(
    clean_df: pd.DataFrame,
    anomalies_df: pd.DataFrame | None,
    schema: str,
    currency: str | None = None,
) -> pd.DataFrame:
    """
    Build the per-plant fleet table for a batch run.

    Parameters:
        clean_df (pd.DataFrame): concatenated clean frame carrying a
            'source_file' column
        anomalies_df (pd.DataFrame | None): priced anomaly ledger
        schema (str): registered schema name in config.SCHEMA_REGISTRY
        currency (str | None): currency code printed in the cost header

    Returns:
        pd.DataFrame: one row per plant, ranked by lost kWh per MW, with
            columns Plant, Rows, Energy (kWh), Mean Power (kW),
            Observed Peak (kW), Anomalies, Lost Energy (kWh),
            Lost Cost (currency), Lost per MW (kWh/MW)

    Assumptions:
        - clean_df is the batch concatenation; without 'source_file'
          the fleet is empty.
    """
    if clean_df.empty or "source_file" not in clean_df.columns:
        return pd.DataFrame()
    cfg = config.SCHEMA_REGISTRY[schema]
    interval_hours = float(cfg["interval_minutes"]) / 60.0
    power_col = cfg["primary_power_col"]
    currency_code = (currency or config.DEFAULT_CURRENCY).upper()
    cost_label = f"Lost Cost ({currency_code})"

    lost_by_file: dict = {}
    count_by_file: dict = {}
    cost_by_file: dict = {}
    has_ledger = (
        anomalies_df is not None
        and not anomalies_df.empty
        and "source_file" in anomalies_df.columns
    )
    if has_ledger:
        grouped = anomalies_df.groupby("source_file")
        if "lost_energy_kwh" in anomalies_df.columns:
            lost_by_file = grouped["lost_energy_kwh"].sum().to_dict()
        count_by_file = grouped.size().to_dict()
        if config.FINDINGS_COST_COLUMN in anomalies_df.columns:
            cost_by_file = grouped[config.FINDINGS_COST_COLUMN].sum().to_dict()

    rows: list[dict] = []
    for name, group in clean_df.groupby("source_file", sort=True):
        power = pd.to_numeric(group[power_col], errors="coerce").fillna(0.0)
        peak_kw = float(power.max()) if len(power) else 0.0
        energy_kwh = float(power.sum()) * interval_hours
        lost_kwh = float(lost_by_file.get(name, 0.0))
        per_mw = round(lost_kwh / (peak_kw / 1000.0), 1) if peak_kw > 0 else 0.0
        rows.append(
            {
                "Plant": str(name),
                "Rows": int(len(group)),
                "Energy (kWh)": round(energy_kwh, 1),
                "Mean Power (kW)": round(float(power.mean()), 1),
                "Observed Peak (kW)": round(peak_kw, 1),
                "Anomalies": int(count_by_file.get(name, 0)),
                "Lost Energy (kWh)": round(lost_kwh, 1),
                cost_label: round(float(cost_by_file.get(name, 0.0)), 2),
                "Lost per MW (kWh/MW)": per_mw,
            }
        )
    fleet = pd.DataFrame(rows).sort_values(
        "Lost per MW (kWh/MW)", ascending=False
    )
    return fleet.reset_index(drop=True)
