"""
findings.py

Money view of the anomaly ledger: prices each finding's estimated lost
energy at a tariff, ranks fault types by cost, and totals what the
period cost. Defaults live in config.py — no threshold here.
"""

from __future__ import annotations

import pandas as pd

import config


def format_money(amount: float, currency: str | None = None) -> str:
    """
    Format an amount with the currency symbol, or its code when unknown.

    Parameters:
        amount (float): money value
        currency (str | None): ISO-style currency code (default from config)

    Returns:
        str: e.g. "₦12,345.00" or "CHF 12,345.00"
    """
    code = (currency or config.DEFAULT_CURRENCY).upper()
    symbol = config.CURRENCY_SYMBOLS.get(code)
    prefix = symbol if symbol else f"{code} "
    return f"{prefix}{float(amount):,.2f}"


def price_ledger(
    anomalies_df: pd.DataFrame | None, tariff_per_kwh: float
) -> pd.DataFrame:
    """
    Return a copy of the anomaly ledger with a cost column added.

    Parameters:
        anomalies_df (pd.DataFrame | None): output of detect.detect()
        tariff_per_kwh (float): money per kWh (>= 0)

    Returns:
        pd.DataFrame: non-mutated copy carrying config.FINDINGS_COST_COLUMN
    """
    if anomalies_df is None:
        return pd.DataFrame()
    work = anomalies_df.copy()
    if work.empty:
        work[config.FINDINGS_COST_COLUMN] = pd.Series(dtype="float64")
        return work
    lost = work["lost_energy_kwh"] if "lost_energy_kwh" in work.columns else 0.0
    lost = pd.to_numeric(lost, errors="coerce").fillna(0.0)
    work[config.FINDINGS_COST_COLUMN] = (lost * float(tariff_per_kwh)).round(2)
    return work


def total_cost(anomalies_df: pd.DataFrame | None) -> float:
    """
    Sum the priced cost column.

    Parameters:
        anomalies_df (pd.DataFrame | None): priced anomaly ledger

    Returns:
        float: total cost, 0.0 when the ledger is empty or unpriced
    """
    if (
        anomalies_df is None
        or anomalies_df.empty
        or config.FINDINGS_COST_COLUMN not in anomalies_df.columns
    ):
        return 0.0
    return float(anomalies_df[config.FINDINGS_COST_COLUMN].sum())


def cost_by_type(anomalies_df: pd.DataFrame | None) -> dict[str, float]:
    """
    Map each plain-English fault label to its total cost.

    Parameters:
        anomalies_df (pd.DataFrame | None): priced anomaly ledger

    Returns:
        dict[str, float]: {fault label: cost}, empty when unpriced
    """
    if (
        anomalies_df is None
        or anomalies_df.empty
        or config.FINDINGS_COST_COLUMN not in anomalies_df.columns
        or "anomaly_type" not in anomalies_df.columns
    ):
        return {}
    grouped = anomalies_df.groupby("anomaly_type")[config.FINDINGS_COST_COLUMN].sum()
    return {
        config.ANOMALY_TYPE_LABELS.get(key, str(key)): round(float(value), 2)
        for key, value in grouped.items()
    }


def top_findings(
    anomalies_df: pd.DataFrame | None, limit: int | None = None
) -> list[dict]:
    """
    Rank fault types by cost and return the most expensive ones.

    Parameters:
        anomalies_df (pd.DataFrame | None): priced anomaly ledger
        limit (int | None): how many findings to return (default
            config.FINDINGS_TOP_N)

    Returns:
        list[dict]: each {'label', 'intervals', 'lost_kwh', 'cost'},
            highest cost first
    """
    if (
        anomalies_df is None
        or anomalies_df.empty
        or config.FINDINGS_COST_COLUMN not in anomalies_df.columns
        or "anomaly_type" not in anomalies_df.columns
    ):
        return []
    count = config.FINDINGS_TOP_N if limit is None else int(limit)
    grouped = anomalies_df.groupby("anomaly_type").agg(
        intervals=("anomaly_type", "size"),
        lost_kwh=("lost_energy_kwh", "sum"),
        cost=(config.FINDINGS_COST_COLUMN, "sum"),
    )
    grouped = grouped.sort_values("cost", ascending=False).head(count)
    return [
        {
            "label": config.ANOMALY_TYPE_LABELS.get(key, str(key)),
            "intervals": int(row["intervals"]),
            "lost_kwh": float(row["lost_kwh"]),
            "cost": round(float(row["cost"]), 2),
        }
        for key, row in grouped.iterrows()
    ]
