"""
test_fleet.py

Tests for the portfolio roll-up: per-plant cards, totals and the
ranking by lost energy per MW of observed peak output.
"""

import pandas as pd

import config
import fleet
import html_export


def _batch_frame(wind_df: pd.DataFrame) -> pd.DataFrame:
    """Two plants (source files) with different peaks and lost energy."""
    a = wind_df.copy()
    a.insert(0, "source_file", "site_a.csv")
    a[config.COL_ACTIVE_POWER] = 100.0
    b = wind_df.copy()
    b.insert(0, "source_file", "site_b.csv")
    b[config.COL_ACTIVE_POWER] = 200.0
    return pd.concat([a, b], ignore_index=True)


def _ledger() -> pd.DataFrame:
    """Priced anomalies: site_a lost 60 kWh, site_b lost 100 kWh."""
    return pd.DataFrame(
        {
            "source_file": ["site_a.csv", "site_b.csv"],
            "anomaly_type": [
                config.ANOMALY_TYPE_CURTAILMENT,
                config.ANOMALY_TYPE_CURTAILMENT,
            ],
            "lost_energy_kwh": [60.0, 100.0],
            config.FINDINGS_COST_COLUMN: [6.0, 10.0],
        }
    )


def test_build_fleet_ranks_by_lost_per_mw(wind_df):
    """Ranking is by lost kWh per MW of observed peak, not by raw kWh."""
    table = fleet.build_fleet(_batch_frame(wind_df), _ledger(), "wind", "USD")
    assert list(table["Plant"]) == ["site_a.csv", "site_b.csv"]
    # site_a: 60 kWh over a 0.1 MW peak = 600 kWh/MW; site_b: 500 kWh/MW
    assert table.loc[0, "Lost per MW (kWh/MW)"] == 600.0
    assert table.loc[1, "Lost per MW (kWh/MW)"] == 500.0
    assert table.loc[0, "Lost Cost (USD)"] == 6.0
    assert table.loc[0, "Observed Peak (kW)"] == 100.0
    assert table.loc[0, "Anomalies"] == 1


def test_build_fleet_without_source_file_is_empty(wind_df):
    """A single-file run has no fleet table."""
    assert fleet.build_fleet(wind_df, None, "wind").empty
    assert fleet.build_fleet(pd.DataFrame(), None, "wind").empty


def test_render_fleet_shows_cards_ranking_and_totals(wind_df):
    """The HTML block carries a card per plant, the table and the totals."""
    table = fleet.build_fleet(_batch_frame(wind_df), _ledger(), "wind", "USD")
    html = html_export._render_fleet(table, "USD")
    assert 'id="fleet"' in html
    assert "site_a.csv" in html and "site_b.csv" in html
    assert "Fleet total" in html
    assert "$16.00" in html
    assert "Lost per MW (kWh/MW)" in html
    assert html_export._render_fleet(pd.DataFrame(), "USD") == ""
