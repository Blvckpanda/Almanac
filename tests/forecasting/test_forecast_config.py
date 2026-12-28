"""Tests for config.SCHEMA_REGISTRY alignment and architectural layer boundaries."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from forecasting import config


def test_schema_registry_contains_wind_solar_and_solar_weather() -> None:
    """Verify supported schemas match energy-data-dashboard wind/solar contracts."""
    assert set(config.SCHEMA_REGISTRY) == {"wind", "solar", "solar_weather"}

    wind = config.SCHEMA_REGISTRY["wind"]
    assert wind["datetime_col"] == "Date/Time"
    assert wind["date_format"] == "%d %m %Y %H:%M"
    assert "%Y-%m-%d %H:%M:%S" in wind["alternate_date_formats"]
    assert wind["interval_minutes"] == 10
    assert wind["target_col"] == "LV ActivePower (kW)"
    assert set(wind["required_columns"]) == {
        "Date/Time",
        "LV ActivePower (kW)",
        "Wind Speed (m/s)",
        "Theoretical_Power_Curve (KWh)",
        "Wind Direction (°)",
    }

    solar = config.SCHEMA_REGISTRY["solar"]
    assert solar["datetime_col"] == "DATE_TIME"
    assert solar["date_format"] == "%d-%m-%Y %H:%M"
    assert solar["interval_minutes"] == 15
    assert solar["plant_col"] == "PLANT_ID"
    assert solar["asset_id_col"] == "SOURCE_KEY"
    assert solar["dc_power_col"] == "DC_POWER"
    assert solar["target_col"] == "AC_POWER"

    sw = config.SCHEMA_REGISTRY["solar_weather"]
    assert sw["irradiance_scale_to_wm2"] == 1000.0
    assert sw["min_irradiance_wm2"] == 50.0
    assert "IRRADIATION" in sw["weather_required_columns"]
    assert "AMBIENT_TEMPERATURE" in sw["weather_required_columns"]
    assert "MODULE_TEMPERATURE" in sw["weather_required_columns"]


def test_get_schema_config_rejects_unknown_schema() -> None:
    """Requesting an unknown schema must raise a plain-English ValueError."""
    with pytest.raises(ValueError, match="Unsupported schema"):
        config.get_schema_config("geothermal")


def test_quantile_col_name_formatting() -> None:
    """Quantile column helper maps probabilities to canonical labels."""
    assert config.quantile_col_name(0.1) == "p10"
    assert config.quantile_col_name(0.5) == "p50"
    assert config.quantile_col_name(0.9) == "p90"
    assert config.quantile_col_name(0.05) == "p05"
    with pytest.raises(ValueError):
        config.quantile_col_name(1.0)


def test_no_lateral_stage_imports() -> None:
    """Stage modules must only import config (no lateral imports between sibling stages)."""
    pkg_dir = Path(__file__).resolve().parents[2] / "forecasting"
    stage_modules = {"schemas", "ingest", "features", "baselines", "models", "metrics"}

    for mod_name in stage_modules:
        tree = ast.parse((pkg_dir / f"{mod_name}.py").read_text(encoding="utf-8"))
        imported_siblings: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "forecasting":
                for alias in node.names:
                    if alias.name in stage_modules and alias.name != mod_name:
                        imported_siblings.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith("forecasting."):
                    sub = node.module.split(".")[1]
                    if sub in stage_modules and sub != mod_name:
                        imported_siblings.add(sub)
        assert not imported_siblings, (
            f"Stage module '{mod_name}' has forbidden lateral imports: {imported_siblings}"
        )
