"""Tests for Pydantic v2 contracts and canonical DataFrame validation."""

from __future__ import annotations

import pandas as pd
import pytest

from forecasting import config, schemas


def test_site_metadata_requires_lat_lon_pair() -> None:
    """SiteMetadata must reject a lone latitude without longitude."""
    with pytest.raises(ValueError, match="latitude and longitude"):
        schemas.SiteMetadata(site_id="site_1", asset_type="solar", latitude=39.7)

    site = schemas.SiteMetadata(
        site_id="site_1",
        asset_type="solar",
        latitude=39.7,
        longitude=-105.1,
        nameplate_kw=250.0,
    )
    assert site.nameplate_kw == 250.0


def test_forecast_config_validates_schema_and_quantiles() -> None:
    """ForecastConfig checks schema membership, horizon >= 1, and valid quantiles."""
    cfg = schemas.ForecastConfig(schema_name="wind", horizon_steps=6, quantiles=(0.9, 0.1, 0.5))
    assert cfg.quantiles == (0.1, 0.5, 0.9)

    with pytest.raises(ValueError, match="Unsupported schema"):
        schemas.ForecastConfig(schema_name="invalid_schema")

    with pytest.raises(ValueError, match="duplicate"):
        schemas.ForecastConfig(schema_name="wind", quantiles=(0.5, 0.5))


def test_validate_canonical_frame_non_mutating_and_utc_enforced() -> None:
    """validate_canonical_frame sorts chronologically without mutating caller DataFrame."""
    raw = pd.DataFrame(
        {
            config.CANONICAL_TIMESTAMP: pd.to_datetime(
                ["2024-01-01 01:00:00", "2024-01-01 00:00:00"], utc=True
            ),
            config.CANONICAL_PLANT_ID: ["p1", "p1"],
            config.CANONICAL_ASSET_ID: ["a1", "a1"],
            config.CANONICAL_TARGET_POWER_KW: [200.0, 100.0],
        }
    )
    original_first_power = raw.loc[0, config.CANONICAL_TARGET_POWER_KW]
    validated = schemas.validate_canonical_frame(raw)

    assert validated.loc[0, config.CANONICAL_TARGET_POWER_KW] == 100.0
    assert raw.loc[0, config.CANONICAL_TARGET_POWER_KW] == original_first_power

    naive = raw.copy()
    naive[config.CANONICAL_TIMESTAMP] = naive[config.CANONICAL_TIMESTAMP].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware UTC"):
        schemas.validate_canonical_frame(naive, require_utc=True)
