"""
forecasting

Probabilistic wind and solar power generation forecasting aligned with
energy-data-dashboard SCADA schemas.
"""

from __future__ import annotations

from forecasting.config import SCHEMA_REGISTRY
from forecasting.pipeline import ForecastResult, run_backtest
from forecasting.schemas import ForecastConfig, SiteMetadata

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "ForecastConfig",
    "ForecastResult",
    "SCHEMA_REGISTRY",
    "SiteMetadata",
    "run_backtest",
]
