"""End-to-end smoke tests for models, chronological backtest pipeline, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting import cli, config, models, pipeline, schemas


def test_quantile_postprocessing_monotonicity_and_clipping() -> None:
    """Crossing raw quantiles are sorted monotonically and clipped to [0, nameplate_kw]."""
    raw = np.array([[50.0, 10.0, 30.0], [-5.0, 400.0, 200.0]])
    out = models.postprocess_quantiles(raw, quantiles=(0.1, 0.5, 0.9), nameplate_kw=300.0)

    assert list(out.columns) == ["p10", "p50", "p90"]
    assert (out["p10"] <= out["p50"]).all()
    assert (out["p50"] <= out["p90"]).all()
    assert out.min().min() >= 0.0
    assert out.max().max() <= 300.0


def test_wind_backtest_end_to_end_chronological_and_non_mutating(
    synthetic_wind_raw_df: pd.DataFrame,
) -> None:
    """Wind backtest runs end-to-end with TimeSeriesSplit gap, monotonic quantiles, and logs."""
    orig = synthetic_wind_raw_df.copy()
    site = schemas.SiteMetadata(site_id="wind_test", asset_type="wind", nameplate_kw=3600.0)
    cfg = schemas.ForecastConfig(schema_name="wind", horizon_steps=3, n_splits=3)
    logs: list[str] = []

    result = pipeline.run_backtest(
        synthetic_wind_raw_df,
        schema_name="wind",
        site=site,
        forecast_config=cfg,
        log=logs.append,
    )

    pd.testing.assert_frame_equal(synthetic_wind_raw_df, orig)
    assert isinstance(result, pipeline.ForecastResult)
    assert len(result.fold_metrics) == 3
    assert not result.predictions.empty
    assert (result.predictions["p10"] <= result.predictions["p50"]).all()
    assert (result.predictions["p50"] <= result.predictions["p90"]).all()
    assert (result.predictions["p10"] >= 0.0).all()
    assert (result.predictions["p90"] <= 3600.0).all()
    assert result.metrics_summary["capacity_kw"] == 3600.0
    assert any("Completed 3-fold" in msg for msg in logs)


def test_solar_weather_backtest_end_to_end(
    synthetic_solar_weather_raw: tuple[pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
) -> None:
    """Solar_weather backtest runs end-to-end via ingest_from_paths and CLI entrypoint."""
    gen_df, wx_df = synthetic_solar_weather_raw
    gen_path = tmp_path / "solar_gen.csv"
    wx_path = tmp_path / "solar_wx.csv"
    gen_df.to_csv(gen_path, index=False)
    wx_df.to_csv(wx_path, index=False)

    exit_code = cli.main(
        [
            "--schema",
            "solar_weather",
            "--file",
            str(gen_path),
            "--weather-file",
            str(wx_path),
            "--horizon",
            "2",
            "--dc-scale",
            "0.1",
            "--n-splits",
            "3",
        ]
    )
    assert exit_code == 0


def test_pipeline_excludes_flagged_anomalies(synthetic_wind_raw_df: pd.DataFrame) -> None:
    """Rows marked with quality_flag are excluded when exclude_anomalies=True."""
    from forecasting import ingest

    canonical = ingest.to_canonical_frame(synthetic_wind_raw_df, schema_name="wind")
    canonical[config.CANONICAL_QUALITY_FLAG] = ""
    canonical.loc[0:4, config.CANONICAL_QUALITY_FLAG] = "curtailment_or_downtime"

    cfg = schemas.ForecastConfig(
        schema_name="wind", horizon_steps=2, n_splits=3, exclude_anomalies=True
    )
    result = pipeline.run_backtest(canonical, schema_name="wind", forecast_config=cfg)
    assert len(result.clean_df) == len(canonical) - 5


def test_cli_missing_file_raises_plain_english_system_exit(tmp_path: Path) -> None:
    """CLI converts missing file errors into clean SystemExit messages."""
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(SystemExit, match="Error: File not found"):
        cli.main(["--schema", "wind", "--file", str(missing)])


def test_solar_weather_chronological_fold_order_and_smart_persistence(
    synthetic_solar_weather_raw: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    """Multi-inverter solar_weather backtest keeps fold timestamps strictly ordered."""
    from forecasting import ingest

    gen_df, wx_df = synthetic_solar_weather_raw
    merged = ingest.merge_solar_weather(gen_df, wx_df, schema_name="solar_weather")
    canonical = ingest.to_canonical_frame(merged, schema_name="solar_weather", dc_scale=0.1)

    cfg = schemas.ForecastConfig(schema_name="solar_weather", horizon_steps=2, n_splits=3)
    result = pipeline.run_backtest(canonical, schema_name="solar_weather", forecast_config=cfg)

    assert len(result.fold_metrics) == 3
    fold_starts = result.predictions.groupby("fold")[config.CANONICAL_TIMESTAMP].min()
    fold_ends = result.predictions.groupby("fold")[config.CANONICAL_TIMESTAMP].max()
    assert fold_ends.loc[0] < fold_starts.loc[1]
    assert fold_ends.loc[1] < fold_starts.loc[2]
    assert (result.predictions["p10"] <= result.predictions["p50"]).all()
    assert (result.predictions["p50"] <= result.predictions["p90"]).all()


def test_lightgbm_adapter_raises_helpful_error_when_missing() -> None:
    """LightGBMQuantileForecaster raises clear ImportError with [ml] install hint if absent."""
    import importlib.util

    if importlib.util.find_spec("lightgbm") is not None:
        pytest.skip("lightgbm is installed in this environment")

    forecaster = models.LightGBMQuantileForecaster()
    X = pd.DataFrame({"f1": [1.0, 2.0, 3.0]})
    y = pd.Series([10.0, 20.0, 30.0])
    with pytest.raises(ImportError, match="energy-generation-forecasting\\[ml\\]"):
        forecaster.fit(X, y)


def test_wind_backtest_handles_all_nan_exogenous_column() -> None:
    """All-NaN SCADA column (e.g. offline Wind Direction sensor) must not crash backtest."""
    n_rows = 60
    ts = pd.date_range("2025-01-01 00:00", periods=n_rows, freq="10min")
    df = pd.DataFrame(
        {
            config.COL_DATETIME: ts.strftime(config.DATE_FORMAT),
            config.COL_ACTIVE_POWER: np.linspace(100.0, 1200.0, n_rows),
            config.COL_WIND_SPEED: np.linspace(4.0, 11.0, n_rows),
            config.COL_THEORETICAL: np.linspace(120.0, 1300.0, n_rows),
            config.COL_WIND_DIRECTION: np.nan,
        }
    )
    result = pipeline.run_backtest(df, schema_name="wind")
    assert len(result.fold_metrics) == 5
    assert not result.predictions.empty
    assert (result.predictions["p10"] <= result.predictions["p50"]).all()
    assert (result.predictions["p50"] <= result.predictions["p90"]).all()


def test_short_40_row_solar_backtest_succeeds_when_fold0_lag_is_all_nan() -> None:
    """40-row solar frame with defaults must succeed despite Fold-0 lag_8 being all-NaN."""
    n_rows = 40
    ts = pd.date_range("2025-01-01 00:00", periods=n_rows, freq="15min", tz="UTC")
    canonical = pd.DataFrame(
        {
            config.CANONICAL_TIMESTAMP: ts,
            config.CANONICAL_PLANT_ID: ["P1"] * n_rows,
            config.CANONICAL_ASSET_ID: ["INV_1"] * n_rows,
            config.CANONICAL_TARGET_POWER_KW: np.linspace(10.0, 400.0, n_rows),
        }
    )
    result = pipeline.run_backtest(canonical, schema_name="solar")
    assert len(result.fold_metrics) == 5
    assert not result.predictions.empty
    assert (result.predictions["p10"] >= 0.0).all()


def test_pipeline_rejects_insufficient_timestamps_with_exact_tss_math() -> None:
    """16-row frame (12 usable after horizon=4) fails exact TimeSeriesSplit check cleanly."""
    n_rows = 16
    ts = pd.date_range("2025-01-01 00:00", periods=n_rows, freq="15min", tz="UTC")
    canonical = pd.DataFrame(
        {
            config.CANONICAL_TIMESTAMP: ts,
            config.CANONICAL_PLANT_ID: ["P1"] * n_rows,
            config.CANONICAL_ASSET_ID: ["INV_1"] * n_rows,
            config.CANONICAL_TARGET_POWER_KW: np.linspace(10.0, 160.0, n_rows),
        }
    )
    with pytest.raises(ValueError, match="TimeSeriesSplit"):
        pipeline.run_backtest(canonical, schema_name="solar")


def test_precanonical_solar_weather_requires_weather_columns() -> None:
    """Pre-canonical solar_weather DataFrame missing weather columns must raise ValueError."""
    n_rows = 48
    ts = pd.date_range("2025-01-01 00:00", periods=n_rows, freq="15min", tz="UTC")
    canonical_no_wx = pd.DataFrame(
        {
            config.CANONICAL_TIMESTAMP: ts,
            config.CANONICAL_PLANT_ID: ["P1"] * n_rows,
            config.CANONICAL_ASSET_ID: ["INV_1"] * n_rows,
            config.CANONICAL_TARGET_POWER_KW: np.linspace(10.0, 300.0, n_rows),
        }
    )
    cfg = schemas.ForecastConfig(schema_name="solar_weather", horizon_steps=2, n_splits=3)
    with pytest.raises(ValueError, match="missing required weather column"):
        pipeline.run_backtest(canonical_no_wx, schema_name="solar_weather", forecast_config=cfg)


def test_quantile_and_forecaster_validation_contracts() -> None:
    """Validate quantile sorting/uniqueness, all-NaN guard, and LightGBM init/fit parity."""
    # postprocess_quantiles rejects unsorted, duplicate, out-of-range quantiles & bad nameplate
    with pytest.raises(ValueError, match="sorted in ascending order"):
        models.postprocess_quantiles(
            np.array([[10.0, 50.0, 90.0]]),
            quantiles=(0.9, 0.5, 0.1),
            nameplate_kw=100.0,
        )
    with pytest.raises(ValueError, match="duplicate"):
        models.postprocess_quantiles(np.array([[10.0, 20.0]]), quantiles=(0.5, 0.5))
    with pytest.raises(ValueError, match="strictly in \\(0, 1\\)"):
        models.postprocess_quantiles(np.array([[10.0]]), quantiles=(1.0,))
    with pytest.raises(ValueError, match="nameplate_kw"):
        models.postprocess_quantiles(
            np.array([[10.0]]), quantiles=(0.5,), nameplate_kw=float("nan")
        )

    # HistGradientBoostingQuantileForecaster rejects all-NaN matrix & duplicate predict quantiles
    X_all_nan = pd.DataFrame({"a": [np.nan, np.nan, np.nan], "b": [np.nan, np.nan, np.nan]})
    y_ok = pd.Series([1.0, 2.0, 3.0])
    hgbr = models.HistGradientBoostingQuantileForecaster()
    with pytest.raises(ValueError, match="all feature columns"):
        hgbr.fit(X_all_nan, y_ok)

    X_mixed = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "all_nan": [np.nan] * 4})
    y_mixed = pd.Series([10.0, 20.0, 30.0, 40.0])
    hgbr.fit(X_mixed, y_mixed)
    with pytest.raises(ValueError, match="duplicate"):
        hgbr.predict_quantiles(X_mixed, quantiles=(0.5, 0.5))
    sub_preds = hgbr.predict_quantiles(X_mixed, quantiles=(0.9, 0.1))
    assert list(sub_preds.columns) == ["p10", "p90"]

    # LightGBMQuantileForecaster shares __init__ and fit input validation
    with pytest.raises(ValueError, match="strictly in \\(0, 1\\)"):
        models.LightGBMQuantileForecaster(quantiles=(1.5, -0.2))
    with pytest.raises(ValueError, match="duplicate"):
        models.LightGBMQuantileForecaster(quantiles=(0.5, 0.5))
    with pytest.raises(ValueError, match="nameplate_kw"):
        models.LightGBMQuantileForecaster(nameplate_kw=-10.0)

    lgbm = models.LightGBMQuantileForecaster()
    with pytest.raises(ValueError, match="empty feature matrix"):
        lgbm.fit(pd.DataFrame(), pd.Series(dtype="float64"))
    with pytest.raises(ValueError, match="finite values"):
        lgbm.fit(pd.DataFrame({"a": [1.0, 2.0]}), pd.Series([1.0, np.nan]))

