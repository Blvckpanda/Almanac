"""
pipeline.py

Shared orchestration facade for chronological TimeSeriesSplit backtesting
across wind, solar, and solar_weather schemas. Returns a ForecastResult
dataclass without mutating caller DataFrames.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from forecasting import (
    baselines,
    config,
    features,
    ingest,
    metrics,
    models,
    schemas,
)


@dataclass
class ForecastResult:
    """
    Structured output of a chronological forecasting backtest.

    Attributes:
        clean_df (pd.DataFrame): Canonical UTC DataFrame used in the backtest.
        predictions (pd.DataFrame): Out-of-fold predictions with baseline and quantiles.
        metrics_summary (dict[str, float]): Aggregated out-of-fold evaluation metrics.
        fold_metrics (pd.DataFrame): Per-fold chronological validation metrics.
        messages (list[str]): Plain-English operational log messages.
    """

    clean_df: pd.DataFrame
    predictions: pd.DataFrame
    metrics_summary: dict[str, float]
    fold_metrics: pd.DataFrame
    messages: list[str]


def _compute_group_baseline(
    work: pd.DataFrame,
    schema_cfg: dict,
    horizon_steps: int,
    reference_kw: float,
) -> pd.Series:
    """Compute persistence or solar smart persistence per (plant_id, asset_id) group."""
    baseline_kind = schema_cfg["default_baseline"]
    group_keys = [work[config.CANONICAL_PLANT_ID], work[config.CANONICAL_ASSET_ID]]

    if baseline_kind == "smart_persistence" and config.CANONICAL_CLEARSKY_GHI_WM2 in work.columns:
        scale_factor = reference_kw / config.DEFAULT_PEAK_CLEARSKY_WM2
        clearsky_power_kw = work[config.CANONICAL_CLEARSKY_GHI_WM2] * scale_factor
        min_clr_kw = config.DEFAULT_MIN_CLEARSKY_WM2 * scale_factor

        parts = []
        for _, grp_idx in work.groupby(group_keys, sort=False).groups.items():
            parts.append(
                baselines.smart_persistence_forecast(
                    actual=work.loc[grp_idx, config.CANONICAL_TARGET_POWER_KW],
                    clear_sky=clearsky_power_kw.loc[grp_idx],
                    horizon_steps=horizon_steps,
                    min_clear_sky=max(min_clr_kw, 1e-6),
                )
            )
        return pd.concat(parts).reindex(work.index)

    return work.groupby(group_keys, sort=False)[config.CANONICAL_TARGET_POWER_KW].transform(
        lambda s: baselines.persistence_forecast(s, horizon_steps=horizon_steps)
    )


def run_backtest(
    df: pd.DataFrame,
    schema_name: str,
    site: schemas.SiteMetadata | None = None,
    forecast_config: schemas.ForecastConfig | None = None,
    model: models.BaseForecaster | None = None,
    log: Callable[[str], None] | None = None,
) -> ForecastResult:
    """
    Run a leakage-safe chronological TimeSeriesSplit backtest on wind or solar data.

    Accepts either a raw SCADA DataFrame (converted via ingest.to_canonical_frame)
    or an already-canonical UTC DataFrame. Never mutates the caller's DataFrame.

    Parameters:
        df (pd.DataFrame): Input SCADA or canonical forecasting DataFrame.
        schema_name (str): Schema name registered in config.SCHEMA_REGISTRY.
        site (schemas.SiteMetadata | None): Optional site metadata providing
            nameplate_kw and coordinates for clear-sky physics.
        forecast_config (schemas.ForecastConfig | None): Backtest configuration;
            defaults to ForecastConfig(schema_name=schema_name).
        model (models.BaseForecaster | None): Optional quantile forecaster;
            defaults to HistGradientBoostingQuantileForecaster.
        log (Callable[[str], None] | None): Optional log sink (silent when None).

    Returns:
        ForecastResult: Canonical frame, out-of-fold predictions, summary metrics,
            per-fold metrics, and operational messages.

    Assumptions:
        - Input contains enough unique timestamps for n_splits chronological folds
          with purge gap >= horizon_steps.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty; cannot run forecasting backtest.")

    schema_cfg = config.get_schema_config(schema_name)
    cfg = forecast_config or schemas.ForecastConfig(schema_name=schema_name)
    if cfg.schema_name != schema_name:
        raise ValueError(
            f"forecast_config.schema_name '{cfg.schema_name}' does not match "
            f"schema_name '{schema_name}'."
        )

    messages: list[str] = []

    def _emit(msg: str) -> None:
        messages.append(msg)
        if log is not None:
            log(msg)

    work = df.copy()
    is_canonical = {
        config.CANONICAL_TIMESTAMP,
        config.CANONICAL_TARGET_POWER_KW,
    }.issubset(work.columns)

    if is_canonical:
        if "weather_measure_columns" in schema_cfg:
            column_map: dict[str, str] = schema_cfg["column_map"]
            expected_wx_canonical = [
                column_map[raw_col]
                for raw_col in schema_cfg["weather_measure_columns"]
                if raw_col in column_map
            ]
            missing_wx = [col for col in expected_wx_canonical if col not in work.columns]
            if missing_wx:
                raise ValueError(
                    f"Canonical DataFrame for schema '{schema_name}' is missing required "
                    f"weather column(s): {missing_wx}."
                )
        if config.CANONICAL_PLANT_ID not in work.columns:
            work[config.CANONICAL_PLANT_ID] = config.DEFAULT_PLANT_ID
        if config.CANONICAL_ASSET_ID not in work.columns:
            work[config.CANONICAL_ASSET_ID] = config.DEFAULT_ASSET_ID
        canonical = schemas.validate_canonical_frame(work, require_utc=False)
    else:
        tz = site.timezone if site is not None else "UTC"
        canonical = ingest.to_canonical_frame(
            work,
            schema_name=schema_name,
            dc_scale=cfg.dc_scale,
            timezone=tz,
            log=_emit,
        )

    if cfg.exclude_anomalies and config.CANONICAL_QUALITY_FLAG in canonical.columns:
        flagged = canonical[config.CANONICAL_QUALITY_FLAG].notna() & (
            canonical[config.CANONICAL_QUALITY_FLAG].astype(str).str.strip() != ""
        )
        if flagged.any():
            _emit(
                f"[PIPELINE] Excluded {int(flagged.sum())} flagged anomaly row(s) "
                "from forecasting dataset."
            )
            canonical = canonical.loc[~flagged].reset_index(drop=True)

    if canonical.empty:
        raise ValueError("No valid rows remain after anomaly/quality filtering.")

    site_lat = site.latitude if site is not None else None
    site_lon = site.longitude if site is not None else None
    site_alt = site.altitude_m if site is not None else 0.0
    nameplate_kw = site.nameplate_kw if site is not None else schema_cfg.get("nameplate_kw")

    featured, feature_cols = features.build_feature_matrix(
        canonical,
        schema_name=schema_name,
        horizon_steps=cfg.horizon_steps,
        latitude=site_lat,
        longitude=site_lon,
        altitude_m=site_alt,
        group_cols=[config.CANONICAL_PLANT_ID, config.CANONICAL_ASSET_ID],
    )

    observed_peak = float(featured[config.CANONICAL_TARGET_POWER_KW].max())
    if nameplate_kw is None:
        if observed_peak <= 0.0:
            raise ValueError(
                "Cannot normalize errors: site.nameplate_kw is undocumented and "
                "observed peak power is <= 0 kW."
            )
        capacity_kw = observed_peak
        _emit(
            f"[PIPELINE] nameplate_kw undocumented; using observed peak "
            f"({capacity_kw:.2f} kW) as capacity denominator for nMAE/nRMSE."
        )
    else:
        capacity_kw = float(nameplate_kw)

    featured["baseline_kw"] = _compute_group_baseline(
        featured,
        schema_cfg=schema_cfg,
        horizon_steps=cfg.horizon_steps,
        reference_kw=capacity_kw,
    )

    valid_rows = (
        featured[config.CANONICAL_TARGET_POWER_KW].notna() & featured["baseline_kw"].notna()
    )
    model_df = featured.loc[valid_rows].reset_index(drop=True)
    if model_df.empty:
        raise ValueError(
            "Insufficient history after horizon warm-up shift; increase dataset length "
            f"beyond horizon_steps={cfg.horizon_steps}."
        )

    unique_times = np.sort(model_df[config.CANONICAL_TIMESTAMP].unique())
    n_times = len(unique_times)
    test_size = n_times // (cfg.n_splits + 1)
    first_train_end = (n_times % (cfg.n_splits + 1)) + test_size - cfg.horizon_steps
    if test_size < 1 or first_train_end < 1:
        raise ValueError(
            f"Dataset has {n_times} usable unique timestamps, which is too few for "
            f"TimeSeriesSplit(n_splits={cfg.n_splits}, gap={cfg.horizon_steps}) "
            f"(test_size={test_size}, first_train_end={first_train_end})."
        )

    splitter = TimeSeriesSplit(n_splits=cfg.n_splits, gap=cfg.horizon_steps)
    quantiles = cfg.quantiles
    median_q = 0.5 if 0.5 in quantiles else quantiles[len(quantiles) // 2]
    median_col = config.quantile_col_name(median_q)
    lower_col = config.quantile_col_name(quantiles[0])
    upper_col = config.quantile_col_name(quantiles[-1])

    oof_frames: list[pd.DataFrame] = []
    fold_records: list[dict[str, float | int]] = []

    for fold_idx, (train_time_idx, test_time_idx) in enumerate(splitter.split(unique_times)):
        train_times = unique_times[train_time_idx]
        test_times = unique_times[test_time_idx]

        train_mask = model_df[config.CANONICAL_TIMESTAMP].isin(train_times)
        test_mask = model_df[config.CANONICAL_TIMESTAMP].isin(test_times)
        if not train_mask.any() or not test_mask.any():
            raise ValueError(
                f"Fold {fold_idx} produced an empty split "
                f"(n_train={int(train_mask.sum())}, n_test={int(test_mask.sum())})."
            )

        X_train = model_df.loc[train_mask, feature_cols]
        y_train = model_df.loc[train_mask, config.CANONICAL_TARGET_POWER_KW]
        X_test = model_df.loc[test_mask, feature_cols]
        y_test = model_df.loc[test_mask, config.CANONICAL_TARGET_POWER_KW]
        base_test = model_df.loc[test_mask, "baseline_kw"]

        forecaster: models.BaseForecaster = (
            model
            if model is not None
            else models.HistGradientBoostingQuantileForecaster(
                quantiles=quantiles,
                nameplate_kw=nameplate_kw,
                random_state=cfg.random_state,
            )
        )
        forecaster.fit(X_train, y_train)
        q_preds = forecaster.predict_quantiles(X_test, quantiles=quantiles)

        fold_out = model_df.loc[
            test_mask,
            [
                config.CANONICAL_TIMESTAMP,
                config.CANONICAL_PLANT_ID,
                config.CANONICAL_ASSET_ID,
                config.CANONICAL_TARGET_POWER_KW,
                "baseline_kw",
            ],
        ].copy()
        for col in q_preds.columns:
            fold_out[col] = q_preds[col].to_numpy()
        fold_out["fold"] = fold_idx
        oof_frames.append(fold_out)

        fold_mae = metrics.mae(y_test, q_preds[median_col])
        fold_rmse = metrics.rmse(y_test, q_preds[median_col])
        base_mae = metrics.mae(y_test, base_test)
        base_rmse = metrics.rmse(y_test, base_test)

        record: dict[str, float | int] = {
            "fold": fold_idx,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "mae": fold_mae,
            "rmse": fold_rmse,
            "nmae": metrics.nmae(y_test, q_preds[median_col], capacity_kw=capacity_kw),
            "nrmse": metrics.nrmse(y_test, q_preds[median_col], capacity_kw=capacity_kw),
            "baseline_mae": base_mae,
            "baseline_rmse": base_rmse,
            "skill_score_mae": metrics.skill_score(fold_mae, base_mae),
            "skill_score_rmse": metrics.skill_score(fold_rmse, base_rmse),
            "coverage": metrics.interval_coverage(
                y_test, q_preds[lower_col], q_preds[upper_col]
            ),
        }
        for q in quantiles:
            q_col = config.quantile_col_name(q)
            record[f"pinball_{q_col}"] = metrics.pinball_loss(y_test, q_preds[q_col], quantile=q)
        fold_records.append(record)

    predictions_df = pd.concat(oof_frames, axis=0).reset_index(drop=True)
    fold_metrics_df = pd.DataFrame(fold_records)

    y_all = predictions_df[config.CANONICAL_TARGET_POWER_KW]
    y_med = predictions_df[median_col]
    y_base = predictions_df["baseline_kw"]

    oof_mae = metrics.mae(y_all, y_med)
    oof_rmse = metrics.rmse(y_all, y_med)
    oof_base_mae = metrics.mae(y_all, y_base)
    oof_base_rmse = metrics.rmse(y_all, y_base)

    summary: dict[str, float] = {
        "n_predictions": float(len(predictions_df)),
        "capacity_kw": float(capacity_kw),
        "mae": oof_mae,
        "rmse": oof_rmse,
        "nmae": metrics.nmae(y_all, y_med, capacity_kw=capacity_kw),
        "nrmse": metrics.nrmse(y_all, y_med, capacity_kw=capacity_kw),
        "baseline_mae": oof_base_mae,
        "baseline_rmse": oof_base_rmse,
        "skill_score_mae": metrics.skill_score(oof_mae, oof_base_mae),
        "skill_score_rmse": metrics.skill_score(oof_rmse, oof_base_rmse),
        "coverage": metrics.interval_coverage(
            y_all, predictions_df[lower_col], predictions_df[upper_col]
        ),
    }
    for q in quantiles:
        q_col = config.quantile_col_name(q)
        summary[f"pinball_{q_col}"] = metrics.pinball_loss(
            y_all, predictions_df[q_col], quantile=q
        )

    _emit(
        f"[PIPELINE] Completed {cfg.n_splits}-fold chronological backtest "
        f"(schema={schema_name}, horizon={cfg.horizon_steps}, "
        f"nMAE={summary['nmae']:.4f}, Skill(MAE)={summary['skill_score_mae']:.4f})."
    )

    return ForecastResult(
        clean_df=canonical,
        predictions=predictions_df,
        metrics_summary=summary,
        fold_metrics=fold_metrics_df,
        messages=messages,
    )
