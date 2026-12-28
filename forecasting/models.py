"""
models.py

Probabilistic quantile forecasting Protocol, built-in scikit-learn
HistGradientBoostingQuantileForecaster (P10/P50/P90), optional LightGBM
adapter, and post-processing for quantile monotonicity and physical bounds.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from forecasting import config


@runtime_checkable
class BaseForecaster(Protocol):
    """Protocol implemented by all probabilistic quantile forecasters."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> BaseForecaster:
        """Fit the forecaster on feature matrix X and target series y."""
        ...

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: tuple[float, ...] | None = None,
    ) -> pd.DataFrame:
        """Return monotonically ordered quantile predictions for X."""
        ...


def _validate_quantiles(
    quantiles: tuple[float, ...],
    *,
    require_sorted: bool = False,
) -> tuple[float, ...]:
    """Validate quantile levels are non-empty, finite, unique, and in (0, 1)."""
    if not quantiles:
        raise ValueError("quantiles must not be empty.")

    vals = [float(q) for q in quantiles]
    for q in vals:
        if not (np.isfinite(q) and 0.0 < q < 1.0):
            raise ValueError(f"Quantiles must be finite and strictly in (0, 1); got {q}.")

    if len(set(vals)) != len(vals):
        raise ValueError(f"quantiles must not contain duplicate values; got {quantiles}.")

    sorted_vals = sorted(vals)
    if require_sorted and vals != sorted_vals:
        raise ValueError(f"quantiles must be sorted in ascending order; got {quantiles}.")

    return tuple(sorted_vals)


def _validate_nameplate_kw(nameplate_kw: float | None) -> float | None:
    """Validate optional nameplate capacity is finite and strictly positive."""
    if nameplate_kw is None:
        return None
    val = float(nameplate_kw)
    if not (np.isfinite(val) and val > 0.0):
        raise ValueError(
            f"nameplate_kw must be finite and > 0 when provided, got {nameplate_kw}."
        )
    return val


def _validate_fit_inputs(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str]]:
    """Validate X and y for fit() and drop 100%-NaN feature columns."""
    if X.empty:
        raise ValueError("Cannot fit forecaster on empty feature matrix X.")
    if len(X) != len(y):
        raise ValueError(f"Length mismatch: len(X)={len(X)} != len(y)={len(y)}.")

    y_arr = np.asarray(y, dtype="float64")
    if not np.isfinite(y_arr).all():
        raise ValueError("Target series y must contain only finite values during fit().")

    dropped_nan_cols = [col for col in X.columns if X[col].isna().all()]
    dropped_set = set(dropped_nan_cols)
    active_cols = [col for col in X.columns if col not in dropped_set]
    if not active_cols:
        raise ValueError(
            "Cannot fit forecaster: all feature columns in X contain only NaN values."
        )

    return X[active_cols].copy(), y_arr, active_cols, dropped_nan_cols


def _prepare_predict_inputs(
    X: pd.DataFrame,
    models_map: dict[float, object],
    fitted_quantiles: tuple[float, ...],
    active_feature_names: list[str],
    quantiles: tuple[float, ...] | None,
) -> tuple[pd.DataFrame, tuple[float, ...]]:
    """Validate prediction inputs, requested quantiles, and active feature columns."""
    if not models_map:
        raise RuntimeError("Forecaster must be fitted before calling predict_quantiles().")
    if X.empty:
        raise ValueError("Cannot predict on empty feature matrix X.")

    requested = (
        fitted_quantiles
        if quantiles is None
        else _validate_quantiles(quantiles, require_sorted=False)
    )
    missing_q = [q for q in requested if q not in models_map]
    if missing_q:
        raise ValueError(
            f"Requested quantiles {missing_q} were not fitted. "
            f"Fitted quantiles: {fitted_quantiles}."
        )

    missing_cols = [col for col in active_feature_names if col not in X.columns]
    if missing_cols:
        raise ValueError(f"Feature matrix X is missing required column(s): {missing_cols}.")

    return X[active_feature_names].copy(), requested


def postprocess_quantiles(
    preds: np.ndarray | pd.DataFrame,
    quantiles: tuple[float, ...],
    nameplate_kw: float | None = None,
    index: pd.Index | None = None,
) -> pd.DataFrame:
    """
    Enforce quantile monotonicity (P10 <= P50 <= P90) and physical capacity bounds.

    Parameters:
        preds (np.ndarray | pd.DataFrame): Raw quantile predictions of shape
            (n_samples, len(quantiles)).
        quantiles (tuple[float, ...]): Sorted quantile probabilities in (0, 1).
        nameplate_kw (float | None): Optional upper power bound in kW (> 0).
        index (pd.Index | None): Optional index for the returned DataFrame.

    Returns:
        pd.DataFrame: Post-processed quantile predictions with canonical column
            names (e.g., p10, p50, p90).

    Assumptions:
        - quantiles are unique, sorted in ascending order, and match preds.shape[1].
    """
    validated_quantiles = _validate_quantiles(quantiles, require_sorted=True)
    validated_nameplate = _validate_nameplate_kw(nameplate_kw)

    arr = np.asarray(preds, dtype="float64")
    if arr.ndim != 2 or arr.shape[1] != len(validated_quantiles):
        raise ValueError(
            f"Expected predictions of shape (n_samples, {len(validated_quantiles)}), "
            f"got {arr.shape}."
        )

    sorted_arr = np.sort(arr, axis=1)
    upper_bound = validated_nameplate if validated_nameplate is not None else np.inf
    clipped_arr = np.clip(sorted_arr, 0.0, upper_bound)

    columns = [config.quantile_col_name(q) for q in validated_quantiles]
    return pd.DataFrame(clipped_arr, index=index, columns=columns)


class HistGradientBoostingQuantileForecaster:
    """
    Probabilistic quantile forecaster backed by scikit-learn HistGradientBoostingRegressor.

    Requires zero C-extension build tooling beyond scikit-learn, handles missing
    feature values natively (dropping 100%-NaN columns observed during fit), and
    outputs monotonically sorted, physically bounded quantile intervals (e.g., P10/P50/P90).
    """

    def __init__(
        self,
        quantiles: tuple[float, ...] = config.DEFAULT_QUANTILES,
        nameplate_kw: float | None = None,
        max_iter: int = 100,
        learning_rate: float = 0.05,
        max_depth: int | None = 6,
        min_samples_leaf: int = 20,
        random_state: int = 42,
    ) -> None:
        self.quantiles = _validate_quantiles(quantiles, require_sorted=False)
        self.nameplate_kw = _validate_nameplate_kw(nameplate_kw)
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self._models: dict[float, HistGradientBoostingRegressor] = {}
        self._feature_names: list[str] = []
        self._active_feature_names: list[str] = []
        self._dropped_nan_cols: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HistGradientBoostingQuantileForecaster:
        """
        Fit one HistGradientBoostingRegressor per requested quantile level.

        Parameters:
            X (pd.DataFrame): Numeric feature matrix.
            y (pd.Series): Target generation series (no NaNs).

        Returns:
            HistGradientBoostingQuantileForecaster: Fitted forecaster instance.

        Assumptions:
            - X and y have identical lengths and y contains finite values.
        """
        X_fit, y_arr, active_cols, dropped_nan_cols = _validate_fit_inputs(X, y)

        effective_min_leaf = min(self.min_samples_leaf, max(1, len(X_fit) // 4))
        self._feature_names = list(X.columns)
        self._active_feature_names = active_cols
        self._dropped_nan_cols = dropped_nan_cols
        self._models = {}

        for q in self.quantiles:
            regressor = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_samples_leaf=effective_min_leaf,
                random_state=self.random_state,
            )
            regressor.fit(X_fit, y_arr)
            self._models[q] = regressor

        return self

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: tuple[float, ...] | None = None,
    ) -> pd.DataFrame:
        """
        Predict monotonically ordered, physically clipped quantiles for X.

        Parameters:
            X (pd.DataFrame): Feature matrix with columns matching fit().
            quantiles (tuple[float, ...] | None): Optional subset of fitted
                quantiles; defaults to all fitted quantiles.

        Returns:
            pd.DataFrame: Quantile predictions (e.g., p10, p50, p90).

        Assumptions:
            - fit() has already been called.
        """
        X_pred, requested = _prepare_predict_inputs(
            X,
            models_map=self._models,
            fitted_quantiles=self.quantiles,
            active_feature_names=self._active_feature_names,
            quantiles=quantiles,
        )
        raw_cols = [self._models[q].predict(X_pred) for q in requested]
        raw_matrix = np.column_stack(raw_cols)
        return postprocess_quantiles(
            raw_matrix,
            quantiles=requested,
            nameplate_kw=self.nameplate_kw,
            index=X.index,
        )


class LightGBMQuantileForecaster:
    """
    Optional LightGBM quantile forecaster adapter (requires '[ml]' extra).

    Provides the same BaseForecaster interface as HistGradientBoostingQuantileForecaster
    for M1+ residual and quantile benchmarks.
    """

    def __init__(
        self,
        quantiles: tuple[float, ...] = config.DEFAULT_QUANTILES,
        nameplate_kw: float | None = None,
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        random_state: int = 42,
    ) -> None:
        self.quantiles = _validate_quantiles(quantiles, require_sorted=False)
        self.nameplate_kw = _validate_nameplate_kw(nameplate_kw)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.random_state = random_state
        self._models: dict[float, object] = {}
        self._feature_names: list[str] = []
        self._active_feature_names: list[str] = []
        self._dropped_nan_cols: list[str] = []

    @staticmethod
    def _import_lightgbm():
        try:
            import lightgbm as lgb
        except ImportError as exc:
            raise ImportError(
                "Optional dependency 'lightgbm' is required for LightGBMQuantileForecaster. "
                "Install with: pip install 'energy-generation-forecasting[ml]'"
            ) from exc
        return lgb

    def fit(self, X: pd.DataFrame, y: pd.Series) -> LightGBMQuantileForecaster:
        """Fit one LGBMRegressor(objective='quantile') per quantile level."""
        X_fit, y_arr, active_cols, dropped_nan_cols = _validate_fit_inputs(X, y)
        lgb = self._import_lightgbm()

        self._feature_names = list(X.columns)
        self._active_feature_names = active_cols
        self._dropped_nan_cols = dropped_nan_cols
        self._models = {}
        for q in self.quantiles:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                random_state=self.random_state,
                verbose=-1,
            )
            model.fit(X_fit, y_arr)
            self._models[q] = model
        return self

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: tuple[float, ...] | None = None,
    ) -> pd.DataFrame:
        """Predict monotonically ordered, physically bounded quantiles via LightGBM."""
        X_pred, requested = _prepare_predict_inputs(
            X,
            models_map=self._models,
            fitted_quantiles=self.quantiles,
            active_feature_names=self._active_feature_names,
            quantiles=quantiles,
        )
        raw_cols = [self._models[q].predict(X_pred) for q in requested]
        raw_matrix = np.column_stack(raw_cols)
        return postprocess_quantiles(
            raw_matrix,
            quantiles=requested,
            nameplate_kw=self.nameplate_kw,
            index=X.index,
        )
