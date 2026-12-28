"""
metrics.py

Deterministic and probabilistic forecasting evaluation metrics:
MAE, RMSE, capacity-normalized nMAE/nRMSE, Skill Score against reference
baselines, Pinball Loss, and empirical Interval Coverage with optional
daylight masking.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _prepare_arrays(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    daylight_mask: pd.Series | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes, apply optional daylight mask, and return finite 1D arrays."""
    true_arr = np.asarray(y_true, dtype="float64")
    pred_arr = np.asarray(y_pred, dtype="float64")

    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Shape mismatch: y_true has shape {true_arr.shape}, y_pred has {pred_arr.shape}."
        )

    valid = np.isfinite(true_arr) & np.isfinite(pred_arr)
    if daylight_mask is not None:
        mask_arr = np.asarray(daylight_mask, dtype=bool)
        if mask_arr.shape != true_arr.shape:
            raise ValueError(
                f"Shape mismatch: daylight_mask has shape {mask_arr.shape}, "
                f"expected {true_arr.shape}."
            )
        valid = valid & mask_arr

    if not valid.any():
        raise ValueError("No valid finite observations remain for metric evaluation.")

    return true_arr[valid], pred_arr[valid]


def mae(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    daylight_mask: pd.Series | np.ndarray | None = None,
) -> float:
    """
    Compute Mean Absolute Error (MAE).

    Parameters:
        y_true (pd.Series | np.ndarray): Ground-truth power values.
        y_pred (pd.Series | np.ndarray): Predicted power values.
        daylight_mask (pd.Series | np.ndarray | None): Optional boolean mask
            restricting evaluation to daylight intervals.

    Returns:
        float: Mean absolute error in target units.

    Assumptions:
        - y_true and y_pred share the same shape.
    """
    yt, yp = _prepare_arrays(y_true, y_pred, daylight_mask=daylight_mask)
    return float(np.mean(np.abs(yt - yp)))


def rmse(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    daylight_mask: pd.Series | np.ndarray | None = None,
) -> float:
    """
    Compute Root Mean Squared Error (RMSE).

    Parameters:
        y_true (pd.Series | np.ndarray): Ground-truth power values.
        y_pred (pd.Series | np.ndarray): Predicted power values.
        daylight_mask (pd.Series | np.ndarray | None): Optional boolean mask.

    Returns:
        float: Root mean squared error in target units.

    Assumptions:
        - y_true and y_pred share the same shape.
    """
    yt, yp = _prepare_arrays(y_true, y_pred, daylight_mask=daylight_mask)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def nmae(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    capacity_kw: float,
    daylight_mask: pd.Series | np.ndarray | None = None,
) -> float:
    """
    Compute capacity-normalized Mean Absolute Error (MAE / capacity_kw).

    Parameters:
        y_true (pd.Series | np.ndarray): Ground-truth power values (kW).
        y_pred (pd.Series | np.ndarray): Predicted power values (kW).
        capacity_kw (float): Reference rated or peak capacity in kW (> 0).
        daylight_mask (pd.Series | np.ndarray | None): Optional boolean mask.

    Returns:
        float: Dimensionless normalized MAE (fraction of capacity_kw).

    Assumptions:
        - capacity_kw > 0.
    """
    cap = float(capacity_kw)
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"capacity_kw must be > 0 and finite, got {capacity_kw}.")
    return mae(y_true, y_pred, daylight_mask=daylight_mask) / cap


def nrmse(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    capacity_kw: float,
    daylight_mask: pd.Series | np.ndarray | None = None,
) -> float:
    """
    Compute capacity-normalized Root Mean Squared Error (RMSE / capacity_kw).

    Parameters:
        y_true (pd.Series | np.ndarray): Ground-truth power values (kW).
        y_pred (pd.Series | np.ndarray): Predicted power values (kW).
        capacity_kw (float): Reference rated or peak capacity in kW (> 0).
        daylight_mask (pd.Series | np.ndarray | None): Optional boolean mask.

    Returns:
        float: Dimensionless normalized RMSE (fraction of capacity_kw).

    Assumptions:
        - capacity_kw > 0.
    """
    cap = float(capacity_kw)
    if not np.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"capacity_kw must be > 0 and finite, got {capacity_kw}.")
    return rmse(y_true, y_pred, daylight_mask=daylight_mask) / cap


def skill_score(model_error: float, baseline_error: float) -> float:
    """
    Compute forecast Skill Score: 1 - (model_error / baseline_error).

    Positive values (> 0) indicate improvement over the reference baseline.
    Handles baseline_error == 0 explicitly without ZeroDivisionError.

    Parameters:
        model_error (float): Non-negative error metric of the candidate model.
        baseline_error (float): Non-negative error metric of the reference baseline.

    Returns:
        float: Skill score in (-inf, 1.0]. Returns 0.0 if both errors are 0.0,
            or -inf if baseline_error == 0.0 and model_error > 0.0.

    Assumptions:
        - Errors are finite and non-negative (e.g., MAE, RMSE, nMAE, or nRMSE).
    """
    m_err = float(model_error)
    b_err = float(baseline_error)
    if not (np.isfinite(m_err) and np.isfinite(b_err)):
        raise ValueError(
            f"Errors must be finite; got model={model_error}, baseline={baseline_error}."
        )
    if m_err < 0.0 or b_err < 0.0:
        raise ValueError(
            f"Errors must be non-negative; got model={model_error}, baseline={baseline_error}."
        )
    if b_err == 0.0:
        return 0.0 if m_err == 0.0 else float("-inf")
    return float(1.0 - (m_err / b_err))


def pinball_loss(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    quantile: float,
    daylight_mask: pd.Series | np.ndarray | None = None,
) -> float:
    """
    Compute quantile Pinball Loss for a single probability level q in (0, 1).

    Parameters:
        y_true (pd.Series | np.ndarray): Ground-truth power values.
        y_pred (pd.Series | np.ndarray): Predicted quantile values.
        quantile (float): Quantile probability strictly in (0, 1).
        daylight_mask (pd.Series | np.ndarray | None): Optional boolean mask.

    Returns:
        float: Mean pinball loss across evaluated intervals.

    Assumptions:
        - 0.0 < quantile < 1.0.
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be strictly between 0 and 1, got {quantile}.")
    yt, yp = _prepare_arrays(y_true, y_pred, daylight_mask=daylight_mask)
    diff = yt - yp
    loss = np.maximum(quantile * diff, (quantile - 1.0) * diff)
    return float(np.mean(loss))


def interval_coverage(
    y_true: pd.Series | np.ndarray,
    lower: pd.Series | np.ndarray,
    upper: pd.Series | np.ndarray,
    daylight_mask: pd.Series | np.ndarray | None = None,
) -> float:
    """
    Compute empirical coverage fraction for prediction intervals [lower, upper].

    Parameters:
        y_true (pd.Series | np.ndarray): Ground-truth power values.
        lower (pd.Series | np.ndarray): Lower interval bound (e.g., P10).
        upper (pd.Series | np.ndarray): Upper interval bound (e.g., P90).
        daylight_mask (pd.Series | np.ndarray | None): Optional boolean mask.

    Returns:
        float: Fraction of observations inside [lower, upper] in [0.0, 1.0].

    Assumptions:
        - y_true, lower, and upper share identical shape.
    """
    true_arr = np.asarray(y_true, dtype="float64")
    low_arr = np.asarray(lower, dtype="float64")
    high_arr = np.asarray(upper, dtype="float64")

    if not (true_arr.shape == low_arr.shape == high_arr.shape):
        raise ValueError(
            "Shape mismatch among y_true, lower, and upper: "
            f"{true_arr.shape}, {low_arr.shape}, {high_arr.shape}."
        )

    valid = np.isfinite(true_arr) & np.isfinite(low_arr) & np.isfinite(high_arr)
    if daylight_mask is not None:
        mask_arr = np.asarray(daylight_mask, dtype=bool)
        if mask_arr.shape != true_arr.shape:
            raise ValueError(
                f"Shape mismatch: daylight_mask has shape {mask_arr.shape}, "
                f"expected {true_arr.shape}."
            )
        valid = valid & mask_arr

    if not valid.any():
        raise ValueError("No valid finite observations remain for coverage evaluation.")

    covered = (true_arr[valid] >= low_arr[valid]) & (true_arr[valid] <= high_arr[valid])
    return float(np.mean(covered))
