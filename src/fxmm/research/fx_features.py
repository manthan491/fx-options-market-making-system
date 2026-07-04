from math import sqrt

import numpy as np
import pandas as pd


def _validate_price_frame(frame: pd.DataFrame, price_col: str) -> None:
    required_columns = {"date", price_col}
    missing = required_columns.difference(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    if frame[price_col].isna().any():
        raise ValueError(f"{price_col} contains missing values")
    if (frame[price_col] <= 0).any():
        raise ValueError(f"{price_col} must be positive")


def add_log_returns(frame: pd.DataFrame, price_col: str = "value") -> pd.DataFrame:
    """Add daily log returns to an FX spot price frame."""
    _validate_price_frame(frame, price_col)

    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"])
    result = result.sort_values("date").reset_index(drop=True)
    result["log_return"] = np.log(result[price_col] / result[price_col].shift(1))
    return result


def add_realized_volatility(
    frame: pd.DataFrame,
    windows: tuple[int, ...] = (5, 20),
    return_col: str = "log_return",
    annualization: int = 252,
) -> pd.DataFrame:
    """Add rolling annualized realized-volatility columns."""
    if return_col not in frame.columns:
        raise ValueError(f"{return_col} column is required")
    if annualization <= 0:
        raise ValueError("annualization must be positive")
    if any(window <= 1 for window in windows):
        raise ValueError("all volatility windows must be greater than 1")

    result = frame.copy()
    for window in windows:
        result[f"realized_vol_{window}d"] = (
            result[return_col].rolling(window=window, min_periods=window).std() * sqrt(annualization)
        )
    return result


def build_fx_features(frame: pd.DataFrame, windows: tuple[int, ...] = (5, 20)) -> pd.DataFrame:
    """Build the standard research feature set for an FX spot series."""
    with_returns = add_log_returns(frame)
    return add_realized_volatility(with_returns, windows=windows)

