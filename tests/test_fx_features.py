import numpy as np
import pandas as pd
import pytest

from fxmm.research import add_log_returns, add_realized_volatility, build_fx_features


def sample_prices() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                [
                    "2026-06-22",
                    "2026-06-23",
                    "2026-06-24",
                    "2026-06-25",
                    "2026-06-26",
                    "2026-06-29",
                ]
            ),
            "value": [17.30, 17.45, 17.60, 17.50, 17.40, 17.55],
        }
    )


def test_add_log_returns() -> None:
    frame = add_log_returns(sample_prices())

    expected_second_return = np.log(17.45 / 17.30)

    assert np.isnan(frame.loc[0, "log_return"])
    assert frame.loc[1, "log_return"] == pytest.approx(expected_second_return)


def test_add_realized_volatility() -> None:
    frame = add_log_returns(sample_prices())
    frame = add_realized_volatility(frame, windows=(3,))

    manual_vol = frame["log_return"].iloc[1:4].std() * np.sqrt(252)

    assert np.isnan(frame.loc[2, "realized_vol_3d"])
    assert frame.loc[3, "realized_vol_3d"] == pytest.approx(manual_vol)


def test_build_fx_features_adds_standard_columns() -> None:
    frame = build_fx_features(sample_prices(), windows=(3, 5))

    assert "log_return" in frame.columns
    assert "realized_vol_3d" in frame.columns
    assert "realized_vol_5d" in frame.columns


def test_build_fx_features_rejects_non_positive_prices() -> None:
    frame = sample_prices()
    frame.loc[2, "value"] = 0.0

    with pytest.raises(ValueError, match="positive"):
        build_fx_features(frame)

