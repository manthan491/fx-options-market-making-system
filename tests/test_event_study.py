import pandas as pd
import pytest

from fxmm.events import build_event_study


def sample_features() -> pd.DataFrame:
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
            "log_return": [0.001, -0.002, 0.010, -0.004, 0.003, 0.002],
            "realized_vol_5d": [0.05, 0.06, 0.10, 0.08, 0.07, 0.06],
        }
    )


def test_build_event_study_uses_exact_trading_day() -> None:
    events = pd.DataFrame(
        {
            "event_id": ["mexico_match_1"],
            "event_date": ["2026-06-24"],
            "instrument": ["DEXMXUS"],
        }
    )

    result = build_event_study({"DEXMXUS": sample_features()}, events, pre_window=2, post_window=2)

    row = result.iloc[0]
    assert row["event_id"] == "mexico_match_1"
    assert row["event_date"] == pd.Timestamp("2026-06-24")
    assert row["event_log_return"] == pytest.approx(0.010)
    assert row["event_abs_log_return"] == pytest.approx(0.010)
    assert row["pre_window_mean_abs_return"] == pytest.approx((0.001 + 0.002) / 2)
    assert row["post_window_mean_abs_return"] == pytest.approx((0.004 + 0.003) / 2)
    assert row["post_vs_pre_abs_return_change"] == pytest.approx(((0.004 + 0.003) / 2) - ((0.001 + 0.002) / 2))
    assert row["event_abs_return_zscore"] is not None
    assert row["is_event_abs_return_unusual"] in {True, False}


def test_build_event_study_uses_next_trading_day_for_weekend_event() -> None:
    events = pd.DataFrame(
        {
            "event_id": ["weekend_match"],
            "event_date": ["2026-06-27"],
            "instrument": ["DEXMXUS"],
        }
    )

    result = build_event_study({"DEXMXUS": sample_features()}, events, pre_window=2, post_window=2)

    assert result.iloc[0]["event_date"] == pd.Timestamp("2026-06-29")
    assert result.iloc[0]["event_log_return"] == pytest.approx(0.002)


def test_build_event_study_rejects_missing_instrument_features() -> None:
    events = pd.DataFrame(
        {
            "event_id": ["canada_match_1"],
            "event_date": ["2026-06-24"],
            "instrument": ["DEXCAUS"],
        }
    )

    with pytest.raises(ValueError, match="DEXCAUS"):
        build_event_study({"DEXMXUS": sample_features()}, events)


def test_build_event_study_rejects_bad_zscore_threshold() -> None:
    events = pd.DataFrame(
        {
            "event_id": ["mexico_match_1"],
            "event_date": ["2026-06-24"],
            "instrument": ["DEXMXUS"],
        }
    )

    with pytest.raises(ValueError, match="unusual_zscore_threshold"):
        build_event_study({"DEXMXUS": sample_features()}, events, unusual_zscore_threshold=0)
