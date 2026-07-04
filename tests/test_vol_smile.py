import pytest

from fxmm.pricing import FxSmileQuote, build_25_delta_smile, vols_from_atm_rr_bf


def test_vols_from_atm_rr_bf() -> None:
    put_vol, atm_vol, call_vol = vols_from_atm_rr_bf(
        atm_vol=0.10,
        risk_reversal=0.02,
        butterfly=0.005,
    )

    assert put_vol == pytest.approx(0.095)
    assert atm_vol == pytest.approx(0.10)
    assert call_vol == pytest.approx(0.115)
    assert call_vol - put_vol == pytest.approx(0.02)
    assert ((call_vol + put_vol) / 2.0) - atm_vol == pytest.approx(0.005)


def test_build_25_delta_smile_has_ordered_strikes() -> None:
    smile = build_25_delta_smile(
        FxSmileQuote(
            spot=1.10,
            domestic_rate=0.05,
            foreign_rate=0.03,
            time_to_expiry=0.5,
            atm_vol=0.10,
            risk_reversal_25d=0.02,
            butterfly_25d=0.005,
        )
    )

    put_point, atm_point, call_point = smile.points

    assert put_point.label == "25d_put"
    assert atm_point.label == "atm"
    assert call_point.label == "25d_call"
    assert put_point.strike < smile.atm_strike < call_point.strike
    assert put_point.volatility == pytest.approx(0.095)
    assert atm_point.volatility == pytest.approx(0.10)
    assert call_point.volatility == pytest.approx(0.115)


def test_build_25_delta_smile_rejects_impossible_negative_wing_vol() -> None:
    quote = FxSmileQuote(
        spot=1.10,
        domestic_rate=0.05,
        foreign_rate=0.03,
        time_to_expiry=0.5,
        atm_vol=0.10,
        risk_reversal_25d=0.50,
        butterfly_25d=0.00,
    )

    with pytest.raises(ValueError, match="put_vol"):
        build_25_delta_smile(quote)

