from dataclasses import replace

import pytest

from fxmm.pricing import FxOptionInputs, garman_kohlhagen, implied_volatility_bisection, intrinsic_lower_bound


def test_implied_volatility_recovers_call_input_volatility() -> None:
    inputs = FxOptionInputs(
        spot=1.10,
        strike=1.12,
        time_to_expiry=0.5,
        domestic_rate=0.05,
        foreign_rate=0.03,
        volatility=0.12,
        option_type="call",
    )
    market_price = garman_kohlhagen(inputs).price

    implied_vol = implied_volatility_bisection(market_price, inputs)

    assert implied_vol == pytest.approx(inputs.volatility, abs=1e-7)


def test_implied_volatility_recovers_put_input_volatility() -> None:
    inputs = FxOptionInputs(
        spot=1.10,
        strike=1.12,
        time_to_expiry=0.5,
        domestic_rate=0.05,
        foreign_rate=0.03,
        volatility=0.18,
        option_type="put",
    )
    market_price = garman_kohlhagen(inputs).price

    implied_vol = implied_volatility_bisection(market_price, inputs)

    assert implied_vol == pytest.approx(inputs.volatility, abs=1e-7)


def test_implied_volatility_rejects_price_below_lower_bound() -> None:
    inputs = FxOptionInputs(
        spot=1.20,
        strike=1.00,
        time_to_expiry=0.5,
        domestic_rate=0.05,
        foreign_rate=0.03,
        volatility=0.12,
        option_type="call",
    )
    bad_price = intrinsic_lower_bound(inputs) - 0.0001

    with pytest.raises(ValueError, match="below the no-arbitrage lower bound"):
        implied_volatility_bisection(bad_price, inputs)


def test_implied_volatility_rejects_price_outside_vol_bounds() -> None:
    inputs = FxOptionInputs(
        spot=1.10,
        strike=1.10,
        time_to_expiry=1.0,
        domestic_rate=0.04,
        foreign_rate=0.02,
        volatility=0.15,
        option_type="call",
    )
    impossible_price = garman_kohlhagen(replace(inputs, volatility=5.0)).price + 0.01

    with pytest.raises(ValueError, match="outside prices"):
        implied_volatility_bisection(impossible_price, inputs)


@pytest.mark.parametrize("market_price", [0.0, -0.01])
def test_implied_volatility_rejects_non_positive_market_price(market_price: float) -> None:
    inputs = FxOptionInputs(
        spot=1.10,
        strike=1.10,
        time_to_expiry=1.0,
        domestic_rate=0.04,
        foreign_rate=0.02,
        volatility=0.15,
        option_type="call",
    )

    with pytest.raises(ValueError, match="positive"):
        implied_volatility_bisection(market_price, inputs)

