import pytest

from fxmm.pricing import forward_delta_from_strike, fx_forward, strike_from_forward_delta


def test_fx_forward_uses_interest_rate_differential() -> None:
    forward = fx_forward(spot=1.10, domestic_rate=0.05, foreign_rate=0.03, time_to_expiry=0.5)

    assert forward > 1.10


def test_call_strike_from_25_delta_has_25_delta_when_converted_back() -> None:
    forward = 1.12
    strike = strike_from_forward_delta(
        forward=forward,
        absolute_delta=0.25,
        time_to_expiry=0.5,
        volatility=0.12,
        option_type="call",
    )
    delta = forward_delta_from_strike(
        forward=forward,
        strike=strike,
        time_to_expiry=0.5,
        volatility=0.12,
        option_type="call",
    )

    assert strike > forward
    assert delta == pytest.approx(0.25, abs=1e-12)


def test_put_strike_from_25_delta_has_negative_25_delta_when_converted_back() -> None:
    forward = 1.12
    strike = strike_from_forward_delta(
        forward=forward,
        absolute_delta=0.25,
        time_to_expiry=0.5,
        volatility=0.12,
        option_type="put",
    )
    delta = forward_delta_from_strike(
        forward=forward,
        strike=strike,
        time_to_expiry=0.5,
        volatility=0.12,
        option_type="put",
    )

    assert strike < forward
    assert delta == pytest.approx(-0.25, abs=1e-12)


@pytest.mark.parametrize("bad_delta", [0.0, 1.0, -0.25])
def test_strike_from_forward_delta_rejects_bad_delta(bad_delta: float) -> None:
    with pytest.raises(ValueError):
        strike_from_forward_delta(
            forward=1.12,
            absolute_delta=bad_delta,
            time_to_expiry=0.5,
            volatility=0.12,
            option_type="call",
        )

