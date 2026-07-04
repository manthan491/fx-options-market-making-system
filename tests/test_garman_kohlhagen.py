from math import exp, inf, isclose, nan

import pytest

from fxmm.pricing import FxOptionInputs, garman_kohlhagen


def test_fx_put_call_parity() -> None:
    inputs = FxOptionInputs(
        spot=1.10,
        strike=1.12,
        time_to_expiry=0.5,
        domestic_rate=0.05,
        foreign_rate=0.03,
        volatility=0.12,
        option_type="call",
    )
    call = garman_kohlhagen(inputs)
    put = garman_kohlhagen(FxOptionInputs(**{**inputs.__dict__, "option_type": "put"}))

    left_side = call.price - put.price
    right_side = inputs.spot * exp(-inputs.foreign_rate * inputs.time_to_expiry) - inputs.strike * exp(
        -inputs.domestic_rate * inputs.time_to_expiry
    )

    assert isclose(left_side, right_side, rel_tol=1e-12, abs_tol=1e-12)


def test_call_delta_positive_and_put_delta_negative() -> None:
    base_inputs = {
        "spot": 1.10,
        "strike": 1.10,
        "time_to_expiry": 1.0,
        "domestic_rate": 0.04,
        "foreign_rate": 0.02,
        "volatility": 0.15,
    }
    call = garman_kohlhagen(FxOptionInputs(**base_inputs, option_type="call"))
    put = garman_kohlhagen(FxOptionInputs(**base_inputs, option_type="put"))

    assert call.delta > 0
    assert put.delta < 0


def test_gamma_and_vega_positive() -> None:
    result = garman_kohlhagen(
        FxOptionInputs(
            spot=1.10,
            strike=1.10,
            time_to_expiry=1.0,
            domestic_rate=0.04,
            foreign_rate=0.02,
            volatility=0.15,
            option_type="call",
        )
    )

    assert result.gamma > 0
    assert result.vega > 0


def test_vanna_matches_delta_sensitivity_to_volatility() -> None:
    inputs = FxOptionInputs(
        spot=1.10,
        strike=1.12,
        time_to_expiry=0.5,
        domestic_rate=0.05,
        foreign_rate=0.03,
        volatility=0.12,
        option_type="call",
    )
    bump = 1e-5

    base = garman_kohlhagen(inputs)
    up = garman_kohlhagen(FxOptionInputs(**{**inputs.__dict__, "volatility": inputs.volatility + bump}))
    down = garman_kohlhagen(FxOptionInputs(**{**inputs.__dict__, "volatility": inputs.volatility - bump}))
    numerical_vanna = (up.delta - down.delta) / (2.0 * bump)

    assert isclose(base.vanna, numerical_vanna, rel_tol=1e-8, abs_tol=1e-8)


def test_volga_matches_vega_sensitivity_to_volatility() -> None:
    inputs = FxOptionInputs(
        spot=1.10,
        strike=1.12,
        time_to_expiry=0.5,
        domestic_rate=0.05,
        foreign_rate=0.03,
        volatility=0.12,
        option_type="call",
    )
    bump = 1e-5

    base = garman_kohlhagen(inputs)
    up = garman_kohlhagen(FxOptionInputs(**{**inputs.__dict__, "volatility": inputs.volatility + bump}))
    down = garman_kohlhagen(FxOptionInputs(**{**inputs.__dict__, "volatility": inputs.volatility - bump}))
    numerical_volga = (up.vega - down.vega) / (2.0 * bump)

    assert isclose(base.volga, numerical_volga, rel_tol=1e-8, abs_tol=1e-8)


@pytest.mark.parametrize("bad_spot", [0.0, -1.0])
def test_invalid_spot_rejected(bad_spot: float) -> None:
    with pytest.raises(ValueError):
        garman_kohlhagen(
            FxOptionInputs(
                spot=bad_spot,
                strike=1.10,
                time_to_expiry=1.0,
                domestic_rate=0.04,
                foreign_rate=0.02,
                volatility=0.15,
                option_type="call",
            )
        )


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("spot", nan),
        ("strike", inf),
        ("time_to_expiry", 0.0),
        ("time_to_expiry", 1e-12),
        ("volatility", 0.0),
        ("volatility", 12.0),
    ],
)
def test_invalid_numerical_inputs_rejected(field_name: str, bad_value: float) -> None:
    values = {
        "spot": 1.10,
        "strike": 1.10,
        "time_to_expiry": 1.0,
        "domestic_rate": 0.04,
        "foreign_rate": 0.02,
        "volatility": 0.15,
        "option_type": "call",
    }
    values[field_name] = bad_value

    with pytest.raises(ValueError):
        garman_kohlhagen(FxOptionInputs(**values))
