from dataclasses import dataclass
from math import erf, exp, isfinite, log, pi, sqrt


SQRT_2 = sqrt(2.0)
SQRT_2PI = sqrt(2.0 * pi)
MIN_TIME_TO_EXPIRY = 1e-8
MIN_VOLATILITY = 1e-8
MAX_VOLATILITY = 5.0


def normal_cdf(x: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + erf(x / SQRT_2))


def normal_pdf(x: float) -> float:
    """Standard normal probability density function."""
    return exp(-0.5 * x * x) / SQRT_2PI


@dataclass(frozen=True)
class FxOptionInputs:
    spot: float
    strike: float
    time_to_expiry: float
    domestic_rate: float
    foreign_rate: float
    volatility: float
    option_type: str


@dataclass(frozen=True)
class FxOptionResult:
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    vanna: float
    volga: float
    d1: float
    d2: float


def validate_inputs(inputs: FxOptionInputs) -> None:
    numeric_fields = {
        "spot": inputs.spot,
        "strike": inputs.strike,
        "time_to_expiry": inputs.time_to_expiry,
        "domestic_rate": inputs.domestic_rate,
        "foreign_rate": inputs.foreign_rate,
        "volatility": inputs.volatility,
    }
    for field_name, value in numeric_fields.items():
        if not isfinite(value):
            raise ValueError(f"{field_name} must be finite")

    if inputs.spot <= 0:
        raise ValueError("spot must be positive")
    if inputs.strike <= 0:
        raise ValueError("strike must be positive")
    if inputs.time_to_expiry < MIN_TIME_TO_EXPIRY:
        raise ValueError(f"time_to_expiry must be at least {MIN_TIME_TO_EXPIRY}")
    if inputs.volatility < MIN_VOLATILITY:
        raise ValueError(f"volatility must be at least {MIN_VOLATILITY}")
    if inputs.volatility > MAX_VOLATILITY:
        raise ValueError("volatility must be in decimal form and no greater than 5.0")
    if inputs.option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")


def garman_kohlhagen(inputs: FxOptionInputs) -> FxOptionResult:
    """Price an FX option and return its main Greeks."""
    validate_inputs(inputs)

    spot = inputs.spot
    strike = inputs.strike
    time = inputs.time_to_expiry
    rd = inputs.domestic_rate
    rf = inputs.foreign_rate
    vol = inputs.volatility

    sqrt_time = sqrt(time)
    foreign_discount = exp(-rf * time)
    domestic_discount = exp(-rd * time)

    d1 = (log(spot / strike) + (rd - rf + 0.5 * vol * vol) * time) / (vol * sqrt_time)
    d2 = d1 - vol * sqrt_time

    gamma = foreign_discount * normal_pdf(d1) / (spot * vol * sqrt_time)
    vega = spot * foreign_discount * normal_pdf(d1) * sqrt_time
    vanna = -foreign_discount * normal_pdf(d1) * d2 / vol
    volga = vega * d1 * d2 / vol

    if inputs.option_type == "call":
        price = spot * foreign_discount * normal_cdf(d1) - strike * domestic_discount * normal_cdf(d2)
        delta = foreign_discount * normal_cdf(d1)
        theta = (
            -(spot * foreign_discount * normal_pdf(d1) * vol) / (2.0 * sqrt_time)
            + rf * spot * foreign_discount * normal_cdf(d1)
            - rd * strike * domestic_discount * normal_cdf(d2)
        )
    else:
        price = strike * domestic_discount * normal_cdf(-d2) - spot * foreign_discount * normal_cdf(-d1)
        delta = -foreign_discount * normal_cdf(-d1)
        theta = (
            -(spot * foreign_discount * normal_pdf(d1) * vol) / (2.0 * sqrt_time)
            - rf * spot * foreign_discount * normal_cdf(-d1)
            + rd * strike * domestic_discount * normal_cdf(-d2)
        )

    return FxOptionResult(
        price=price,
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta,
        vanna=vanna,
        volga=volga,
        d1=d1,
        d2=d2,
    )
