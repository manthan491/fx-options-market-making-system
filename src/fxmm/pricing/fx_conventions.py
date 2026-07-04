from math import exp, isfinite, log, sqrt
from statistics import NormalDist

from fxmm.pricing.garman_kohlhagen import normal_cdf


STANDARD_NORMAL = NormalDist()
MIN_TIME_TO_EXPIRY = 1e-8
MIN_VOLATILITY = 1e-8


def validate_positive_finite(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def fx_forward(spot: float, domestic_rate: float, foreign_rate: float, time_to_expiry: float) -> float:
    """Return the FX forward implied by covered interest parity."""
    validate_positive_finite("spot", spot)
    if not isfinite(domestic_rate):
        raise ValueError("domestic_rate must be finite")
    if not isfinite(foreign_rate):
        raise ValueError("foreign_rate must be finite")
    if time_to_expiry < MIN_TIME_TO_EXPIRY:
        raise ValueError(f"time_to_expiry must be at least {MIN_TIME_TO_EXPIRY}")

    return spot * exp((domestic_rate - foreign_rate) * time_to_expiry)


def forward_delta_from_strike(
    forward: float,
    strike: float,
    time_to_expiry: float,
    volatility: float,
    option_type: str,
) -> float:
    """Return non-premium-adjusted forward delta for an FX option."""
    validate_positive_finite("forward", forward)
    validate_positive_finite("strike", strike)
    if time_to_expiry < MIN_TIME_TO_EXPIRY:
        raise ValueError(f"time_to_expiry must be at least {MIN_TIME_TO_EXPIRY}")
    if volatility < MIN_VOLATILITY:
        raise ValueError(f"volatility must be at least {MIN_VOLATILITY}")
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    vol_sqrt_time = volatility * sqrt(time_to_expiry)
    d1 = (log(forward / strike) + 0.5 * volatility * volatility * time_to_expiry) / vol_sqrt_time

    if option_type == "call":
        return normal_cdf(d1)
    return -normal_cdf(-d1)


def strike_from_forward_delta(
    forward: float,
    absolute_delta: float,
    time_to_expiry: float,
    volatility: float,
    option_type: str,
) -> float:
    """Convert an absolute forward delta quote into a strike."""
    validate_positive_finite("forward", forward)
    if not 0.0 < absolute_delta < 1.0:
        raise ValueError("absolute_delta must be between 0 and 1")
    if time_to_expiry < MIN_TIME_TO_EXPIRY:
        raise ValueError(f"time_to_expiry must be at least {MIN_TIME_TO_EXPIRY}")
    if volatility < MIN_VOLATILITY:
        raise ValueError(f"volatility must be at least {MIN_VOLATILITY}")
    if option_type not in {"call", "put"}:
        raise ValueError("option_type must be 'call' or 'put'")

    if option_type == "call":
        d1 = STANDARD_NORMAL.inv_cdf(absolute_delta)
    else:
        d1 = STANDARD_NORMAL.inv_cdf(1.0 - absolute_delta)

    vol_sqrt_time = volatility * sqrt(time_to_expiry)
    return forward * exp(0.5 * volatility * volatility * time_to_expiry - d1 * vol_sqrt_time)

