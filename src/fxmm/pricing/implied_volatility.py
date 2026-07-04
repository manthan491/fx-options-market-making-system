from dataclasses import replace
from math import exp, isfinite

from fxmm.pricing.garman_kohlhagen import FxOptionInputs, garman_kohlhagen


def intrinsic_lower_bound(inputs: FxOptionInputs) -> float:
    """Return the discounted intrinsic lower bound for an FX option."""
    foreign_discount = exp(-inputs.foreign_rate * inputs.time_to_expiry)
    domestic_discount = exp(-inputs.domestic_rate * inputs.time_to_expiry)

    if inputs.option_type == "call":
        return max(inputs.spot * foreign_discount - inputs.strike * domestic_discount, 0.0)
    if inputs.option_type == "put":
        return max(inputs.strike * domestic_discount - inputs.spot * foreign_discount, 0.0)
    raise ValueError("option_type must be 'call' or 'put'")


def implied_volatility_bisection(
    market_price: float,
    inputs: FxOptionInputs,
    low_vol: float = 1e-6,
    high_vol: float = 5.0,
    tolerance: float = 1e-8,
    max_iterations: int = 100,
) -> float:
    """Solve for implied volatility using robust bisection."""
    if not isfinite(market_price):
        raise ValueError("market_price must be finite")
    if market_price <= 0:
        raise ValueError("market_price must be positive")
    if low_vol <= 0 or high_vol <= 0:
        raise ValueError("volatility bounds must be positive")
    if low_vol >= high_vol:
        raise ValueError("low_vol must be less than high_vol")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive")

    lower_bound = intrinsic_lower_bound(inputs)
    if market_price < lower_bound:
        raise ValueError("market_price is below the no-arbitrage lower bound")

    low_price = garman_kohlhagen(replace(inputs, volatility=low_vol)).price
    high_price = garman_kohlhagen(replace(inputs, volatility=high_vol)).price
    if market_price < low_price or market_price > high_price:
        raise ValueError("market_price is outside prices produced by the volatility bounds")

    for _ in range(max_iterations):
        mid_vol = (low_vol + high_vol) / 2.0
        mid_price = garman_kohlhagen(replace(inputs, volatility=mid_vol)).price
        error = mid_price - market_price

        if abs(error) <= tolerance:
            return mid_vol
        if error < 0:
            low_vol = mid_vol
        else:
            high_vol = mid_vol

    return (low_vol + high_vol) / 2.0

