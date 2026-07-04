from dataclasses import dataclass
from math import isfinite

from fxmm.pricing.fx_conventions import fx_forward, strike_from_forward_delta


MAX_VOLATILITY = 5.0


@dataclass(frozen=True)
class FxSmileQuote:
    spot: float
    domestic_rate: float
    foreign_rate: float
    time_to_expiry: float
    atm_vol: float
    risk_reversal_25d: float
    butterfly_25d: float
    delta: float = 0.25


@dataclass(frozen=True)
class FxSmilePoint:
    label: str
    strike: float
    volatility: float
    option_type: str
    absolute_delta: float


@dataclass(frozen=True)
class FxSmile:
    forward: float
    atm_strike: float
    points: tuple[FxSmilePoint, FxSmilePoint, FxSmilePoint]


def validate_volatility(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    if value > MAX_VOLATILITY:
        raise ValueError(f"{name} must be in decimal form and no greater than {MAX_VOLATILITY}")


def vols_from_atm_rr_bf(atm_vol: float, risk_reversal: float, butterfly: float) -> tuple[float, float, float]:
    """Convert ATM, RR, BF quotes into 25D put, ATM, and 25D call vols."""
    validate_volatility("atm_vol", atm_vol)
    if not isfinite(risk_reversal):
        raise ValueError("risk_reversal must be finite")
    if not isfinite(butterfly):
        raise ValueError("butterfly must be finite")

    put_vol = atm_vol + butterfly - 0.5 * risk_reversal
    call_vol = atm_vol + butterfly + 0.5 * risk_reversal
    validate_volatility("put_vol", put_vol)
    validate_volatility("call_vol", call_vol)

    return put_vol, atm_vol, call_vol


def build_25_delta_smile(quote: FxSmileQuote) -> FxSmile:
    """Build a three-point FX smile from ATM, 25D RR, and 25D BF quotes."""
    if not 0.0 < quote.delta < 1.0:
        raise ValueError("delta must be between 0 and 1")

    put_vol, atm_vol, call_vol = vols_from_atm_rr_bf(
        quote.atm_vol,
        quote.risk_reversal_25d,
        quote.butterfly_25d,
    )
    forward = fx_forward(quote.spot, quote.domestic_rate, quote.foreign_rate, quote.time_to_expiry)
    put_strike = strike_from_forward_delta(forward, quote.delta, quote.time_to_expiry, put_vol, "put")
    call_strike = strike_from_forward_delta(forward, quote.delta, quote.time_to_expiry, call_vol, "call")

    points = (
        FxSmilePoint("25d_put", put_strike, put_vol, "put", quote.delta),
        FxSmilePoint("atm", forward, atm_vol, "atm", 0.50),
        FxSmilePoint("25d_call", call_strike, call_vol, "call", quote.delta),
    )
    return FxSmile(forward=forward, atm_strike=forward, points=points)

