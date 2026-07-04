from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class QuoteInputs:
    fair_value: float
    base_half_spread: float
    volatility: float
    volatility_spread_multiplier: float
    inventory: float
    inventory_skew: float


@dataclass(frozen=True)
class QuoteResult:
    bid: float
    ask: float
    mid: float
    half_spread: float
    inventory_adjustment: float


def _require_finite(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def validate_quote_inputs(inputs: QuoteInputs) -> None:
    numeric_fields = {
        "fair_value": inputs.fair_value,
        "base_half_spread": inputs.base_half_spread,
        "volatility": inputs.volatility,
        "volatility_spread_multiplier": inputs.volatility_spread_multiplier,
        "inventory": inputs.inventory,
        "inventory_skew": inputs.inventory_skew,
    }
    for name, value in numeric_fields.items():
        _require_finite(name, value)

    if inputs.fair_value <= 0:
        raise ValueError("fair_value must be positive")
    if inputs.base_half_spread <= 0:
        raise ValueError("base_half_spread must be positive")
    if inputs.volatility < 0:
        raise ValueError("volatility cannot be negative")
    if inputs.volatility_spread_multiplier < 0:
        raise ValueError("volatility_spread_multiplier cannot be negative")
    if inputs.inventory_skew < 0:
        raise ValueError("inventory_skew cannot be negative")


def make_inventory_volatility_quote(inputs: QuoteInputs) -> QuoteResult:
    """Create an inventory-aware and volatility-aware bid/ask quote."""
    validate_quote_inputs(inputs)

    half_spread = inputs.base_half_spread + inputs.volatility * inputs.volatility_spread_multiplier
    inventory_adjustment = inputs.inventory * inputs.inventory_skew
    mid = inputs.fair_value - inventory_adjustment
    bid = mid - half_spread
    ask = mid + half_spread

    if bid <= 0:
        raise ValueError("quote parameters produce a non-positive bid")
    if bid >= ask:
        raise ValueError("quote parameters produce a crossed market")

    return QuoteResult(
        bid=bid,
        ask=ask,
        mid=mid,
        half_spread=half_spread,
        inventory_adjustment=inventory_adjustment,
    )

