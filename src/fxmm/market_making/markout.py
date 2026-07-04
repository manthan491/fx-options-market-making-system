from dataclasses import dataclass
from math import isfinite

from fxmm.market_making.inventory import Fill


@dataclass(frozen=True)
class MarkoutResult:
    fill_side: str
    fill_price: float
    future_fair_value: float
    quantity: float
    markout_per_unit: float
    markout_pnl: float
    is_toxic: bool


def markout_fill(fill: Fill, future_fair_value: float, toxicity_threshold: float = 0.0) -> MarkoutResult:
    """Measure whether a fill moved for or against us after execution."""
    if not isfinite(future_fair_value):
        raise ValueError("future_fair_value must be finite")
    if future_fair_value <= 0:
        raise ValueError("future_fair_value must be positive")
    if not isfinite(toxicity_threshold):
        raise ValueError("toxicity_threshold must be finite")
    if toxicity_threshold < 0:
        raise ValueError("toxicity_threshold cannot be negative")

    if fill.side == "buy":
        markout_per_unit = future_fair_value - fill.price
    elif fill.side == "sell":
        markout_per_unit = fill.price - future_fair_value
    else:
        raise ValueError("fill side must be 'buy' or 'sell'")

    markout_pnl = markout_per_unit * fill.quantity
    is_toxic = markout_per_unit < -toxicity_threshold

    return MarkoutResult(
        fill_side=fill.side,
        fill_price=fill.price,
        future_fair_value=future_fair_value,
        quantity=fill.quantity,
        markout_per_unit=markout_per_unit,
        markout_pnl=markout_pnl,
        is_toxic=is_toxic,
    )


def markout_fills(
    fills: tuple[Fill, ...],
    future_fair_value: float,
    toxicity_threshold: float = 0.0,
) -> tuple[MarkoutResult, ...]:
    """Run markout analysis for multiple fills."""
    return tuple(markout_fill(fill, future_fair_value, toxicity_threshold) for fill in fills)

