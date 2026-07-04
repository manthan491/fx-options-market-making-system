from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Fill:
    side: str
    price: float
    quantity: float


@dataclass(frozen=True)
class InventoryState:
    position: float = 0.0
    cash: float = 0.0


@dataclass(frozen=True)
class PnLSnapshot:
    position: float
    cash: float
    fair_value: float
    mark_to_market_pnl: float


def _require_finite(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def validate_fill(fill: Fill) -> None:
    if fill.side not in {"buy", "sell"}:
        raise ValueError("fill side must be 'buy' or 'sell'")
    _require_finite("fill price", fill.price)
    _require_finite("fill quantity", fill.quantity)
    if fill.price <= 0:
        raise ValueError("fill price must be positive")
    if fill.quantity <= 0:
        raise ValueError("fill quantity must be positive")


def apply_fill(state: InventoryState, fill: Fill) -> InventoryState:
    """Apply a fill to inventory and cash."""
    validate_fill(fill)
    _require_finite("position", state.position)
    _require_finite("cash", state.cash)

    if fill.side == "buy":
        return InventoryState(
            position=state.position + fill.quantity,
            cash=state.cash - fill.price * fill.quantity,
        )

    return InventoryState(
        position=state.position - fill.quantity,
        cash=state.cash + fill.price * fill.quantity,
    )


def mark_to_market(state: InventoryState, fair_value: float) -> PnLSnapshot:
    """Mark current inventory to a fair value."""
    _require_finite("position", state.position)
    _require_finite("cash", state.cash)
    _require_finite("fair_value", fair_value)
    if fair_value <= 0:
        raise ValueError("fair_value must be positive")

    pnl = state.cash + state.position * fair_value
    return PnLSnapshot(
        position=state.position,
        cash=state.cash,
        fair_value=fair_value,
        mark_to_market_pnl=pnl,
    )

