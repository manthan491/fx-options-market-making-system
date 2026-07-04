from dataclasses import dataclass
from datetime import datetime

from fxmm.market_making.fair_value import (
    FairValueCheck,
    FairValueGuardrails,
    FairValueSnapshot,
    check_fair_value_snapshot,
)
from fxmm.market_making.inventory import Fill, InventoryState, PnLSnapshot, apply_fill, mark_to_market
from fxmm.market_making.quotes import QuoteInputs, QuoteResult, make_inventory_volatility_quote


@dataclass(frozen=True)
class MarketMakerStepInputs:
    state: InventoryState
    fair_value_snapshot: FairValueSnapshot
    guardrails: FairValueGuardrails
    base_half_spread: float
    volatility: float
    volatility_spread_multiplier: float
    inventory_skew: float
    fills: tuple[Fill, ...] = ()
    now: datetime | None = None


@dataclass(frozen=True)
class MarketMakerStepResult:
    fair_value_check: FairValueCheck
    quote: QuoteResult | None
    state: InventoryState
    pnl: PnLSnapshot


def run_market_maker_step(inputs: MarketMakerStepInputs) -> MarketMakerStepResult:
    """Run one market-making step: guardrails, quote, fills, mark-to-market."""
    fair_value_check = check_fair_value_snapshot(
        inputs.fair_value_snapshot,
        inputs.guardrails,
        now=inputs.now,
    )

    quote: QuoteResult | None = None
    if fair_value_check.is_quotable:
        quote = make_inventory_volatility_quote(
            QuoteInputs(
                fair_value=inputs.fair_value_snapshot.fair_value,
                base_half_spread=inputs.base_half_spread,
                volatility=inputs.volatility,
                volatility_spread_multiplier=inputs.volatility_spread_multiplier,
                inventory=inputs.state.position,
                inventory_skew=inputs.inventory_skew,
            )
        )

    state = inputs.state
    for fill in inputs.fills:
        state = apply_fill(state, fill)

    pnl = mark_to_market(state, inputs.fair_value_snapshot.fair_value)

    return MarketMakerStepResult(
        fair_value_check=fair_value_check,
        quote=quote,
        state=state,
        pnl=pnl,
    )

