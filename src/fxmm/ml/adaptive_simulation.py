from collections.abc import Callable
from dataclasses import dataclass
from random import Random

import pandas as pd

from fxmm.market_making import InventoryState, QuoteInputs, make_inventory_volatility_quote, mark_to_market
from fxmm.microstructure import (
    LimitOrderBook,
    MarketMakerBookResult,
    OrderBookSnapshot,
    add_market_maker_quote,
    build_order_book_snapshot,
    execute_flow_and_update_market_maker,
    seed_background_liquidity,
)
from fxmm.ml.fill_dataset import FillFeatureRecord, build_fill_dataset
from fxmm.ml.quote_policy import ToxicityPolicy, ToxicityQuoteDecision, quote_decision_from_toxic_probability


ToxicityProbabilityFn = Callable[[float, float, str], float]


@dataclass(frozen=True)
class MLAwareStep:
    step: int
    fair_value: float
    future_fair_value: float
    volatility: float
    book_imbalance: float
    market_order_side: str
    toxic_probability: float
    quote_decision: ToxicityQuoteDecision
    book_result: MarketMakerBookResult | None
    depth_snapshot: OrderBookSnapshot | None


@dataclass(frozen=True)
class MLAwareRun:
    steps: tuple[MLAwareStep, ...]
    fill_records: tuple[FillFeatureRecord, ...]
    fill_dataset: pd.DataFrame
    final_state: InventoryState
    final_pnl: float


def default_toxic_probability_estimate(
    volatility: float,
    book_imbalance: float,
    market_order_side: str,
) -> float:
    """Estimate toxic-flow probability from simple microstructure signals."""
    if market_order_side not in {"buy", "sell"}:
        raise ValueError("market_order_side must be 'buy' or 'sell'")

    directional_pressure = book_imbalance if market_order_side == "buy" else -book_imbalance
    probability = 0.20 + 1.20 * volatility + 0.35 * max(directional_pressure, 0.0)
    return min(0.99, max(0.01, probability))


def _future_fair_value(
    fair_value: float,
    market_order_side: str,
    toxic_probability: float,
    rng: Random,
) -> float:
    toxic_move = rng.random() < toxic_probability
    if market_order_side == "buy":
        direction = 1.0 if toxic_move else -1.0
    else:
        direction = -1.0 if toxic_move else 1.0

    move_size = rng.uniform(0.2, 1.2) if toxic_move else rng.uniform(0.05, 0.6)
    return max(0.01, fair_value + direction * move_size)


def run_ml_aware_market_making_simulation(
    steps: int,
    fair_value: float,
    base_half_spread: float,
    volatility: float,
    volatility_spread_multiplier: float,
    inventory_skew: float,
    quote_quantity: float,
    flow_quantity: float,
    toxicity_policy: ToxicityPolicy = ToxicityPolicy(),
    toxicity_probability_fn: ToxicityProbabilityFn = default_toxic_probability_estimate,
    seed: int = 31,
    owner: str = "mm",
) -> MLAwareRun:
    """Run a market-making loop that adapts quotes using toxic-flow probability."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if quote_quantity <= 0:
        raise ValueError("quote_quantity must be positive")
    if flow_quantity <= 0:
        raise ValueError("flow_quantity must be positive")

    rng = Random(seed)
    state = InventoryState()
    current_fair_value = fair_value
    simulated_steps: list[MLAwareStep] = []
    fill_records: list[FillFeatureRecord] = []

    for step in range(steps):
        book = LimitOrderBook()
        seed_background_liquidity(book, fair_value=current_fair_value)
        market_order_side = "buy" if rng.random() < 0.5 else "sell"
        book_imbalance = rng.uniform(-1.0, 1.0)
        toxic_probability = toxicity_probability_fn(volatility, book_imbalance, market_order_side)
        quote_decision = quote_decision_from_toxic_probability(toxic_probability, toxicity_policy)
        future_fair_value = _future_fair_value(current_fair_value, market_order_side, toxic_probability, rng)

        book_result: MarketMakerBookResult | None = None
        depth_snapshot: OrderBookSnapshot | None = None
        if quote_decision.should_quote:
            quote = make_inventory_volatility_quote(
                QuoteInputs(
                    fair_value=current_fair_value,
                    base_half_spread=base_half_spread * quote_decision.spread_multiplier,
                    volatility=volatility,
                    volatility_spread_multiplier=volatility_spread_multiplier,
                    inventory=state.position,
                    inventory_skew=inventory_skew,
                )
            )
            adjusted_quantity = quote_quantity * quote_decision.size_multiplier
            add_market_maker_quote(
                book,
                owner=owner,
                bid=quote.bid,
                ask=quote.ask,
                quantity=adjusted_quantity,
                timestamp=100 + step,
            )
            book_result = execute_flow_and_update_market_maker(
                book=book,
                market_order_side=market_order_side,
                market_order_quantity=flow_quantity,
                market_maker_owner=owner,
                state=state,
                fair_value=current_fair_value,
            )
            for fill in book_result.own_fills:
                fill_records.append(
                    FillFeatureRecord(
                        fill=fill,
                        fair_value_at_fill=current_fair_value,
                        future_fair_value=future_fair_value,
                        spread=quote.ask - quote.bid,
                        inventory=state.position,
                        volatility=volatility,
                        book_imbalance=book_imbalance,
                        market_order_side=market_order_side,
                    )
                )
            state = book_result.state
            depth_snapshot = build_order_book_snapshot(book, own_owner=owner)

        simulated_steps.append(
            MLAwareStep(
                step=step,
                fair_value=current_fair_value,
                future_fair_value=future_fair_value,
                volatility=volatility,
                book_imbalance=book_imbalance,
                market_order_side=market_order_side,
                toxic_probability=toxic_probability,
                quote_decision=quote_decision,
                book_result=book_result,
                depth_snapshot=depth_snapshot,
            )
        )
        current_fair_value = future_fair_value

    fill_dataset = build_fill_dataset(tuple(fill_records)) if fill_records else pd.DataFrame()
    final_pnl = mark_to_market(state, current_fair_value).mark_to_market_pnl
    return MLAwareRun(
        steps=tuple(simulated_steps),
        fill_records=tuple(fill_records),
        fill_dataset=fill_dataset,
        final_state=state,
        final_pnl=final_pnl,
    )
