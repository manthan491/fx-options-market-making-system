from dataclasses import dataclass
from random import Random

import pandas as pd
from sklearn.pipeline import Pipeline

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
from fxmm.ml.adaptive_simulation import _future_fair_value
from fxmm.ml.fill_dataset import FillFeatureRecord, build_fill_dataset
from fxmm.ml.quote_policy import ToxicityPolicy, ToxicityQuoteDecision, quote_decision_from_toxic_probability
from fxmm.ml.toxic_classifier import predict_toxic_probability


@dataclass(frozen=True)
class QuoteFeatureContext:
    fill_side: str
    expected_fill_price: float
    expected_fill_quantity: float
    fair_value_at_fill: float
    spread: float
    inventory: float
    volatility: float
    book_imbalance: float
    market_order_side: str
    recent_order_flow_imbalance: float = 0.0
    same_side_run_length: int = 0
    recent_fair_value_volatility: float = 0.0
    queue_ahead: float = 0.0
    flow_reaching_our_quote: float | None = None
    quoted_quantity: float | None = None
    missed_quantity: float = 0.0
    market_regime: str = "normal"


@dataclass(frozen=True)
class ModelAwareStep:
    step: int
    fair_value: float
    future_fair_value: float
    toxic_probability: float
    quote_decision: ToxicityQuoteDecision
    feature_row: pd.DataFrame
    book_result: MarketMakerBookResult | None
    depth_snapshot: OrderBookSnapshot | None


@dataclass(frozen=True)
class ModelAwareRun:
    steps: tuple[ModelAwareStep, ...]
    fill_records: tuple[FillFeatureRecord, ...]
    fill_dataset: pd.DataFrame
    final_state: InventoryState
    final_pnl: float


def build_quote_feature_row(context: QuoteFeatureContext) -> pd.DataFrame:
    """Build a single feature row for model inference before placing a quote."""
    quote_distance_from_fair = abs(context.expected_fill_price - context.fair_value_at_fill)
    flow_reaching_our_quote = context.expected_fill_quantity if context.flow_reaching_our_quote is None else context.flow_reaching_our_quote
    quoted_quantity = context.expected_fill_quantity if context.quoted_quantity is None else context.quoted_quantity
    queue_pressure = 0.0 if flow_reaching_our_quote <= 0 else context.queue_ahead / (context.queue_ahead + flow_reaching_our_quote)
    fill_ratio = 0.0 if quoted_quantity <= 0 else context.expected_fill_quantity / quoted_quantity
    return pd.DataFrame(
        [
            {
                "fill_side": context.fill_side,
                "fill_price": context.expected_fill_price,
                "fill_quantity": context.expected_fill_quantity,
                "fair_value_at_fill": context.fair_value_at_fill,
                "spread": context.spread,
                "inventory": context.inventory,
                "volatility": context.volatility,
                "book_imbalance": context.book_imbalance,
                "recent_order_flow_imbalance": context.recent_order_flow_imbalance,
                "same_side_run_length": context.same_side_run_length,
                "recent_fair_value_volatility": context.recent_fair_value_volatility,
                "queue_ahead": context.queue_ahead,
                "flow_reaching_our_quote": flow_reaching_our_quote,
                "quoted_quantity": quoted_quantity,
                "missed_quantity": context.missed_quantity,
                "queue_pressure": queue_pressure,
                "fill_ratio": fill_ratio,
                "market_order_side": context.market_order_side,
                "market_regime": context.market_regime,
                "quote_distance_from_fair": quote_distance_from_fair,
            }
        ]
    )


def _side_value(market_order_side: str) -> float:
    return 1.0 if market_order_side == "buy" else -1.0


def _recent_order_flow_imbalance(sides: list[str], window: int = 5) -> float:
    recent_sides = sides[-window:]
    if not recent_sides:
        return 0.0
    return sum(_side_value(side) for side in recent_sides) / len(recent_sides)


def _same_side_run_length(sides: list[str]) -> int:
    if not sides:
        return 0
    current_side = sides[-1]
    run_length = 0
    for side in reversed(sides):
        if side != current_side:
            break
        run_length += 1
    return run_length


def _recent_fair_value_volatility(fair_values: list[float], window: int = 5) -> float:
    recent_values = fair_values[-window:]
    if len(recent_values) < 2:
        return 0.0
    moves = [abs(current - previous) for previous, current in zip(recent_values, recent_values[1:])]
    return sum(moves) / len(moves)


def run_model_aware_market_making_simulation(
    model: Pipeline,
    steps: int,
    fair_value: float,
    base_half_spread: float,
    volatility: float,
    volatility_spread_multiplier: float,
    inventory_skew: float,
    quote_quantity: float,
    flow_quantity: float,
    toxicity_policy: ToxicityPolicy = ToxicityPolicy(),
    seed: int = 41,
    owner: str = "mm",
) -> ModelAwareRun:
    """Run market making with toxic probability from a trained classifier."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if quote_quantity <= 0:
        raise ValueError("quote_quantity must be positive")
    if flow_quantity <= 0:
        raise ValueError("flow_quantity must be positive")

    rng = Random(seed)
    state = InventoryState()
    current_fair_value = fair_value
    simulated_steps: list[ModelAwareStep] = []
    fill_records: list[FillFeatureRecord] = []
    market_order_sides: list[str] = []
    fair_value_history: list[float] = []

    for step in range(steps):
        book = LimitOrderBook()
        seed_background_liquidity(book, fair_value=current_fair_value)
        market_order_side = "buy" if rng.random() < 0.5 else "sell"
        book_imbalance = rng.uniform(-1.0, 1.0)
        context_sides = market_order_sides + [market_order_side]
        context_fair_values = fair_value_history + [current_fair_value]
        recent_order_flow_imbalance = _recent_order_flow_imbalance(context_sides)
        same_side_run_length = _same_side_run_length(context_sides)
        recent_fair_value_volatility = _recent_fair_value_volatility(context_fair_values)

        preliminary_quote = make_inventory_volatility_quote(
            QuoteInputs(
                fair_value=current_fair_value,
                base_half_spread=base_half_spread,
                volatility=volatility,
                volatility_spread_multiplier=volatility_spread_multiplier,
                inventory=state.position,
                inventory_skew=inventory_skew,
            )
        )
        fill_side = "sell" if market_order_side == "buy" else "buy"
        expected_fill_price = preliminary_quote.ask if fill_side == "sell" else preliminary_quote.bid
        queue_ahead = max(0.0, rng.uniform(0.0, 10.0) * (1.0 + max(abs(book_imbalance), 0.0)))
        flow_reaching_our_quote = max(0.0, flow_quantity - queue_ahead)
        expected_fill_quantity = min(quote_quantity, flow_reaching_our_quote)
        missed_quantity = max(0.0, flow_quantity - expected_fill_quantity)
        market_regime = "volatile" if volatility >= 0.18 else "normal"
        if toxic_probability_context := max(abs(book_imbalance), recent_fair_value_volatility):
            if toxic_probability_context > 0.80:
                market_regime = "toxic burst"
        feature_row = build_quote_feature_row(
            QuoteFeatureContext(
                fill_side=fill_side,
                expected_fill_price=expected_fill_price,
                expected_fill_quantity=expected_fill_quantity,
                fair_value_at_fill=current_fair_value,
                spread=preliminary_quote.ask - preliminary_quote.bid,
                inventory=state.position,
                volatility=volatility,
                book_imbalance=book_imbalance,
                market_order_side=market_order_side,
                recent_order_flow_imbalance=recent_order_flow_imbalance,
                same_side_run_length=same_side_run_length,
                recent_fair_value_volatility=recent_fair_value_volatility,
                queue_ahead=queue_ahead,
                flow_reaching_our_quote=flow_reaching_our_quote,
                quoted_quantity=quote_quantity,
                missed_quantity=missed_quantity,
                market_regime=market_regime,
            )
        )
        toxic_probability = predict_toxic_probability(model, feature_row)
        quote_decision = quote_decision_from_toxic_probability(toxic_probability, toxicity_policy)
        future_fair_value = _future_fair_value(current_fair_value, market_order_side, toxic_probability, rng)

        book_result: MarketMakerBookResult | None = None
        depth_snapshot: OrderBookSnapshot | None = None
        if quote_decision.should_quote:
            final_quote = make_inventory_volatility_quote(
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
                bid=final_quote.bid,
                ask=final_quote.ask,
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
                        spread=final_quote.ask - final_quote.bid,
                        inventory=state.position,
                        volatility=volatility,
                        book_imbalance=book_imbalance,
                        market_order_side=market_order_side,
                        recent_order_flow_imbalance=recent_order_flow_imbalance,
                        same_side_run_length=same_side_run_length,
                        recent_fair_value_volatility=recent_fair_value_volatility,
                        queue_ahead=queue_ahead,
                        flow_reaching_our_quote=flow_reaching_our_quote,
                        quoted_quantity=adjusted_quantity,
                        missed_quantity=missed_quantity,
                        market_regime=market_regime,
                    )
                )
            state = book_result.state
            depth_snapshot = build_order_book_snapshot(book, own_owner=owner)

        simulated_steps.append(
            ModelAwareStep(
                step=step,
                fair_value=current_fair_value,
                future_fair_value=future_fair_value,
                toxic_probability=toxic_probability,
                quote_decision=quote_decision,
                feature_row=feature_row,
                book_result=book_result,
                depth_snapshot=depth_snapshot,
            )
        )
        market_order_sides.append(market_order_side)
        fair_value_history.append(current_fair_value)
        current_fair_value = future_fair_value

    fill_dataset = build_fill_dataset(tuple(fill_records)) if fill_records else pd.DataFrame()
    final_pnl = mark_to_market(state, current_fair_value).mark_to_market_pnl
    return ModelAwareRun(
        steps=tuple(simulated_steps),
        fill_records=tuple(fill_records),
        fill_dataset=fill_dataset,
        final_state=state,
        final_pnl=final_pnl,
    )
