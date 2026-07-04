from dataclasses import dataclass
from random import Random

from fxmm.market_making import InventoryState, QuoteInputs, make_inventory_volatility_quote
from fxmm.microstructure.depth import OrderBookSnapshot, build_order_book_snapshot
from fxmm.microstructure.mm_integration import (
    MarketMakerBookResult,
    add_market_maker_quote,
    execute_flow_and_update_market_maker,
)
from fxmm.microstructure.order_book import LimitOrder, LimitOrderBook


@dataclass(frozen=True)
class SimulatedStep:
    step: int
    market_order_side: str
    market_order_quantity: float
    book_result: MarketMakerBookResult
    depth_snapshot: OrderBookSnapshot


@dataclass(frozen=True)
class SimulatedRun:
    steps: tuple[SimulatedStep, ...]
    final_state: InventoryState
    final_pnl: float


def seed_background_liquidity(
    book: LimitOrderBook,
    fair_value: float,
    levels: int = 3,
    level_spacing: float = 0.5,
    quantity: float = 20.0,
) -> None:
    """Add simple background depth around fair value."""
    if levels <= 0:
        raise ValueError("levels must be positive")
    if level_spacing <= 0:
        raise ValueError("level_spacing must be positive")
    if quantity <= 0:
        raise ValueError("quantity must be positive")

    timestamp = 0
    for level in range(1, levels + 1):
        book.add_limit_order(
            LimitOrder(
                order_id=f"bg_bid_{level}",
                owner="background",
                side="buy",
                price=fair_value - level * level_spacing,
                quantity=quantity,
                timestamp=timestamp,
            )
        )
        book.add_limit_order(
            LimitOrder(
                order_id=f"bg_ask_{level}",
                owner="background",
                side="sell",
                price=fair_value + level * level_spacing,
                quantity=quantity,
                timestamp=timestamp,
            )
        )
        timestamp += 1


def run_simple_market_making_simulation(
    steps: int,
    fair_value: float,
    base_half_spread: float,
    volatility: float,
    volatility_spread_multiplier: float,
    inventory_skew: float,
    quote_quantity: float,
    flow_quantity: float,
    seed: int = 7,
    owner: str = "mm",
) -> SimulatedRun:
    """Run a simple reproducible market-making loop."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if quote_quantity <= 0:
        raise ValueError("quote_quantity must be positive")
    if flow_quantity <= 0:
        raise ValueError("flow_quantity must be positive")

    rng = Random(seed)
    state = InventoryState()
    simulated_steps: list[SimulatedStep] = []

    for step in range(steps):
        book = LimitOrderBook()
        seed_background_liquidity(book, fair_value=fair_value)

        quote = make_inventory_volatility_quote(
            QuoteInputs(
                fair_value=fair_value,
                base_half_spread=base_half_spread,
                volatility=volatility,
                volatility_spread_multiplier=volatility_spread_multiplier,
                inventory=state.position,
                inventory_skew=inventory_skew,
            )
        )
        add_market_maker_quote(
            book,
            owner=owner,
            bid=quote.bid,
            ask=quote.ask,
            quantity=quote_quantity,
            timestamp=100 + step,
        )

        market_order_side = "buy" if rng.random() < 0.5 else "sell"
        book_result = execute_flow_and_update_market_maker(
            book=book,
            market_order_side=market_order_side,
            market_order_quantity=flow_quantity,
            market_maker_owner=owner,
            state=state,
            fair_value=fair_value,
        )
        state = book_result.state
        depth_snapshot = build_order_book_snapshot(book, own_owner=owner)

        simulated_steps.append(
            SimulatedStep(
                step=step,
                market_order_side=market_order_side,
                market_order_quantity=flow_quantity,
                book_result=book_result,
                depth_snapshot=depth_snapshot,
            )
        )

    final_pnl = simulated_steps[-1].book_result.pnl.mark_to_market_pnl
    return SimulatedRun(
        steps=tuple(simulated_steps),
        final_state=state,
        final_pnl=final_pnl,
    )

