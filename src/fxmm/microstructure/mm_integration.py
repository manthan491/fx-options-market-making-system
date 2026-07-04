from dataclasses import dataclass

from fxmm.market_making import Fill, InventoryState, PnLSnapshot, apply_fill, mark_to_market
from fxmm.microstructure.order_book import LimitOrderBook, Trade


@dataclass(frozen=True)
class MarketMakerBookResult:
    trades: tuple[Trade, ...]
    own_fills: tuple[Fill, ...]
    state: InventoryState
    pnl: PnLSnapshot


def add_market_maker_quote(
    book: LimitOrderBook,
    owner: str,
    bid: float,
    ask: float,
    quantity: float,
    timestamp: int,
) -> None:
    """Place a two-sided market-maker quote into the book."""
    book.add_quote(owner=owner, bid_price=bid, ask_price=ask, quantity=quantity, timestamp=timestamp)


def execute_flow_and_update_market_maker(
    book: LimitOrderBook,
    market_order_side: str,
    market_order_quantity: float,
    market_maker_owner: str,
    state: InventoryState,
    fair_value: float,
) -> MarketMakerBookResult:
    """Execute market flow and update market-maker inventory for own fills."""
    trades = tuple(book.execute_market_order(market_order_side, market_order_quantity))
    own_fills: list[Fill] = []
    updated_state = state

    for trade in trades:
        if trade.resting_owner != market_maker_owner:
            continue

        fill_side = "sell" if trade.aggressor_side == "buy" else "buy"
        fill = Fill(side=fill_side, price=trade.price, quantity=trade.quantity)
        own_fills.append(fill)
        updated_state = apply_fill(updated_state, fill)

    pnl = mark_to_market(updated_state, fair_value)
    return MarketMakerBookResult(
        trades=trades,
        own_fills=tuple(own_fills),
        state=updated_state,
        pnl=pnl,
    )

