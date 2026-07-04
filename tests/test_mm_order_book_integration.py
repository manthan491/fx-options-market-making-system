import pytest

from fxmm.market_making import InventoryState
from fxmm.microstructure import (
    LimitOrder,
    LimitOrderBook,
    add_market_maker_quote,
    execute_flow_and_update_market_maker,
)


def test_market_maker_ask_fill_updates_short_inventory_and_pnl() -> None:
    book = LimitOrderBook()
    add_market_maker_quote(book, owner="mm", bid=99.0, ask=101.0, quantity=10.0, timestamp=1)

    result = execute_flow_and_update_market_maker(
        book=book,
        market_order_side="buy",
        market_order_quantity=5.0,
        market_maker_owner="mm",
        state=InventoryState(),
        fair_value=100.0,
    )

    assert len(result.own_fills) == 1
    assert result.own_fills[0].side == "sell"
    assert result.own_fills[0].price == pytest.approx(101.0)
    assert result.state.position == pytest.approx(-5.0)
    assert result.state.cash == pytest.approx(505.0)
    assert result.pnl.mark_to_market_pnl == pytest.approx(5.0)


def test_market_maker_bid_fill_updates_long_inventory_and_pnl() -> None:
    book = LimitOrderBook()
    add_market_maker_quote(book, owner="mm", bid=99.0, ask=101.0, quantity=10.0, timestamp=1)

    result = execute_flow_and_update_market_maker(
        book=book,
        market_order_side="sell",
        market_order_quantity=5.0,
        market_maker_owner="mm",
        state=InventoryState(),
        fair_value=100.0,
    )

    assert result.own_fills[0].side == "buy"
    assert result.own_fills[0].price == pytest.approx(99.0)
    assert result.state.position == pytest.approx(5.0)
    assert result.state.cash == pytest.approx(-495.0)
    assert result.pnl.mark_to_market_pnl == pytest.approx(5.0)


def test_market_maker_does_not_fill_until_queue_ahead_is_consumed() -> None:
    book = LimitOrderBook()
    book.add_limit_order(LimitOrder("ahead", "other", "sell", 101.0, 10.0, timestamp=1))
    add_market_maker_quote(book, owner="mm", bid=99.0, ask=101.0, quantity=10.0, timestamp=2)

    result = execute_flow_and_update_market_maker(
        book=book,
        market_order_side="buy",
        market_order_quantity=5.0,
        market_maker_owner="mm",
        state=InventoryState(),
        fair_value=100.0,
    )

    assert len(result.trades) == 1
    assert result.trades[0].resting_owner == "other"
    assert result.own_fills == ()
    assert result.state.position == pytest.approx(0.0)
    assert result.pnl.mark_to_market_pnl == pytest.approx(0.0)

