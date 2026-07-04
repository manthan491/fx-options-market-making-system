import pytest

from fxmm.microstructure import LimitOrder, LimitOrderBook


def test_best_bid_uses_price_priority_first() -> None:
    book = LimitOrderBook()
    book.add_limit_order(LimitOrder("bid_low", "other", "buy", 99.0, 10.0, timestamp=1))
    book.add_limit_order(LimitOrder("bid_high", "other", "buy", 100.0, 10.0, timestamp=2))

    assert book.best_bid().order_id == "bid_high"


def test_best_ask_uses_lowest_price_first() -> None:
    book = LimitOrderBook()
    book.add_limit_order(LimitOrder("ask_high", "other", "sell", 101.0, 10.0, timestamp=1))
    book.add_limit_order(LimitOrder("ask_low", "other", "sell", 100.0, 10.0, timestamp=2))

    assert book.best_ask().order_id == "ask_low"


def test_same_price_uses_time_priority() -> None:
    book = LimitOrderBook()
    book.add_limit_order(LimitOrder("first", "other", "buy", 100.0, 10.0, timestamp=1))
    book.add_limit_order(LimitOrder("second", "other", "buy", 100.0, 10.0, timestamp=2))

    trades = book.execute_market_order("sell", quantity=15.0)

    assert [trade.resting_order_id for trade in trades] == ["first", "second"]
    assert [trade.quantity for trade in trades] == pytest.approx([10.0, 5.0])
    assert book.best_bid().order_id == "second"
    assert book.best_bid().quantity == pytest.approx(5.0)


def test_market_buy_lifts_asks_from_lowest_price() -> None:
    book = LimitOrderBook()
    book.add_limit_order(LimitOrder("ask_101", "other", "sell", 101.0, 10.0, timestamp=1))
    book.add_limit_order(LimitOrder("ask_100", "other", "sell", 100.0, 10.0, timestamp=2))

    trades = book.execute_market_order("buy", quantity=12.0)

    assert [trade.price for trade in trades] == pytest.approx([100.0, 101.0])
    assert [trade.quantity for trade in trades] == pytest.approx([10.0, 2.0])


def test_rejects_invalid_limit_order() -> None:
    book = LimitOrderBook()

    with pytest.raises(ValueError, match="price"):
        book.add_limit_order(LimitOrder("bad", "other", "buy", -1.0, 10.0, timestamp=1))

