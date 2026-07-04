import pytest

from fxmm.microstructure import LimitOrder, LimitOrderBook, add_market_maker_quote, build_order_book_snapshot


def test_order_book_snapshot_aggregates_depth_levels() -> None:
    book = LimitOrderBook()
    book.add_limit_order(LimitOrder("b1", "other", "buy", 99.0, 10.0, timestamp=1))
    book.add_limit_order(LimitOrder("b2", "other", "buy", 99.0, 5.0, timestamp=2))
    book.add_limit_order(LimitOrder("a1", "other", "sell", 101.0, 7.0, timestamp=1))
    book.add_limit_order(LimitOrder("a2", "other", "sell", 101.0, 3.0, timestamp=2))

    snapshot = build_order_book_snapshot(book)

    assert snapshot.bids[0].price == pytest.approx(99.0)
    assert snapshot.bids[0].quantity == pytest.approx(15.0)
    assert snapshot.bids[0].order_count == 2
    assert snapshot.asks[0].price == pytest.approx(101.0)
    assert snapshot.asks[0].quantity == pytest.approx(10.0)
    assert snapshot.best_bid == pytest.approx(99.0)
    assert snapshot.best_ask == pytest.approx(101.0)
    assert snapshot.mid == pytest.approx(100.0)
    assert snapshot.spread == pytest.approx(2.0)


def test_order_book_snapshot_marks_own_orders() -> None:
    book = LimitOrderBook()
    book.add_limit_order(LimitOrder("other_bid", "other", "buy", 99.0, 10.0, timestamp=1))
    add_market_maker_quote(book, owner="mm", bid=99.0, ask=101.0, quantity=5.0, timestamp=2)

    snapshot = build_order_book_snapshot(book, own_owner="mm")

    assert snapshot.bids[0].has_own_order
    assert snapshot.asks[0].has_own_order
    assert snapshot.bids[0].quantity == pytest.approx(15.0)
    assert snapshot.bids[0].order_count == 2


def test_order_book_snapshot_respects_depth_limit() -> None:
    book = LimitOrderBook()
    for i in range(10):
        book.add_limit_order(LimitOrder(f"bid_{i}", "other", "buy", 100.0 - i, 1.0, timestamp=i))

    snapshot = build_order_book_snapshot(book, depth=3)

    assert len(snapshot.bids) == 3
    assert [level.price for level in snapshot.bids] == pytest.approx([100.0, 99.0, 98.0])


def test_order_book_snapshot_rejects_non_positive_depth() -> None:
    with pytest.raises(ValueError, match="depth"):
        build_order_book_snapshot(LimitOrderBook(), depth=0)

