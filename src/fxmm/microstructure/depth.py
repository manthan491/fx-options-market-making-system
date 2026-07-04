from dataclasses import dataclass

from fxmm.microstructure.order_book import LimitOrderBook


@dataclass(frozen=True)
class DepthLevel:
    price: float
    quantity: float
    order_count: int
    has_own_order: bool


@dataclass(frozen=True)
class OrderBookSnapshot:
    bids: tuple[DepthLevel, ...]
    asks: tuple[DepthLevel, ...]
    best_bid: float | None
    best_ask: float | None
    mid: float | None
    spread: float | None


def _aggregate_side(orders, own_owner: str | None, reverse: bool) -> tuple[DepthLevel, ...]:
    levels: dict[float, dict[str, float | int | bool]] = {}
    for order in orders:
        if order.price not in levels:
            levels[order.price] = {"quantity": 0.0, "order_count": 0, "has_own_order": False}
        levels[order.price]["quantity"] = float(levels[order.price]["quantity"]) + order.quantity
        levels[order.price]["order_count"] = int(levels[order.price]["order_count"]) + 1
        if own_owner is not None and order.owner == own_owner:
            levels[order.price]["has_own_order"] = True

    return tuple(
        DepthLevel(
            price=price,
            quantity=float(values["quantity"]),
            order_count=int(values["order_count"]),
            has_own_order=bool(values["has_own_order"]),
        )
        for price, values in sorted(levels.items(), key=lambda item: item[0], reverse=reverse)
    )


def build_order_book_snapshot(
    book: LimitOrderBook,
    own_owner: str | None = None,
    depth: int = 5,
) -> OrderBookSnapshot:
    """Build a dashboard-ready order book depth snapshot."""
    if depth <= 0:
        raise ValueError("depth must be positive")

    bids = _aggregate_side(book.bids, own_owner, reverse=True)[:depth]
    asks = _aggregate_side(book.asks, own_owner, reverse=False)[:depth]

    best_bid = bids[0].price if bids else None
    best_ask = asks[0].price if asks else None
    mid = (best_bid + best_ask) / 2.0 if best_bid is not None and best_ask is not None else None
    spread = best_ask - best_bid if best_bid is not None and best_ask is not None else None

    return OrderBookSnapshot(
        bids=bids,
        asks=asks,
        best_bid=best_bid,
        best_ask=best_ask,
        mid=mid,
        spread=spread,
    )

