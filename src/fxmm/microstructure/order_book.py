from dataclasses import dataclass, replace
from math import isfinite


@dataclass(frozen=True)
class LimitOrder:
    order_id: str
    owner: str
    side: str
    price: float
    quantity: float
    timestamp: int


@dataclass(frozen=True)
class Trade:
    resting_order_id: str
    resting_owner: str
    aggressor_side: str
    price: float
    quantity: float


class LimitOrderBook:
    def __init__(self) -> None:
        self._bids: list[LimitOrder] = []
        self._asks: list[LimitOrder] = []

    @property
    def bids(self) -> tuple[LimitOrder, ...]:
        return tuple(self._bids)

    @property
    def asks(self) -> tuple[LimitOrder, ...]:
        return tuple(self._asks)

    def add_limit_order(self, order: LimitOrder) -> None:
        validate_limit_order(order)
        if order.side == "buy":
            self._bids.append(order)
            self._bids.sort(key=lambda item: (-item.price, item.timestamp))
        else:
            self._asks.append(order)
            self._asks.sort(key=lambda item: (item.price, item.timestamp))

    def best_bid(self) -> LimitOrder | None:
        return self._bids[0] if self._bids else None

    def best_ask(self) -> LimitOrder | None:
        return self._asks[0] if self._asks else None

    def add_quote(
        self,
        owner: str,
        bid_price: float,
        ask_price: float,
        quantity: float,
        timestamp: int,
    ) -> tuple[LimitOrder, LimitOrder]:
        """Add a two-sided quote to the book."""
        bid = LimitOrder(f"{owner}_bid_{timestamp}", owner, "buy", bid_price, quantity, timestamp)
        ask = LimitOrder(f"{owner}_ask_{timestamp}", owner, "sell", ask_price, quantity, timestamp)
        self.add_limit_order(bid)
        self.add_limit_order(ask)
        return bid, ask

    def execute_market_order(self, side: str, quantity: float) -> list[Trade]:
        if side not in {"buy", "sell"}:
            raise ValueError("market order side must be 'buy' or 'sell'")
        if not isfinite(quantity):
            raise ValueError("quantity must be finite")
        if quantity <= 0:
            raise ValueError("quantity must be positive")

        book_side = self._asks if side == "buy" else self._bids
        trades: list[Trade] = []
        remaining = quantity

        while remaining > 0 and book_side:
            resting = book_side[0]
            traded_quantity = min(remaining, resting.quantity)
            trades.append(
                Trade(
                    resting_order_id=resting.order_id,
                    resting_owner=resting.owner,
                    aggressor_side=side,
                    price=resting.price,
                    quantity=traded_quantity,
                )
            )
            remaining -= traded_quantity
            new_quantity = resting.quantity - traded_quantity
            if new_quantity > 0:
                book_side[0] = replace(resting, quantity=new_quantity)
            else:
                book_side.pop(0)

        return trades


def validate_limit_order(order: LimitOrder) -> None:
    if not order.order_id:
        raise ValueError("order_id must not be empty")
    if not order.owner:
        raise ValueError("owner must not be empty")
    if order.side not in {"buy", "sell"}:
        raise ValueError("limit order side must be 'buy' or 'sell'")
    if not isfinite(order.price):
        raise ValueError("price must be finite")
    if not isfinite(order.quantity):
        raise ValueError("quantity must be finite")
    if order.price <= 0:
        raise ValueError("price must be positive")
    if order.quantity <= 0:
        raise ValueError("quantity must be positive")
    if order.timestamp < 0:
        raise ValueError("timestamp cannot be negative")
