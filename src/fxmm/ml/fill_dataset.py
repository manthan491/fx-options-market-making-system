from dataclasses import dataclass
from math import isfinite

import pandas as pd

from fxmm.market_making import Fill, markout_fill


@dataclass(frozen=True)
class FillFeatureRecord:
    fill: Fill
    fair_value_at_fill: float
    future_fair_value: float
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


def _require_finite(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


def _validate_record(record: FillFeatureRecord) -> None:
    numeric_fields = {
        "fair_value_at_fill": record.fair_value_at_fill,
        "future_fair_value": record.future_fair_value,
        "spread": record.spread,
        "inventory": record.inventory,
        "volatility": record.volatility,
        "book_imbalance": record.book_imbalance,
        "recent_order_flow_imbalance": record.recent_order_flow_imbalance,
        "same_side_run_length": record.same_side_run_length,
        "recent_fair_value_volatility": record.recent_fair_value_volatility,
        "queue_ahead": record.queue_ahead,
        "flow_reaching_our_quote": record.fill.quantity if record.flow_reaching_our_quote is None else record.flow_reaching_our_quote,
        "quoted_quantity": record.fill.quantity if record.quoted_quantity is None else record.quoted_quantity,
        "missed_quantity": record.missed_quantity,
    }
    for name, value in numeric_fields.items():
        _require_finite(name, value)

    if record.fair_value_at_fill <= 0:
        raise ValueError("fair_value_at_fill must be positive")
    if record.future_fair_value <= 0:
        raise ValueError("future_fair_value must be positive")
    if record.spread < 0:
        raise ValueError("spread cannot be negative")
    if record.volatility < 0:
        raise ValueError("volatility cannot be negative")
    if not -1.0 <= record.book_imbalance <= 1.0:
        raise ValueError("book_imbalance must be between -1 and 1")
    if not -1.0 <= record.recent_order_flow_imbalance <= 1.0:
        raise ValueError("recent_order_flow_imbalance must be between -1 and 1")
    if record.same_side_run_length < 0:
        raise ValueError("same_side_run_length cannot be negative")
    if record.recent_fair_value_volatility < 0:
        raise ValueError("recent_fair_value_volatility cannot be negative")
    if record.queue_ahead < 0:
        raise ValueError("queue_ahead cannot be negative")
    if record.flow_reaching_our_quote is not None and record.flow_reaching_our_quote < 0:
        raise ValueError("flow_reaching_our_quote cannot be negative")
    if record.quoted_quantity is not None and record.quoted_quantity < 0:
        raise ValueError("quoted_quantity cannot be negative")
    if record.missed_quantity < 0:
        raise ValueError("missed_quantity cannot be negative")
    if record.market_order_side not in {"buy", "sell"}:
        raise ValueError("market_order_side must be 'buy' or 'sell'")
    if not record.market_regime:
        raise ValueError("market_regime must not be empty")


def build_fill_dataset(records: tuple[FillFeatureRecord, ...], toxicity_threshold: float = 0.0) -> pd.DataFrame:
    """Build a supervised-learning dataset for toxic-fill classification."""
    rows: list[dict[str, float | int | str | bool]] = []
    for record in records:
        _validate_record(record)
        markout = markout_fill(record.fill, record.future_fair_value, toxicity_threshold)
        quote_distance_from_fair = abs(record.fill.price - record.fair_value_at_fill)
        flow_reaching_our_quote = record.fill.quantity if record.flow_reaching_our_quote is None else record.flow_reaching_our_quote
        quoted_quantity = record.fill.quantity if record.quoted_quantity is None else record.quoted_quantity
        queue_pressure = 0.0 if flow_reaching_our_quote <= 0 else record.queue_ahead / (record.queue_ahead + flow_reaching_our_quote)
        fill_ratio = 0.0 if quoted_quantity <= 0 else record.fill.quantity / quoted_quantity

        rows.append(
            {
                "fill_side": record.fill.side,
                "fill_price": record.fill.price,
                "fill_quantity": record.fill.quantity,
                "fair_value_at_fill": record.fair_value_at_fill,
                "future_fair_value": record.future_fair_value,
                "spread": record.spread,
                "inventory": record.inventory,
                "volatility": record.volatility,
                "book_imbalance": record.book_imbalance,
                "recent_order_flow_imbalance": record.recent_order_flow_imbalance,
                "same_side_run_length": record.same_side_run_length,
                "recent_fair_value_volatility": record.recent_fair_value_volatility,
                "queue_ahead": record.queue_ahead,
                "flow_reaching_our_quote": flow_reaching_our_quote,
                "quoted_quantity": quoted_quantity,
                "missed_quantity": record.missed_quantity,
                "queue_pressure": queue_pressure,
                "fill_ratio": fill_ratio,
                "market_order_side": record.market_order_side,
                "market_regime": record.market_regime,
                "quote_distance_from_fair": quote_distance_from_fair,
                "markout_per_unit": markout.markout_per_unit,
                "markout_pnl": markout.markout_pnl,
                "is_toxic": int(markout.is_toxic),
            }
        )

    return pd.DataFrame(rows)
