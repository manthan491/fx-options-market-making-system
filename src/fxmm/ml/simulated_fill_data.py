from random import Random

from fxmm.market_making import Fill
from fxmm.ml.fill_dataset import FillFeatureRecord


def _clamp(value: float, lower: float, upper: float) -> float:
    return min(upper, max(lower, value))


def generate_simulated_fill_records(
    n_records: int,
    seed: int = 11,
    fair_value: float = 100.0,
    toxic_rate: float = 0.45,
    ambiguity_rate: float = 0.18,
    feature_noise: float = 0.08,
) -> tuple[FillFeatureRecord, ...]:
    """Generate simulated fills with learnable but imperfect toxic-flow patterns."""
    if n_records <= 0:
        raise ValueError("n_records must be positive")
    if fair_value <= 0:
        raise ValueError("fair_value must be positive")
    if not 0.0 <= toxic_rate <= 1.0:
        raise ValueError("toxic_rate must be between 0 and 1")
    if not 0.0 <= ambiguity_rate <= 1.0:
        raise ValueError("ambiguity_rate must be between 0 and 1")
    if feature_noise < 0:
        raise ValueError("feature_noise cannot be negative")

    rng = Random(seed)
    records: list[FillFeatureRecord] = []

    for _ in range(n_records):
        fill_side = "sell" if rng.random() < 0.5 else "buy"
        market_order_side = "buy" if fill_side == "sell" else "sell"
        is_toxic = rng.random() < toxic_rate
        feature_looks_toxic = not is_toxic if rng.random() < ambiguity_rate else is_toxic
        flow_direction = 1.0 if market_order_side == "buy" else -1.0

        if fill_side == "sell":
            fill_price = fair_value + rng.uniform(0.35, 1.65)
            future_fair_value = fair_value + rng.uniform(1.6, 3.0) if is_toxic else fair_value - rng.uniform(0.1, 1.0)
            book_imbalance = (
                rng.uniform(0.10, 0.95) if feature_looks_toxic else rng.uniform(-0.60, 0.55)
            )
        else:
            fill_price = fair_value - rng.uniform(0.35, 1.65)
            future_fair_value = fair_value - rng.uniform(1.6, 3.0) if is_toxic else fair_value + rng.uniform(0.1, 1.0)
            book_imbalance = (
                rng.uniform(-0.95, -0.10) if feature_looks_toxic else rng.uniform(-0.55, 0.60)
            )

        volatility = rng.uniform(0.12, 0.35) if feature_looks_toxic else rng.uniform(0.03, 0.22)
        spread = rng.uniform(1.0, 3.5) if feature_looks_toxic else rng.uniform(0.5, 2.4)
        volatility = max(0.0, volatility + rng.gauss(0.0, feature_noise))
        spread = max(0.0, spread + rng.gauss(0.0, feature_noise * 3.0))
        book_imbalance = _clamp(book_imbalance + rng.gauss(0.0, feature_noise * 2.0), -1.0, 1.0)
        recent_order_flow_imbalance = (
            flow_direction * rng.uniform(0.35, 1.0) if feature_looks_toxic else rng.uniform(-0.45, 0.45)
        )
        recent_order_flow_imbalance = _clamp(
            recent_order_flow_imbalance + rng.gauss(0.0, feature_noise * 2.0),
            -1.0,
            1.0,
        )
        same_side_run_length = rng.randint(3, 9) if feature_looks_toxic else rng.randint(0, 4)
        recent_fair_value_volatility = (
            rng.uniform(0.55, 1.60) if feature_looks_toxic else rng.uniform(0.05, 0.75)
        )
        recent_fair_value_volatility = max(
            0.0,
            recent_fair_value_volatility + rng.gauss(0.0, feature_noise * 4.0),
        )
        inventory = rng.uniform(-20.0, 20.0)
        quantity = rng.choice([1.0, 2.0, 5.0, 10.0])
        quoted_quantity = quantity + rng.choice([0.0, 1.0, 2.0, 5.0])
        queue_ahead = rng.uniform(0.0, 3.0) if feature_looks_toxic else rng.uniform(1.0, 12.0)
        flow_reaching_our_quote = quantity + (rng.uniform(0.0, 4.0) if feature_looks_toxic else rng.uniform(0.0, 1.5))
        missed_quantity = rng.uniform(0.0, 5.0) if feature_looks_toxic else rng.uniform(0.0, 1.0)
        market_regime = (
            rng.choice(["toxic burst", "volatile"])
            if feature_looks_toxic
            else rng.choice(["normal", "liquidity drought", "volatile"])
        )

        records.append(
            FillFeatureRecord(
                fill=Fill(side=fill_side, price=fill_price, quantity=quantity),
                fair_value_at_fill=fair_value,
                future_fair_value=future_fair_value,
                spread=spread,
                inventory=inventory,
                volatility=volatility,
                book_imbalance=book_imbalance,
                market_order_side=market_order_side,
                recent_order_flow_imbalance=recent_order_flow_imbalance,
                same_side_run_length=same_side_run_length,
                recent_fair_value_volatility=recent_fair_value_volatility,
                queue_ahead=queue_ahead,
                flow_reaching_our_quote=flow_reaching_our_quote,
                quoted_quantity=quoted_quantity,
                missed_quantity=missed_quantity,
                market_regime=market_regime,
            )
        )

    return tuple(records)
