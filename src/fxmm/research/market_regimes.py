from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class MarketRegime:
    name: str
    volatility: float
    base_toxic_probability: float
    shock_probability: float
    benign_move_min: float
    benign_move_max: float
    toxic_move_min: float
    toxic_move_max: float
    shock_multiplier: float = 1.0
    side_persistence: float = 0.50


@dataclass(frozen=True)
class MarketPathStep:
    step: int
    fair_value: float
    future_fair_value: float
    market_order_side: str
    book_imbalance: float
    is_toxic_event: bool
    is_shock_event: bool


NORMAL_REGIME = MarketRegime(
    name="normal",
    volatility=0.08,
    base_toxic_probability=0.18,
    shock_probability=0.00,
    benign_move_min=0.05,
    benign_move_max=0.35,
    toxic_move_min=0.45,
    toxic_move_max=0.90,
)

HIGH_VOL_REGIME = MarketRegime(
    name="high_vol",
    volatility=0.22,
    base_toxic_probability=0.28,
    shock_probability=0.02,
    benign_move_min=0.15,
    benign_move_max=0.75,
    toxic_move_min=0.90,
    toxic_move_max=1.80,
)

TOXIC_FLOW_REGIME = MarketRegime(
    name="toxic_flow",
    volatility=0.18,
    base_toxic_probability=0.55,
    shock_probability=0.02,
    benign_move_min=0.10,
    benign_move_max=0.55,
    toxic_move_min=1.00,
    toxic_move_max=2.25,
    side_persistence=0.82,
)

EVENT_SHOCK_REGIME = MarketRegime(
    name="event_shock",
    volatility=0.30,
    base_toxic_probability=0.35,
    shock_probability=0.12,
    benign_move_min=0.15,
    benign_move_max=0.70,
    toxic_move_min=1.10,
    toxic_move_max=2.40,
    shock_multiplier=2.5,
    side_persistence=0.68,
)

DEFAULT_REGIMES = (
    NORMAL_REGIME,
    HIGH_VOL_REGIME,
    TOXIC_FLOW_REGIME,
    EVENT_SHOCK_REGIME,
)


def generate_market_path(
    regime: MarketRegime,
    steps: int,
    initial_fair_value: float = 100.0,
    seed: int = 7,
) -> tuple[MarketPathStep, ...]:
    if steps <= 0:
        raise ValueError("steps must be positive")
    if initial_fair_value <= 0:
        raise ValueError("initial_fair_value must be positive")
    if not 0.0 <= regime.base_toxic_probability <= 1.0:
        raise ValueError("base_toxic_probability must be between 0 and 1")
    if not 0.0 <= regime.shock_probability <= 1.0:
        raise ValueError("shock_probability must be between 0 and 1")
    if not 0.0 <= regime.side_persistence <= 1.0:
        raise ValueError("side_persistence must be between 0 and 1")

    rng = Random(seed)
    fair_value = initial_fair_value
    path: list[MarketPathStep] = []

    for step in range(steps):
        previous_side = path[-1].market_order_side if path else None
        if previous_side is not None and rng.random() < regime.side_persistence:
            market_order_side = previous_side
        else:
            market_order_side = "buy" if rng.random() < 0.5 else "sell"
        book_imbalance = rng.uniform(-1.0, 1.0)
        directional_pressure = book_imbalance if market_order_side == "buy" else -book_imbalance
        toxic_probability = regime.base_toxic_probability + 0.25 * max(directional_pressure, 0.0)
        toxic_probability = min(0.95, max(0.01, toxic_probability))

        is_toxic_event = rng.random() < toxic_probability
        is_shock_event = rng.random() < regime.shock_probability
        if is_toxic_event:
            move_size = rng.uniform(regime.toxic_move_min, regime.toxic_move_max)
            direction = 1.0 if market_order_side == "buy" else -1.0
        else:
            move_size = rng.uniform(regime.benign_move_min, regime.benign_move_max)
            direction = -1.0 if market_order_side == "buy" else 1.0

        if is_shock_event:
            move_size *= regime.shock_multiplier

        future_fair_value = max(0.01, fair_value + direction * move_size)
        path.append(
            MarketPathStep(
                step=step,
                fair_value=fair_value,
                future_fair_value=future_fair_value,
                market_order_side=market_order_side,
                book_imbalance=book_imbalance,
                is_toxic_event=is_toxic_event,
                is_shock_event=is_shock_event,
            )
        )
        fair_value = future_fair_value

    return tuple(path)
