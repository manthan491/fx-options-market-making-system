import pytest

from fxmm.ml import (
    ToxicityPolicy,
    default_toxic_probability_estimate,
    run_ml_aware_market_making_simulation,
)


def always_low_probability(volatility: float, book_imbalance: float, market_order_side: str) -> float:
    return 0.10


def always_high_probability(volatility: float, book_imbalance: float, market_order_side: str) -> float:
    return 0.95


def test_default_toxic_probability_responds_to_directional_pressure() -> None:
    low = default_toxic_probability_estimate(0.10, book_imbalance=-0.8, market_order_side="buy")
    high = default_toxic_probability_estimate(0.10, book_imbalance=0.8, market_order_side="buy")

    assert high > low


def test_ml_aware_simulation_generates_fill_dataset_when_quoting() -> None:
    run = run_ml_aware_market_making_simulation(
        steps=20,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.10,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        toxicity_probability_fn=always_low_probability,
        seed=2,
    )

    assert len(run.steps) == 20
    assert len(run.fill_records) > 0
    assert len(run.fill_dataset) == len(run.fill_records)
    assert "is_toxic" in run.fill_dataset.columns


def test_ml_aware_simulation_stops_quoting_when_probability_too_high() -> None:
    run = run_ml_aware_market_making_simulation(
        steps=5,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.10,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        toxicity_policy=ToxicityPolicy(stop_quoting_threshold=0.80),
        toxicity_probability_fn=always_high_probability,
        seed=2,
    )

    assert all(not step.quote_decision.should_quote for step in run.steps)
    assert len(run.fill_records) == 0
    assert run.fill_dataset.empty


def test_ml_aware_simulation_rejects_bad_steps() -> None:
    with pytest.raises(ValueError, match="steps"):
        run_ml_aware_market_making_simulation(
            steps=0,
            fair_value=100.0,
            base_half_spread=0.25,
            volatility=0.10,
            volatility_spread_multiplier=0.0,
            inventory_skew=0.05,
            quote_quantity=5.0,
            flow_quantity=10.0,
        )

