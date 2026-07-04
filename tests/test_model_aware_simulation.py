import pytest

from fxmm.ml import (
    QuoteFeatureContext,
    ToxicityPolicy,
    build_fill_dataset,
    build_quote_feature_row,
    generate_simulated_fill_records,
    run_model_aware_market_making_simulation,
    train_toxic_fill_classifier,
)


class FixedProbabilityModel:
    def __init__(self, probabilities: list[float]):
        self.probabilities = iter(probabilities)
        classifier = type("Classifier", (), {"classes_": [0, 1]})()
        self.named_steps = {"classifier": classifier}

    def predict_proba(self, _features):
        toxic_probability = next(self.probabilities)
        return [[1.0 - toxic_probability, toxic_probability]]


def trained_model():
    dataset = build_fill_dataset(generate_simulated_fill_records(400, seed=21))
    return train_toxic_fill_classifier(dataset, test_size=0.25, random_state=3).model


def test_build_quote_feature_row_matches_classifier_features() -> None:
    row = build_quote_feature_row(
        QuoteFeatureContext(
            fill_side="sell",
            expected_fill_price=101.0,
            expected_fill_quantity=5.0,
            fair_value_at_fill=100.0,
            spread=2.0,
            inventory=0.0,
            volatility=0.10,
            book_imbalance=0.25,
            market_order_side="buy",
        )
    )

    assert len(row) == 1
    assert row.loc[0, "quote_distance_from_fair"] == pytest.approx(1.0)
    assert row.loc[0, "fill_side"] == "sell"
    assert row.loc[0, "recent_order_flow_imbalance"] == pytest.approx(0.0)
    assert row.loc[0, "same_side_run_length"] == 0
    assert row.loc[0, "recent_fair_value_volatility"] == pytest.approx(0.0)


def test_model_aware_simulation_uses_trained_model_probabilities() -> None:
    run = run_model_aware_market_making_simulation(
        model=trained_model(),
        steps=10,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.12,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        seed=8,
    )

    assert len(run.steps) == 10
    assert all(0.0 <= step.toxic_probability <= 1.0 for step in run.steps)
    assert all(len(step.feature_row) == 1 for step in run.steps)
    assert len(run.fill_dataset) == len(run.fill_records)


def test_model_aware_simulation_rejects_bad_steps() -> None:
    with pytest.raises(ValueError, match="steps"):
        run_model_aware_market_making_simulation(
            model=trained_model(),
            steps=0,
            fair_value=100.0,
            base_half_spread=0.25,
            volatility=0.12,
            volatility_spread_multiplier=0.0,
            inventory_skew=0.05,
            quote_quantity=5.0,
            flow_quantity=10.0,
        )


def test_model_aware_final_pnl_survives_last_step_stop_quoting() -> None:
    run = run_model_aware_market_making_simulation(
        model=FixedProbabilityModel([0.10, 0.95]),
        steps=2,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.12,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        toxicity_policy=ToxicityPolicy(stop_quoting_threshold=0.80),
        seed=8,
    )

    assert run.steps[-1].book_result is None
    assert run.final_state.position != 0.0
    assert run.final_pnl != 0.0
