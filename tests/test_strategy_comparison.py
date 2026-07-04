from fxmm.microstructure import run_simple_market_making_simulation
from fxmm.ml import (
    build_fill_dataset,
    generate_simulated_fill_records,
    run_model_aware_market_making_simulation,
    train_toxic_fill_classifier,
)
from fxmm.research import compare_strategy_runs, summarize_baseline_run, summarize_model_aware_run
from fxmm.research import aggregate_strategy_metrics, run_strategy_comparison_sweep
from fxmm.research import (
    NORMAL_REGIME,
    SimulationParameters,
    compare_strategies_on_market_path,
    generate_market_path,
    run_regime_comparison_sweep,
)


def model_aware_run():
    dataset = build_fill_dataset(generate_simulated_fill_records(300, seed=21))
    model = train_toxic_fill_classifier(dataset, test_size=0.25, random_state=3).model
    return run_model_aware_market_making_simulation(
        model=model,
        steps=8,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.12,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        seed=8,
    )


def test_summarize_baseline_run() -> None:
    run = run_simple_market_making_simulation(
        steps=5,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.0,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        seed=1,
    )

    metrics = summarize_baseline_run(run)

    assert metrics.steps == 5
    assert metrics.quote_count == 5
    assert metrics.fill_count >= 0
    assert metrics.toxic_fill_rate is None


def test_summarize_model_aware_run() -> None:
    metrics = summarize_model_aware_run(model_aware_run())

    assert metrics.steps == 8
    assert 0 <= metrics.quote_count <= 8
    assert metrics.fill_count >= 0
    assert metrics.average_toxic_probability is not None


def test_compare_strategy_runs() -> None:
    baseline = run_simple_market_making_simulation(
        steps=8,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.0,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        seed=8,
    )
    comparison = compare_strategy_runs(baseline, model_aware_run())

    assert comparison.baseline.name == "baseline"
    assert comparison.model_aware.name == "model_aware"
    assert comparison.pnl_difference == comparison.model_aware.final_pnl - comparison.baseline.final_pnl


def test_aggregate_strategy_metrics_rejects_empty_list() -> None:
    import pytest

    with pytest.raises(ValueError, match="metrics"):
        aggregate_strategy_metrics([], "empty")


def test_run_strategy_comparison_sweep() -> None:
    dataset = build_fill_dataset(generate_simulated_fill_records(300, seed=21))
    model = train_toxic_fill_classifier(dataset, test_size=0.25, random_state=3).model

    summary = run_strategy_comparison_sweep(model=model, seeds=range(3))

    assert len(summary.path_comparisons) == 3
    assert summary.baseline.paths == 3
    assert summary.model_aware.paths == 3
    assert 0.0 <= summary.model_outperformed_rate <= 1.0


def test_compare_strategies_on_market_path_uses_same_number_of_steps() -> None:
    dataset = build_fill_dataset(generate_simulated_fill_records(300, seed=21))
    model = train_toxic_fill_classifier(dataset, test_size=0.25, random_state=3).model
    path = generate_market_path(NORMAL_REGIME, steps=7, seed=2)

    comparison = compare_strategies_on_market_path(
        model=model,
        path=path,
        parameters=SimulationParameters(steps=7),
    )

    assert comparison.baseline.steps == 7
    assert comparison.model_aware.steps == 7
    assert comparison.baseline.toxic_fill_rate is not None
    assert comparison.model_aware.average_toxic_probability is not None


def test_run_regime_comparison_sweep() -> None:
    dataset = build_fill_dataset(generate_simulated_fill_records(300, seed=21))
    model = train_toxic_fill_classifier(dataset, test_size=0.25, random_state=3).model

    regime_summary = run_regime_comparison_sweep(
        model=model,
        regime=NORMAL_REGIME,
        seeds=range(3),
        parameters=SimulationParameters(steps=6),
    )

    assert regime_summary.regime.name == "normal"
    assert regime_summary.summary.baseline.paths == 3
    assert regime_summary.summary.model_aware.paths == 3
