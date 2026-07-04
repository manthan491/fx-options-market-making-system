from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.microstructure import run_simple_market_making_simulation
from fxmm.ml import (
    build_fill_dataset,
    generate_simulated_fill_records,
    run_model_aware_market_making_simulation,
    train_toxic_fill_classifier,
)
from fxmm.research import compare_strategy_runs


def format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main() -> None:
    training_data = build_fill_dataset(generate_simulated_fill_records(1_000, seed=21))
    training_result = train_toxic_fill_classifier(training_data, test_size=0.30, random_state=7)

    baseline = run_simple_market_making_simulation(
        steps=50,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.0,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        seed=12,
    )
    model_aware = run_model_aware_market_making_simulation(
        model=training_result.model,
        steps=50,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.12,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        seed=12,
    )
    comparison = compare_strategy_runs(baseline, model_aware)

    print("Baseline vs Model-Aware Strategy Comparison")
    print(f"model_accuracy={training_result.accuracy:.3f}")
    print("strategy      | steps | quotes | fills | toxic_rate | avg_toxic_p | final_pos | final_pnl")
    print("-" * 91)
    for metrics in (comparison.baseline, comparison.model_aware):
        print(
            f"{metrics.name:<13} | "
            f"{metrics.steps:>5} | "
            f"{metrics.quote_count:>6} | "
            f"{metrics.fill_count:>5} | "
            f"{format_optional(metrics.toxic_fill_rate):>10} | "
            f"{format_optional(metrics.average_toxic_probability):>11} | "
            f"{metrics.final_position:>9.1f} | "
            f"{metrics.final_pnl:>9.2f}"
        )
    print("-" * 91)
    print(f"pnl_difference={comparison.pnl_difference:.2f}")
    print(f"toxic_rate_difference={format_optional(comparison.toxic_rate_difference)}")


if __name__ == "__main__":
    main()

