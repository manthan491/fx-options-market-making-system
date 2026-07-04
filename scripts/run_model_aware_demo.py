from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.ml import (
    build_fill_dataset,
    generate_simulated_fill_records,
    run_model_aware_market_making_simulation,
    train_toxic_fill_classifier,
)


def main() -> None:
    training_data = build_fill_dataset(generate_simulated_fill_records(1_000, seed=21))
    training_result = train_toxic_fill_classifier(training_data, test_size=0.30, random_state=7)
    run = run_model_aware_market_making_simulation(
        model=training_result.model,
        steps=12,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.12,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        seed=9,
    )

    print("Trained-Model Market-Making Demo")
    print(f"training_accuracy={training_result.accuracy:.3f}")
    print(f"training_precision={training_result.precision:.3f}")
    print(f"training_recall={training_result.recall:.3f}")
    print()
    print("step | toxic_p | decision                                   | fills | position | live_pnl")
    print("-" * 98)
    for step in run.steps:
        if step.book_result is None:
            fills = "-"
            position = run.final_state.position
            pnl = run.final_pnl
        else:
            fills = ",".join(f"{fill.side}@{fill.price:.2f}x{fill.quantity:.1f}" for fill in step.book_result.own_fills)
            fills = fills or "-"
            position = step.book_result.state.position
            pnl = step.book_result.pnl.mark_to_market_pnl

        print(
            f"{step.step:>4} | "
            f"{step.toxic_probability:>7.3f} | "
            f"{step.quote_decision.reason:<42} | "
            f"{fills:<18} | "
            f"{position:>8.1f} | "
            f"{pnl:>8.2f}"
        )

    print("-" * 98)
    print(f"fill_dataset_rows={len(run.fill_dataset)}")
    if not run.fill_dataset.empty:
        print(f"toxic_rate={run.fill_dataset['is_toxic'].mean():.3f}")
    print(f"final_position={run.final_state.position:.1f}")
    print(f"final_live_pnl={run.final_pnl:.2f}")


if __name__ == "__main__":
    main()

