from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.ml import run_ml_aware_market_making_simulation


def main() -> None:
    run = run_ml_aware_market_making_simulation(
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

    print("ML-Aware Market-Making Demo")
    print("step | flow | toxic_p | decision                                   | fills | position | live_pnl")
    print("-" * 106)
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
            f"{step.market_order_side:<4} | "
            f"{step.toxic_probability:>7.3f} | "
            f"{step.quote_decision.reason:<42} | "
            f"{fills:<18} | "
            f"{position:>8.1f} | "
            f"{pnl:>8.2f}"
        )

    print("-" * 106)
    print(f"fill_dataset_rows={len(run.fill_dataset)}")
    if not run.fill_dataset.empty:
        print(f"toxic_rate={run.fill_dataset['is_toxic'].mean():.3f}")
    print(f"final_position={run.final_state.position:.1f}")
    print(f"final_live_pnl={run.final_pnl:.2f}")


if __name__ == "__main__":
    main()

