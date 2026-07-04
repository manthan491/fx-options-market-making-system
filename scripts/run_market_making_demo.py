from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.microstructure import run_simple_market_making_simulation


def main() -> None:
    run = run_simple_market_making_simulation(
        steps=10,
        fair_value=100.0,
        base_half_spread=0.25,
        volatility=0.0,
        volatility_spread_multiplier=0.0,
        inventory_skew=0.05,
        quote_quantity=5.0,
        flow_quantity=10.0,
        seed=3,
    )

    print("FX Options Market-Making Demo")
    print("step | flow | own_fills | position | cash    | live_pnl | best_bid | best_ask | spread")
    print("-" * 91)
    for step in run.steps:
        result = step.book_result
        snapshot = step.depth_snapshot
        own_fills = ",".join(f"{fill.side}@{fill.price:.2f}x{fill.quantity:.0f}" for fill in result.own_fills)
        if not own_fills:
            own_fills = "-"

        print(
            f"{step.step:>4} | "
            f"{step.market_order_side:<4} | "
            f"{own_fills:<15} | "
            f"{result.state.position:>8.0f} | "
            f"{result.state.cash:>7.2f} | "
            f"{result.pnl.mark_to_market_pnl:>8.2f} | "
            f"{snapshot.best_bid:>8.2f} | "
            f"{snapshot.best_ask:>8.2f} | "
            f"{snapshot.spread:>6.2f}"
        )

    print("-" * 91)
    print(f"final_position={run.final_state.position:.0f}")
    print(f"final_cash={run.final_state.cash:.2f}")
    print(f"final_live_pnl={run.final_pnl:.2f}")


if __name__ == "__main__":
    main()

