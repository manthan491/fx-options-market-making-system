from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.ml import build_fill_dataset, generate_simulated_fill_records, train_toxic_fill_classifier
from fxmm.research import AggregateStrategyMetrics, SimulationParameters, run_strategy_comparison_sweep


def format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def print_metrics(metrics: AggregateStrategyMetrics) -> None:
    print(
        f"{metrics.name:<13} | "
        f"{metrics.paths:>5} | "
        f"{metrics.mean_final_pnl:>8.2f} | "
        f"{metrics.pnl_std:>7.2f} | "
        f"{metrics.worst_final_pnl:>9.2f} | "
        f"{metrics.best_final_pnl:>8.2f} | "
        f"{metrics.positive_pnl_rate:>8.2%} | "
        f"{metrics.mean_fill_count:>8.2f} | "
        f"{metrics.mean_quote_count:>9.2f} | "
        f"{format_optional(metrics.mean_toxic_fill_rate):>10} | "
        f"{format_optional(metrics.mean_toxic_probability):>11}"
    )


def main() -> None:
    training_data = build_fill_dataset(generate_simulated_fill_records(1_500, seed=21))
    training_result = train_toxic_fill_classifier(training_data, test_size=0.30, random_state=7)
    parameters = SimulationParameters(steps=75)

    summary = run_strategy_comparison_sweep(
        model=training_result.model,
        seeds=range(50),
        parameters=parameters,
    )

    print("Multi-Seed Strategy Robustness Report")
    print(f"paths={summary.baseline.paths}")
    print(f"steps_per_path={parameters.steps}")
    print(f"model_accuracy={training_result.accuracy:.3f}")
    print(f"model_precision={training_result.precision:.3f}")
    print(f"model_recall={training_result.recall:.3f}")
    print(f"model_roc_auc={training_result.roc_auc:.3f}")
    print(f"model_brier_score={training_result.brier_score:.3f}")
    print(
        "strategy      | paths | mean_pnl | pnl_std | worst_pnl | best_pnl | win_rate | "
        "avg_fill | avg_quote | toxic_rate | avg_toxic_p"
    )
    print("-" * 132)
    print_metrics(summary.baseline)
    print_metrics(summary.model_aware)
    print("-" * 132)
    print(f"mean_pnl_difference={summary.mean_pnl_difference:.2f}")
    print(f"model_outperformed_rate={summary.model_outperformed_rate:.2%}")


if __name__ == "__main__":
    main()
