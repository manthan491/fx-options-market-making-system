from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.ml import ToxicityPolicy, build_fill_dataset, generate_simulated_fill_records, train_toxic_fill_classifier
from fxmm.research import DEFAULT_REGIMES, SimulationParameters, run_regime_comparison_sweep


def format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main() -> None:
    training_data = build_fill_dataset(generate_simulated_fill_records(1_500, seed=21))
    training_result = train_toxic_fill_classifier(training_data, test_size=0.30, random_state=7)
    parameters = SimulationParameters(steps=75)
    policy = ToxicityPolicy(
        widen_threshold=0.20,
        reduce_size_threshold=0.35,
        stop_quoting_threshold=0.50,
        max_spread_multiplier=3.0,
        min_size_multiplier=0.25,
    )

    print("Market-Regime Robustness Report")
    print(f"paths_per_regime=40")
    print(f"steps_per_path={parameters.steps}")
    print(f"model_accuracy={training_result.accuracy:.3f}")
    print(f"model_precision={training_result.precision:.3f}")
    print(f"model_recall={training_result.recall:.3f}")
    print(f"model_roc_auc={training_result.roc_auc:.3f}")
    print(f"model_brier_score={training_result.brier_score:.3f}")
    print("threshold diagnostics:")
    for metrics in training_result.threshold_metrics:
        print(
            f"  threshold={metrics.threshold:.2f} "
            f"precision={metrics.precision:.3f} "
            f"recall={metrics.recall:.3f} "
            f"false_positive_rate={metrics.false_positive_rate:.3f} "
            f"predicted_toxic_rate={metrics.predicted_toxic_rate:.3f}"
        )
    print(
        "regime      | baseline_pnl | model_pnl | pnl_diff | outperform | "
        "base_toxic | model_toxic | model_avg_p | model_quotes"
    )
    print("-" * 116)

    for regime in DEFAULT_REGIMES:
        result = run_regime_comparison_sweep(
            model=training_result.model,
            regime=regime,
            seeds=range(40),
            parameters=parameters,
            toxicity_policy=policy,
        )
        baseline = result.summary.baseline
        model_aware = result.summary.model_aware
        print(
            f"{regime.name:<11} | "
            f"{baseline.mean_final_pnl:>12.2f} | "
            f"{model_aware.mean_final_pnl:>9.2f} | "
            f"{result.summary.mean_pnl_difference:>8.2f} | "
            f"{result.summary.model_outperformed_rate:>10.2%} | "
            f"{format_optional(baseline.mean_toxic_fill_rate):>10} | "
            f"{format_optional(model_aware.mean_toxic_fill_rate):>11} | "
            f"{format_optional(model_aware.mean_toxic_probability):>11} | "
            f"{model_aware.mean_quote_count:>12.2f}"
        )


if __name__ == "__main__":
    main()
