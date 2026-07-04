from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.ml import build_fill_dataset, generate_simulated_fill_records, train_toxic_fill_classifier


def main() -> None:
    records = generate_simulated_fill_records(1_000, seed=21)
    dataset = build_fill_dataset(records)
    result = train_toxic_fill_classifier(dataset, test_size=0.30, random_state=7)

    print("Toxic Fill Classifier Demo")
    print(f"rows={len(dataset)}")
    print(f"train_rows={result.train_rows}")
    print(f"test_rows={result.test_rows}")
    print(f"accuracy={result.accuracy:.3f}")
    print(f"precision={result.precision:.3f}")
    print(f"recall={result.recall:.3f}")
    print(f"roc_auc={result.roc_auc:.3f}")
    print(f"brier_score={result.brier_score:.3f}")
    print(f"confusion_matrix={result.confusion_matrix}")
    print("threshold | precision | recall | false_positive_rate | predicted_toxic_rate")
    for metrics in result.threshold_metrics:
        print(
            f"{metrics.threshold:>9.2f} | "
            f"{metrics.precision:>9.3f} | "
            f"{metrics.recall:>6.3f} | "
            f"{metrics.false_positive_rate:>19.3f} | "
            f"{metrics.predicted_toxic_rate:>20.3f}"
        )


if __name__ == "__main__":
    main()
