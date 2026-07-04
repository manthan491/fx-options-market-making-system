from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.ml import (
    build_fill_dataset,
    generate_simulated_fill_records,
    predict_toxic_probability,
    quote_decision_from_toxic_probability,
    train_toxic_fill_classifier,
)


def main() -> None:
    records = generate_simulated_fill_records(1_000, seed=21)
    dataset = build_fill_dataset(records)
    training_result = train_toxic_fill_classifier(dataset, test_size=0.30, random_state=7)

    print("Trained Toxic Probability Demo")
    print(f"accuracy={training_result.accuracy:.3f}")
    print(f"precision={training_result.precision:.3f}")
    print(f"recall={training_result.recall:.3f}")
    print()
    print("row | true_label | toxic_probability | quote_decision")
    print("-" * 65)

    examples = dataset.sample(5, random_state=3)
    for row_number, (_, row) in enumerate(examples.iterrows(), start=1):
        feature_row = row.to_frame().T.drop(columns=["is_toxic"])
        probability = predict_toxic_probability(training_result.model, feature_row)
        decision = quote_decision_from_toxic_probability(probability)
        print(f"{row_number:>3} | {int(row['is_toxic']):>10} | {probability:>17.3f} | {decision.reason}")


if __name__ == "__main__":
    main()

