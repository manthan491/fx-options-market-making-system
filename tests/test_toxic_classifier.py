import pandas as pd
import pytest

from fxmm.ml import LABEL_COLUMN, evaluate_probability_thresholds, train_toxic_fill_classifier


def sample_training_frame() -> pd.DataFrame:
    rows = []
    for i in range(40):
        toxic = i % 2
        rows.append(
            {
                "fill_side": "sell" if toxic else "buy",
                "fill_price": 101.0 if toxic else 99.0,
                "fill_quantity": 5.0,
                "fair_value_at_fill": 100.0,
                "future_fair_value": 102.0 if toxic else 100.5,
                "spread": 2.0,
                "inventory": float(i % 5 - 2),
                "volatility": 0.20 if toxic else 0.05,
                "book_imbalance": 0.50 if toxic else -0.50,
                "recent_order_flow_imbalance": 0.70 if toxic else -0.20,
                "same_side_run_length": 5 if toxic else 1,
                "recent_fair_value_volatility": 0.90 if toxic else 0.15,
                "queue_ahead": 1.0 if toxic else 7.0,
                "flow_reaching_our_quote": 8.0 if toxic else 2.0,
                "quoted_quantity": 5.0,
                "missed_quantity": 3.0 if toxic else 0.5,
                "queue_pressure": 1.0 / 9.0 if toxic else 7.0 / 9.0,
                "fill_ratio": 1.0,
                "market_order_side": "buy" if toxic else "sell",
                "market_regime": "toxic burst" if toxic else "normal",
                "quote_distance_from_fair": 1.0,
                "markout_per_unit": -1.0 if toxic else 1.5,
                "markout_pnl": -5.0 if toxic else 7.5,
                "is_toxic": toxic,
            }
        )
    return pd.DataFrame(rows)


def test_train_toxic_fill_classifier_returns_metrics() -> None:
    result = train_toxic_fill_classifier(sample_training_frame(), test_size=0.25, random_state=1)

    assert result.train_rows == 30
    assert result.test_rows == 10
    assert 0.0 <= result.accuracy <= 1.0
    assert 0.0 <= result.precision <= 1.0
    assert 0.0 <= result.recall <= 1.0
    assert 0.0 <= result.roc_auc <= 1.0
    assert 0.0 <= result.brier_score <= 1.0
    assert len(result.confusion_matrix) == 2
    assert len(result.threshold_metrics) == 5


def test_train_toxic_fill_classifier_can_predict() -> None:
    result = train_toxic_fill_classifier(sample_training_frame(), test_size=0.25, random_state=1)
    example = sample_training_frame().drop(columns=[LABEL_COLUMN]).iloc[[0]]

    prediction = result.model.predict(example)[0]

    assert prediction in {0, 1}


def test_train_toxic_fill_classifier_rejects_single_class_labels() -> None:
    frame = sample_training_frame()
    frame[LABEL_COLUMN] = 0

    with pytest.raises(ValueError, match="both toxic and benign"):
        train_toxic_fill_classifier(frame)


def test_evaluate_probability_thresholds_reports_tradeoffs() -> None:
    labels = pd.Series([0, 0, 1, 1])
    probabilities = [0.1, 0.4, 0.6, 0.9]

    low_threshold, high_threshold = evaluate_probability_thresholds(labels, probabilities, thresholds=(0.3, 0.7))

    assert low_threshold.recall >= high_threshold.recall
    assert low_threshold.predicted_toxic_rate >= high_threshold.predicted_toxic_rate
