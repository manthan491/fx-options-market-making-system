import pandas as pd
import pytest

from fxmm.ml import predict_toxic_probability, train_toxic_fill_classifier
from tests.test_toxic_classifier import sample_training_frame


def test_predict_toxic_probability_returns_probability() -> None:
    frame = sample_training_frame()
    result = train_toxic_fill_classifier(frame, test_size=0.25, random_state=1)
    feature_row = frame.drop(columns=["is_toxic"]).iloc[[0]]

    probability = predict_toxic_probability(result.model, feature_row)

    assert 0.0 <= probability <= 1.0


def test_predict_toxic_probability_rejects_missing_feature() -> None:
    frame = sample_training_frame()
    result = train_toxic_fill_classifier(frame, test_size=0.25, random_state=1)
    feature_row = frame.drop(columns=["is_toxic", "spread"]).iloc[[0]]

    with pytest.raises(ValueError, match="spread"):
        predict_toxic_probability(result.model, feature_row)


def test_predict_toxic_probability_rejects_multiple_rows() -> None:
    frame = sample_training_frame()
    result = train_toxic_fill_classifier(frame, test_size=0.25, random_state=1)
    feature_rows = frame.drop(columns=["is_toxic"]).iloc[:2]

    with pytest.raises(ValueError, match="exactly one row"):
        predict_toxic_probability(result.model, feature_rows)

