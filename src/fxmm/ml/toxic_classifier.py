from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


NUMERIC_FEATURES = [
    "fill_quantity",
    "fair_value_at_fill",
    "spread",
    "inventory",
    "volatility",
    "book_imbalance",
    "recent_order_flow_imbalance",
    "same_side_run_length",
    "recent_fair_value_volatility",
    "queue_ahead",
    "flow_reaching_our_quote",
    "quoted_quantity",
    "missed_quantity",
    "queue_pressure",
    "fill_ratio",
    "quote_distance_from_fair",
]
CATEGORICAL_FEATURES = ["fill_side", "market_order_side", "market_regime"]
LABEL_COLUMN = "is_toxic"


@dataclass(frozen=True)
class ClassificationThresholdMetrics:
    threshold: float
    precision: float
    recall: float
    false_positive_rate: float
    predicted_toxic_rate: float


@dataclass(frozen=True)
class ToxicClassifierResult:
    model: Pipeline
    accuracy: float
    precision: float
    recall: float
    roc_auc: float
    brier_score: float
    confusion_matrix: list[list[int]]
    threshold_metrics: tuple[ClassificationThresholdMetrics, ...]
    train_rows: int
    test_rows: int


def _validate_training_frame(frame: pd.DataFrame) -> None:
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES + [LABEL_COLUMN])
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"training frame missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("training frame must not be empty")
    if frame[LABEL_COLUMN].nunique() < 2:
        raise ValueError("training frame must contain both toxic and benign labels")


def evaluate_probability_thresholds(
    labels: pd.Series,
    toxic_probabilities,
    thresholds: tuple[float, ...] = (0.2, 0.35, 0.5, 0.65, 0.8),
) -> tuple[ClassificationThresholdMetrics, ...]:
    if len(labels) == 0:
        raise ValueError("labels must not be empty")

    y_true = labels.astype(int)
    metrics: list[ClassificationThresholdMetrics] = []
    for threshold in thresholds:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("thresholds must be between 0 and 1")
        predictions = [1 if probability >= threshold else 0 for probability in toxic_probabilities]
        tn, fp, _fn, _tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
        negative_count = tn + fp
        false_positive_rate = 0.0 if negative_count == 0 else fp / negative_count
        metrics.append(
            ClassificationThresholdMetrics(
                threshold=threshold,
                precision=float(precision_score(y_true, predictions, zero_division=0)),
                recall=float(recall_score(y_true, predictions, zero_division=0)),
                false_positive_rate=float(false_positive_rate),
                predicted_toxic_rate=sum(predictions) / len(predictions),
            )
        )

    return tuple(metrics)


def train_toxic_fill_classifier(
    frame: pd.DataFrame,
    test_size: float = 0.3,
    random_state: int = 42,
) -> ToxicClassifierResult:
    """Train a first-pass logistic regression toxic-fill classifier."""
    _validate_training_frame(frame)

    features = frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    labels = frame[LABEL_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    toxic_probabilities = model.predict_proba(x_test)[:, list(model.named_steps["classifier"].classes_).index(1)]
    return ToxicClassifierResult(
        model=model,
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        roc_auc=float(roc_auc_score(y_test, toxic_probabilities)),
        brier_score=float(brier_score_loss(y_test, toxic_probabilities)),
        confusion_matrix=confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        threshold_metrics=evaluate_probability_thresholds(y_test, toxic_probabilities),
        train_rows=len(x_train),
        test_rows=len(x_test),
    )


def predict_toxic_probability(model: Pipeline, feature_row: pd.DataFrame) -> float:
    """Return probability that a single feature row is toxic."""
    required = set(NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    missing = required.difference(feature_row.columns)
    if missing:
        raise ValueError(f"feature row missing columns: {sorted(missing)}")
    if len(feature_row) != 1:
        raise ValueError("feature_row must contain exactly one row")

    probabilities = model.predict_proba(feature_row[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    class_labels = list(model.named_steps["classifier"].classes_)
    toxic_index = class_labels.index(1)
    return float(probabilities[0][toxic_index])
