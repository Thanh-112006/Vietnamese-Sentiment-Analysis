import pytest

from sentiment.evaluate import evaluate_predictions
from sentiment.metrics import compute_metrics
from sentiment.data.loaders import TextExample


def test_compute_metrics_returns_macro_f1_accuracy_and_matrix():
    metrics = compute_metrics([0, 1, 2], [0, 2, 2], labels=[0, 1, 2])
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["confusion_matrix"] == [[1, 0, 0], [0, 0, 1], [0, 0, 1]]
    assert metrics["macro_f1"] == pytest.approx((1 + 0 + 2 / 3) / 3)


def test_evaluate_predictions_matches_by_id_not_row_order():
    expected = [TextExample("test_1", "a", 0), TextExample("test_2", "b", 2)]
    predictions = [
        {"id": "test_2", "y_true": 2, "y_pred": 2, "p_negative": 0.1, "p_neutral": 0.1, "p_positive": 0.8, "condition": "clean"},
        {"id": "test_1", "y_true": 0, "y_pred": 0, "p_negative": 0.8, "p_neutral": 0.1, "p_positive": 0.1, "condition": "clean"},
    ]
    metrics = evaluate_predictions(expected, predictions, labels=[0, 1, 2], condition="clean")
    assert metrics["accuracy"] == 1.0


def test_evaluate_predictions_rejects_missing_id():
    expected = [TextExample("test_1", "a", 0)]
    with pytest.raises(ValueError, match="ID dự đoán"):
        evaluate_predictions(expected, [], labels=[0, 1, 2], condition="clean")