from collections.abc import Sequence
from typing import TypedDict

from sentiment.data.loaders import TextExample
from sentiment.data.noise import TestCondition
from sentiment.metrics import Metrics, compute_metrics


class PredictionRow(TypedDict):
    """Một dòng kết quả trong predictions.csv."""

    id: str
    y_true: int
    y_pred: int
    p_negative: float
    p_neutral: float
    p_positive: float
    condition: TestCondition


def evaluate_predictions(
    expected: Sequence[TextExample],
    predictions: Sequence[PredictionRow],
    *,
    labels: Sequence[int],
    condition: TestCondition,
) -> Metrics:
    """Ghép dự đoán của điều kiện đã chọn với nhãn gốc theo ID, bất kể thứ tự dòng.
    Báo lỗi nếu ID bị thiếu, thừa hoặc trùng trước khi tính điểm."""
    if condition not in ("clean", "no_accent", "teencode", "mixed"):
        raise ValueError(f"Điều kiện không hợp lệ: {condition!r}.")
    expected_by_id = {example.id: example for example in expected}
    if len(expected_by_id) != len(expected):
        raise ValueError("expected chứa ID trùng.")
    selected = [row for row in predictions if row["condition"] == condition]
    if len(selected) != len(predictions):
        raise ValueError("predictions chứa điều kiện không khớp.")
    predicted_by_id = {row["id"]: row for row in selected}
    if len(predicted_by_id) != len(selected) or set(predicted_by_id) != set(expected_by_id):
        raise ValueError("ID dự đoán thiếu, thừa hoặc trùng so với expected.")
    return compute_metrics(
        [expected_by_id[sample_id].label_id for sample_id in expected_by_id],
        [predicted_by_id[sample_id]["y_pred"] for sample_id in expected_by_id],
        labels=labels,
    )
