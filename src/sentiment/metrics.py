from collections.abc import Sequence
from typing import TypedDict


class ClassMetrics(TypedDict):
    precision: float
    recall: float
    f1: float
    support: int


class Metrics(TypedDict):
    macro_f1: float
    accuracy: float
    confusion_matrix: list[list[int]]
    per_class: dict[int, ClassMetrics]


def compute_metrics(expected: Sequence[int], predicted: Sequence[int], *, labels: Sequence[int]) -> Metrics:
    """Tính điểm tổng hợp và từng lớp, với hàng là nhãn thật và cột là nhãn dự đoán."""
    if len(expected) != len(predicted):
        raise ValueError("expected và predicted phải cùng độ dài.")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("labels phải là dãy không rỗng và không trùng.")
    label_set = set(labels)
    if any(value not in label_set for value in [*expected, *predicted]):
        raise ValueError("expected/predicted chứa nhãn không có trong labels.")

    matrix = [[0 for _ in labels] for _ in labels]
    positions = {label: index for index, label in enumerate(labels)}
    for actual, guess in zip(expected, predicted, strict=True):
        matrix[positions[actual]][positions[guess]] += 1

    per_class: dict[int, ClassMetrics] = {}
    for index, label in enumerate(labels):
        true_positive = matrix[index][index]
        predicted_count = sum(row[index] for row in matrix)
        support = sum(matrix[index])
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support}

    accuracy = sum(matrix[index][index] for index in range(len(labels))) / len(expected) if expected else 0.0
    return {
        "macro_f1": sum(scores["f1"] for scores in per_class.values()) / len(per_class),
        "accuracy": float(accuracy),
        "confusion_matrix": matrix,
        "per_class": per_class,
    }
