from collections.abc import Sequence

Metrics = dict[str, float | list[list[int]]]


def compute_metrics(expected: Sequence[int], predicted: Sequence[int], *, labels: Sequence[int]) -> Metrics:
    """Tính macro-F1, accuracy và confusion matrix theo thứ tự nhãn."""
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

    f1_scores = []
    for index in range(len(labels)):
        true_positive = matrix[index][index]
        false_positive = sum(matrix[row][index] for row in range(len(labels))) - true_positive
        false_negative = sum(matrix[index]) - true_positive
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        f1_scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)

    accuracy = sum(matrix[index][index] for index in range(len(labels))) / len(expected) if expected else 0.0
    return {
        "macro_f1": float(sum(f1_scores) / len(f1_scores)),
        "accuracy": float(accuracy),
        "confusion_matrix": matrix,
    }
