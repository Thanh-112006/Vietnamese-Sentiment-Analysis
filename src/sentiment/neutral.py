"""Điều chỉnh quyết định, giữ nguyên xác suất mô hình."""
import math

import numpy as np

from sentiment.metrics import compute_metrics
from sentiment.predict import Prediction

LABELS = (0, 1, 2)
GRID = (1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 7.5, 10.0)


def decide(probabilities, weight):
    p = np.asarray(probabilities, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Cần ba xác suất hợp lệ mỗi dòng.")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Tổng xác suất phải bằng 1.")
    if weight < 1 or not math.isfinite(weight):
        raise ValueError("Hệ số trung tính phải hữu hạn và ≥ 1.")
    return (p * [1, weight, 1]).argmax(axis=1).tolist()


def classify(probabilities, weight=1.0):
    p = {i: float(probabilities[i]) for i in LABELS}
    label = decide([list(p.values())], weight)[0]
    return Prediction(label=label, confidence=p[label], probabilities=p)


def select_weight(dev_labels, dev_probs):
    """Tối đa F1 trung tính với Macro-F1 không thấp hơn argmax trên dev."""
    if set(dev_labels) != set(LABELS):
        raise ValueError("Dev cần đủ cả ba nhãn.")
    best = None
    for weight in GRID:
        metrics = compute_metrics(dev_labels, decide(dev_probs, weight), labels=LABELS)
        macro = metrics["macro_f1"]
        if weight == 1:
            floor = macro
        rank = (metrics["per_class"][1]["f1"], macro, -weight)
        if macro >= floor and (best is None or rank > best):
            best = rank
    return -best[2]
