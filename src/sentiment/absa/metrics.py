"""Đánh giá phát hiện khía cạnh và cặp khía cạnh–cảm xúc trên UIT-ViSFD."""
import numpy as np

from sentiment.absa.data import ASPECTS, STATES
from sentiment.absa.predict import validate_probabilities


def _score(gold: np.ndarray, guessed: np.ndarray, correct: np.ndarray) -> dict:
    support = int(gold.sum())
    predicted = int(guessed.sum())
    tp = int(correct.sum())
    return {
        "support": support, "tp": tp, "fp": predicted - tp, "fn": support - tp,
        "precision": tp / predicted if predicted else 0.0,
        "recall": tp / support if support else 0.0,
        "f1": 2 * tp / (support + predicted) if support + predicted else 0.0,
    }


def evaluate(targets: np.ndarray, scores: np.ndarray) -> dict:
    """Micro trên toàn bộ (ID, khía cạnh). Sai cảm xúc tính một FP và một FN cho cặp."""
    y = np.asarray(targets)
    if y.ndim != 2 or y.shape[1] != len(ASPECTS) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Nhãn phải là ma trận số nguyên [N, 10].")
    if (y < 0).any() or (y >= len(STATES)).any():
        raise ValueError("Mã trạng thái ngoài phạm vi.")
    pred = validate_probabilities(scores, len(y)).argmax(axis=-1)
    gold, guessed = y != 0, pred != 0
    detected = gold & guessed
    matched = detected & (y == pred)
    per_aspect = {}
    for j, name in enumerate(ASPECTS):
        per_aspect[name] = {
            "aspect": _score(gold[:, j], guessed[:, j], detected[:, j]),
            "pair": _score(gold[:, j], guessed[:, j], matched[:, j]),
        }
    return {
        "reviews": len(y),
        "aspect_micro": _score(gold, guessed, detected),
        "pair_micro": _score(gold, guessed, matched),
        "pair_macro_f1_by_aspect": sum(v["pair"]["f1"] for v in per_aspect.values()) / len(ASPECTS),
        "exact_match": float((y == pred).all(axis=1).mean()),
        "per_aspect": per_aspect,
        "per_sentiment": {
            label: _score(y == k, pred == k, matched & (y == k))
            for k, label in enumerate(STATES) if k
        },
    }
