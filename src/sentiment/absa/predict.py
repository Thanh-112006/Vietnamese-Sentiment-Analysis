"""Giao diện xác suất và định dạng chuyển kết quả giữa máy GPU và CPU."""
import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from sentiment.absa.data import ASPECTS, STATES, prepare_texts

PROB_COLUMNS = tuple(f"p_{s}" for s in STATES)
FIELDS = ("id", "aspect", *PROB_COLUMNS)


class AspectModel(Protocol):
    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Nhận văn bản đã tiền xử lý, trả [N, len(ASPECTS), len(STATES)]."""
        ...


def validate_probabilities(scores: np.ndarray, count: int) -> np.ndarray:
    probs = np.asarray(scores, dtype=float)
    shape = (count, len(ASPECTS), len(STATES))
    if count < 1 or probs.shape != shape:
        raise ValueError(f"Cần xác suất có kích thước {shape}, nhận {probs.shape}.")
    if not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("Xác suất phải hữu hạn trong [0, 1].")
    if not np.allclose(probs.sum(axis=-1), 1, atol=1e-5, rtol=0):
        raise ValueError("Tổng xác suất của từng khía cạnh phải bằng 1.")
    return probs


def decode(scores: np.ndarray) -> list[list[dict]]:
    """Bỏ trạng thái absent. Confidence là xác suất của cả cặp khía cạnh và cảm xúc."""
    probs = validate_probabilities(scores, len(scores))
    results = []
    for row in probs:
        results.append([
            {"aspect": ASPECTS[j], "sentiment": STATES[k], "confidence": float(row[j, k])}
            for j, k in enumerate(row.argmax(axis=-1)) if k != 0
        ])
    return results


def predict_texts(model: AspectModel, texts: Sequence[str], *, use_segment: bool) -> list[list[dict]]:
    prepared = prepare_texts(texts, use_segment=use_segment)
    scores = model.predict_proba(prepared)
    if len(scores) != len(prepared):
        raise ValueError("Số dự đoán không khớp số văn bản.")
    return decode(scores)


def write_predictions(path: Path, ids: Sequence[str], scores: np.ndarray) -> None:
    probs = validate_probabilities(scores, len(ids))
    if len(set(ids)) != len(ids) or not all(ids):
        raise ValueError("ID trùng hoặc trống.")
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        for key, row in zip(ids, probs, strict=True):
            for aspect, values in zip(ASPECTS, row, strict=True):
                writer.writerow([key, aspect, *values.tolist()])


def read_predictions(path: Path, ids: Sequence[str]) -> np.ndarray:
    """Ghép theo ID và khía cạnh, không phụ thuộc thứ tự dự đoán."""
    index = {key: i for i, key in enumerate(ids)}
    if len(index) != len(ids) or not all(ids):
        raise ValueError("ID tham chiếu trùng hoặc trống.")
    shape = (len(ids), len(ASPECTS))
    present = np.zeros(shape, dtype=bool)
    scores = np.empty((*shape, len(STATES)))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != list(FIELDS):
            raise ValueError(f"Sai tiêu đề CSV, cần {FIELDS}")
        for row in reader:
            if len(row) != len(FIELDS) or row[0] not in index or row[1] not in ASPECTS:
                raise ValueError(f"{path}:{reader.line_num}: sai số cột, ID hoặc khía cạnh.")
            i, j = index[row[0]], ASPECTS.index(row[1])
            if present[i, j]:
                raise ValueError(f"Dự đoán trùng: {row[:2]}")
            scores[i, j] = row[2:]
            present[i, j] = True
    if not present.all():
        raise ValueError(f"Thiếu {int((~present).sum())} dự đoán (ID, khía cạnh).")
    return validate_probabilities(scores, len(ids))
