"""Dữ liệu đầu vào cho các mô hình ABSA trên UIT-ViSFD."""
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sentiment.data.absa import POLARITIES, VISFD_ASPECTS, VISFD_COUNTS
from sentiment.data.artifacts import sha256_file
from sentiment.preprocess.clean import clean_text
from sentiment.preprocess.segment import prepare_model_texts

ASPECTS = tuple(sorted(VISFD_ASPECTS))
STATES = ("absent", *POLARITIES)


@dataclass(frozen=True)
class Batch:
    ids: list[str]
    texts: list[str]
    targets: np.ndarray  # [bình luận, khía cạnh], số nguyên theo STATES
    others: np.ndarray


def prepare_texts(texts: Sequence[str], *, use_segment: bool) -> list[str]:
    """Dùng chung cho huấn luyện và dự đoán, không tự động đổi hoa thường."""
    cleaned = [clean_text(text) for text in texts]
    if not cleaned or not all(cleaned):
        raise ValueError("Thiếu bình luận hoặc có bình luận rỗng.")
    return prepare_model_texts(cleaned, use_segment=use_segment)


def encode(opinions: list[dict], others: bool) -> np.ndarray:
    if not isinstance(others, bool) or not isinstance(opinions, list) or (not opinions and not others):
        raise ValueError("Thiếu nhãn UIT-ViSFD.")
    targets = np.zeros(len(ASPECTS), dtype=np.int64)
    for pair in opinions:
        col = ASPECTS.index(pair["aspect"])
        if targets[col]:
            raise ValueError(f"Khía cạnh lặp: {ASPECTS[col]}")
        targets[col] = POLARITIES.index(pair["sentiment"]) + 1
    return targets


def load_batch(data_dir: str | Path, split: str, *, use_segment: bool = False,
               exclude_train_ids: Sequence[str] = ()) -> Batch:
    """Chỉ mở split được yêu cầu. Loại ID đã chốt từ EDA duy nhất ở train."""
    if split not in VISFD_COUNTS:
        raise ValueError(f"Split không hợp lệ: {split}")
    root = Path(data_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    path = root / f"{split}.jsonl"
    meta = manifest["splits"][split]
    if manifest["domain"] != "smartphone" or meta["labeled"] is not True:
        raise ValueError(f"Sai miền hoặc thiếu nhãn: {path}")
    if sha256_file(path) != meta["sha256"]:
        raise ValueError(f"SHA-256 không khớp manifest: {path}")

    excluded = set(exclude_train_ids) if split == "train" else set()
    seen = set()
    ids, texts, targets, flags = [], [], [], []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                key = row["id"]
                if (row["domain"] != "smartphone" or row["split"] != split or key in seen
                        or not row["source_id"] or key != f"smartphone_{split}_{row['source_id']}"):
                    raise ValueError(f"Sai miền, split hoặc ID trùng/sai: {key}")
                if not isinstance(row["text"], str) or not row["text"].strip():
                    raise ValueError("Bình luận trống hoặc sai kiểu.")
                target = encode(row["opinions"], row["others"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            seen.add(key)
            if key not in excluded:
                ids.append(key)
                texts.append(row["text"])
                targets.append(target)
                flags.append(row["others"])
    if len(seen) != meta["reviews"] or len(seen) != VISFD_COUNTS[split]:
        raise ValueError(f"Số mẫu không khớp UIT-ViSFD: {path}")
    if excluded - seen:
        raise ValueError(f"Không tìm thấy ID cần loại: {excluded - seen}")
    return Batch(ids, prepare_texts(texts, use_segment=use_segment), np.stack(targets), np.array(flags))
