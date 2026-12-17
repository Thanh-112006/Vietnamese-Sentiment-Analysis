"""Đọc bình luận ABSA theo split gốc, giữ mọi cặp khía cạnh và cảm xúc."""
import csv
import re
from dataclasses import dataclass
from pathlib import Path

from sentiment.preprocess.clean import clean_text

DOMAINS = ("smartphone", "restaurant", "hotel")
SPLITS = ("train", "dev", "test")
POLARITIES = ("negative", "neutral", "positive")
VISFD_COUNTS = {"train": 7786, "dev": 1112, "test": 2224}
VISFD_ASPECTS = {
    "BATTERY", "CAMERA", "DESIGN", "FEATURES", "GENERAL", "PERFORMANCE",
    "PRICE", "SCREEN", "SER&ACC", "STORAGE",
}


@dataclass(frozen=True)
class Opinion:
    aspect: str
    sentiment: str


@dataclass(frozen=True)
class Review:
    id: str
    domain: str
    split: str
    source_id: str
    text: str
    opinions: list[Opinion] | None
    others: bool = False


def parse_labels(raw: str, domain: str) -> tuple[list[Opinion], bool]:
    """OTHERS là cờ riêng. None ở Review.opinions dành cho test không có nhãn."""
    if not re.fullmatch(r"(?:\s*\{[^{}]+\}\s*[,;]?)+\s*", raw):
        raise ValueError(f"Cấu trúc nhãn sai: {raw!r}")
    opinions = []
    others = False
    for item in re.findall(r"\{([^{}]+)\}", raw):
        if domain == "smartphone" and item.strip() == "OTHERS":
            others = True
            continue
        aspect, _, sentiment = item.rpartition("#" if domain == "smartphone" else ",")
        aspect, sentiment = aspect.strip().upper(), sentiment.strip().lower()
        if domain == "smartphone":
            valid = aspect in VISFD_ASPECTS
        else:
            valid = re.fullmatch(r"[A-Z_&]+#[A-Z_&]+", aspect)
        if not valid or sentiment not in POLARITIES:
            raise ValueError(f"Nhãn không hợp lệ: {item!r}")
        opinion = Opinion(aspect, sentiment)
        if opinion in opinions:
            raise ValueError(f"Cặp nhãn lặp: {item!r}")
        opinions.append(opinion)
    return opinions, others


def _visfd_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not {"index", "comment", "label"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path} thiếu index, comment hoặc label")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path} dòng {reader.line_num} sai số cột")
            yield row["index"], row["comment"], row["label"]


def _vlsp_rows(path: Path):
    """TXT VLSP gồm các khối #ID, văn bản, dòng nhãn có ngoặc nhọn."""
    raw = path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"(?m)^[ \t]*#[ \t]*(\d+)[ \t]*$", raw)
    if blocks[0].strip() or len(blocks) == 1:
        raise ValueError(f"{path} cần các khối bắt đầu bằng #ID")
    for source_id, body in zip(blocks[1::2], blocks[2::2], strict=True):
        text, sep, labels = body.partition("{")
        yield source_id, text, sep + labels


def read_split(path: Path, domain: str, split: str) -> list[Review]:
    if domain not in DOMAINS or split not in SPLITS:
        raise ValueError((domain, split))
    source = _visfd_rows(path) if domain == "smartphone" else _vlsp_rows(path)
    seen = set()
    reviews = []
    for key, comment, labels in source:
        key = key.strip()
        text = clean_text(comment)
        if not key or key in seen or not text:
            raise ValueError(f"{path} ID {key!r} trùng, thiếu ID hoặc bình luận trống")
        seen.add(key)
        if domain != "smartphone" and split == "test" and not labels.strip():
            opinions, others = None, False
        else:
            try:
                opinions, others = parse_labels(labels, domain)
            except ValueError as exc:
                raise ValueError(f"{path} ID {key}: {exc}") from exc
        reviews.append(Review(f"{domain}_{split}_{key}", domain, split, key, text, opinions, others))
    if not reviews or len({r.opinions is None for r in reviews}) != 1:
        raise ValueError(f"{path} rỗng hoặc chỉ một phần dữ liệu có nhãn")
    return reviews
