"""Chuẩn hóa trước tách từ. Từ điển chỉ sử dụng văn bản train."""
import re
from collections import Counter, defaultdict
from pathlib import Path

from sentiment.data.loaders import load_examples_csv
from sentiment.data.noise import remove_accents
from sentiment.preprocess.clean import clean_text
from sentiment.preprocess.teencode import normalize_teencode

_WORD = re.compile(r"[^\W\d_]+")
_REPEAT = re.compile(r"([^\W\d_])\1{2,}", re.IGNORECASE)
_PROTECTED = re.compile(r"(https?://\S+|www\.\S+|\S+@\S+)", re.I)


class Normalizer:
    def __init__(self, train_texts, *, max_ngram=4, min_share=0.75):
        if not 1 <= max_ngram <= 4 or not 0.5 < min_share <= 1:
            raise ValueError("Cần 1 ≤ max_ngram ≤ 4 và 0.5 < min_share ≤ 1.")
        self.max_ngram = max_ngram
        counts = defaultdict(Counter)
        for text in train_texts:
            words = clean_text(text, lowercase=True).split()
            keys = [remove_accents(w) if w.isalpha() else None for w in words]
            for i in range(len(words)):
                for end in range(i + 1, min(i + max_ngram, len(words)) + 1):
                    if keys[end - 1] is None:
                        break
                    counts[" ".join(keys[i:end])][" ".join(words[i:end])] += 1
        self.mapping = {}
        for key, choices in counts.items():
            best, freq = choices.most_common(1)[0]
            if freq / choices.total() >= min_share:
                self.mapping[key] = best.split()

    @classmethod
    def from_train(cls, path: Path, **options):
        rows = load_examples_csv(path, split="train")
        return cls((row.text for row in rows), **options)

    def _restore(self, text):
        # Chỉ khớp qua khoảng trắng, giữ nguyên dấu câu và emoji.
        parts = re.split(r"(\W+)", text)
        words = parts[::2]
        keys = [remove_accents(w.lower()) for w in words]
        i = 0
        while i < len(words):
            for end in range(min(i + self.max_ngram, len(words)), i, -1):
                if any(not s.isspace() for s in parts[2*i+1:2*end-1:2]):
                    continue
                candidate = self.mapping.get(" ".join(keys[i:end]))
                if not candidate:
                    continue
                pairs = list(zip(words[i:end], candidate, strict=True))
                if any(w.lower() not in (c, remove_accents(c)) for w, c in pairs):
                    continue
                for j, (w, c) in enumerate(pairs, i):
                    if w.islower():
                        parts[2*j] = c
                    elif w.istitle():
                        parts[2*j] = c.capitalize()
                i = end
                break
            else:
                i += 1
        return "".join(parts)

    def __call__(self, text: str, *, teencode=True, accents=True, repeated=True):
        parts = _PROTECTED.split(clean_text(text))
        for i in range(0, len(parts), 2):
            chunk = parts[i]
            words = _WORD.findall(chunk)
            # Phát hiện trước khi mở rộng "gv" thành "giảng viên".
            marked = sum(w != remove_accents(w) for w in words)
            restore = accents and len(words) >= 2 and marked * 4 <= len(words)
            if repeated:
                chunk = _REPEAT.sub(r"\1", chunk)
            if teencode:
                chunk = normalize_teencode(chunk)
            parts[i] = self._restore(chunk) if restore else chunk
        return "".join(parts)
