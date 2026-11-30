from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def load_fasttext(
    path: Path, vocabulary: Mapping[str, int], *, embedding_dim: int = 300
) -> NDArray[np.float32]:
    """Nạp vector fastText vào ma trận theo chỉ số của từ vựng."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file fastText: {path}")
    if embedding_dim < 1:
        raise ValueError("embedding_dim phải lớn hơn 0.")
    size = max(vocabulary.values(), default=-1) + 1
    matrix = np.random.default_rng(42).normal(0, 0.05, (size, embedding_dim)).astype(np.float32)
    matrix[vocabulary.get("<PAD>", 0)] = 0.0
    found = 0
    if path.suffix.lower() == ".vec":
        with path.open(encoding="utf-8", errors="replace") as handle:
            first = handle.readline().split()
            expected = int(first[0]) if len(first) == 2 and first[0].isdigit() else None
            if not (len(first) == 2 and all(part.isdigit() for part in first)):
                handle.seek(0)
            for line_number, line in enumerate(handle, start=1):
                parts = line.rstrip().split()
                if len(parts) != embedding_dim + 1 or parts[0] not in vocabulary:
                    pass
                else:
                    matrix[vocabulary[parts[0]]] = np.asarray(parts[1:], dtype=np.float32)
                    found += 1
                if line_number % 100_000 == 0:
                    progress = f"/{expected}" if expected else ""
                    print(f"[fastText] Scanned {line_number}{progress} vectors", flush=True)
    elif path.suffix.lower() == ".bin":
        try:
            import fasttext
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Cần cài fasttext-wheel để đọc .bin: python -m pip install 'fasttext-wheel>=0.9.2'."
            ) from exc
        model = fasttext.load_model(str(path))
        for token, index in vocabulary.items():
            if token != "<PAD>":
                matrix[index] = np.asarray(model.get_word_vector(token), dtype=np.float32)
                found += 1
    else:
        raise ValueError("fastText chỉ hỗ trợ file .vec hoặc .bin.")
    load_fasttext.last_coverage = found / max(1, len(vocabulary) - 1)
    return matrix


load_fasttext.last_coverage = 0.0
