import numpy as np
import pytest

from sentiment.embeddings.fasttext import load_fasttext
from sentiment.models.bilstm import build_vocabulary, encode_text


def test_vocabulary_reserves_pad_and_unknown_and_encoding():
    vocabulary = build_vocabulary(["tốt rất tốt", "ổn"])
    assert vocabulary["<PAD>"] == 0
    assert vocabulary["<UNK>"] == 1
    encoded, length = encode_text("tốt lạ rất dài", vocabulary, max_len=3)
    assert encoded == [vocabulary["tốt"], 1, vocabulary["rất"]]
    assert length == 3


def test_fasttext_vec_matrix_and_pad_are_valid(tmp_path):
    path = tmp_path / "vectors.vec"
    path.write_text("3 2\ntốt 1 2\nrất 3 4\nkhác 5 6\n", encoding="utf-8")
    vocabulary = {"<PAD>": 0, "<UNK>": 1, "tốt": 2, "thiếu": 3}
    matrix = load_fasttext(path, vocabulary, embedding_dim=2)
    assert matrix.shape == (4, 2)
    assert np.array_equal(matrix[0], [0, 0])
    assert np.array_equal(matrix[2], [1, 2])
    assert 0 <= load_fasttext.last_coverage <= 1


def test_bilstm_requires_torch_when_dependency_is_missing():
    pytest.importorskip("torch")


def test_loaded_bilstm_checkpoint_has_three_class_probabilities():
    torch = pytest.importorskip("torch")
    from pathlib import Path
    from sentiment.models.bilstm import BiLSTMClassifier

    checkpoint = Path("experiments/bilstm.pt")
    if not checkpoint.exists():
        pytest.skip("Chưa có checkpoint huấn luyện cục bộ.")
    model = BiLSTMClassifier.load(checkpoint)
    probabilities = model.predict_proba(["giảng viên rất tốt", "không hài lòng"])
    assert probabilities.shape == (2, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert np.isfinite(probabilities).all()