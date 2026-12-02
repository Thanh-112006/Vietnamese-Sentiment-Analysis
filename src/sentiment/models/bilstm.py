from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sentiment.models.base import BaseSentimentModel

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
NUM_CLASSES = 3


def build_vocabulary(texts: Sequence[str], *, min_freq: int = 1) -> dict[str, int]:
    """Build a deterministic whitespace-token vocabulary from training texts."""
    if min_freq < 1:
        raise ValueError("min_freq phải lớn hơn hoặc bằng 1.")
    counts: dict[str, int] = {}
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("Mỗi văn bản phải là chuỗi.")
        for token in text.split():
            counts[token] = counts.get(token, 0) + 1
    tokens = [
        token for token in sorted(counts)
        if counts[token] >= min_freq and token not in {PAD_TOKEN, UNK_TOKEN}
    ]
    return {token: index for index, token in enumerate([PAD_TOKEN, UNK_TOKEN, *tokens])}


def encode_text(text: str, vocabulary: Mapping[str, int], *, max_len: int) -> tuple[list[int], int]:
    """Encode, truncate and right-pad one whitespace-tokenized text."""
    if not isinstance(text, str):
        raise TypeError("text phải là chuỗi.")
    if max_len < 1:
        raise ValueError("max_len phải lớn hơn 0.")
    pad_id = vocabulary.get(PAD_TOKEN, 0)
    unk_id = vocabulary.get(UNK_TOKEN, 1)
    ids = [vocabulary.get(token, unk_id) for token in text.split()][:max_len]
    length = len(ids)
    return ids + [pad_id] * (max_len - length), length


def encode_texts(texts: Sequence[str], vocabulary: Mapping[str, int], *, max_len: int) -> tuple[np.ndarray, np.ndarray]:
    encoded = [encode_text(text, vocabulary, max_len=max_len) for text in texts]
    if not encoded:
        return np.empty((0, max_len), dtype=np.int64), np.empty(0, dtype=np.int64)
    ids, lengths = zip(*encoded)
    return np.asarray(ids, dtype=np.int64), np.asarray(lengths, dtype=np.int64)


class BiLSTMClassifier(BaseSentimentModel):
    """Trainable PyTorch BiLSTM classifier with a train-only vocabulary."""

    _CHECKPOINT_FILE = "bilstm.pt"

    def __init__(self, **config: Any) -> None:
        self.max_len = int(config.get("max_len", 128))
        self.embedding_dim = int(config.get("embedding_dim", 300))
        self.hidden_size = int(config.get("hidden_size", 128))
        self.num_layers = int(config.get("num_layers", 1))
        self.dropout = float(config.get("dropout", 0.3))
        self.batch_size = int(config.get("batch_size", 32))
        self.lr = float(config.get("lr", 1e-3))
        self.epochs = int(config.get("epochs", 8))
        self.seed = config.get("seed")
        self.embedding_matrix = config.get("embedding_matrix")
        self.fasttext_path = config.get("fasttext_path")
        self.use_pretrained_embeddings = bool(config.get("use_pretrained_embeddings", False))
        self.freeze_embeddings = bool(config.get("freeze_embeddings", False))
        self.device_name = str(config.get("device", "auto"))
        self.device = None
        self.fasttext_coverage = None
        self.vocabulary: dict[str, int] = {}
        self._network = None

    @staticmethod
    def _require_torch():
        try:
            import torch
            from torch import nn
        except ModuleNotFoundError as exc:
            if exc.name == "torch":
                raise ModuleNotFoundError(
                    "Cần cài PyTorch để huấn luyện BiLSTM: python -m pip install 'torch>=2.5'."
                ) from exc
            raise
        return torch, nn

    def _make_network(self, vocabulary_size: int):
        torch, nn = self._require_torch()
        owner = self

        class Network(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embedding = nn.Embedding(vocabulary_size, owner.embedding_dim, padding_idx=0)
                if owner.embedding_matrix is not None:
                    matrix = torch.as_tensor(owner.embedding_matrix, dtype=torch.float32)
                    if tuple(matrix.shape) != (vocabulary_size, owner.embedding_dim):
                        raise ValueError("embedding_matrix không khớp vocabulary/embedding_dim.")
                    with torch.no_grad():
                        self.embedding.weight.copy_(matrix)
                self.embedding.weight.requires_grad = not owner.freeze_embeddings
                self.lstm = nn.LSTM(
                    owner.embedding_dim, owner.hidden_size, num_layers=owner.num_layers,
                    batch_first=True, bidirectional=True,
                    dropout=owner.dropout if owner.num_layers > 1 else 0.0,
                )
                self.dropout = nn.Dropout(owner.dropout)
                self.classifier = nn.Linear(owner.hidden_size * 2, NUM_CLASSES)

            def forward(self, ids, lengths):
                packed = nn.utils.rnn.pack_padded_sequence(
                    self.embedding(ids), lengths.clamp_min(1).cpu(),
                    batch_first=True, enforce_sorted=False,
                )
                _, (hidden, _) = self.lstm(packed)
                return self.classifier(self.dropout(torch.cat((hidden[-2], hidden[-1]), dim=1)))

        return Network()

    def fit(self, texts: Sequence[str], labels: Sequence[int], *, dev_texts=None, dev_labels=None) -> None:
        torch, nn = self._require_torch()
        if self.device_name not in {"auto", "cpu", "cuda"}:
            raise ValueError("device phải là 'auto', 'cpu' hoặc 'cuda'.")
        if self.device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Đã yêu cầu CUDA nhưng PyTorch không phát hiện GPU CUDA.")
        self.device = torch.device(
            "cuda" if self.device_name == "auto" and torch.cuda.is_available() else self.device_name
            if self.device_name != "auto" else "cpu"
        )
        print(f"[BiLSTM] Device: {self.device}", flush=True)
        if self.seed is not None:
            torch.manual_seed(int(self.seed))
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts và labels phải cùng độ dài và không được rỗng.")
        if (dev_texts is None) != (dev_labels is None) or (
            dev_texts is not None and len(dev_texts) != len(dev_labels)
        ):
            raise ValueError("dev_texts và dev_labels phải cùng được truyền và cùng độ dài.")
        self.vocabulary = build_vocabulary(texts)
        print(f"[BiLSTM] Train samples: {len(texts)}; vocabulary: {len(self.vocabulary)}", flush=True)
        if self.use_pretrained_embeddings:
            if not self.fasttext_path:
                raise ValueError(
                    "use_pretrained_embeddings=true nhưng chưa cấu hình fasttext_path."
                )
            from sentiment.embeddings.fasttext import load_fasttext

            print(f"[BiLSTM] Loading fastText: {self.fasttext_path}", flush=True)
            self.embedding_matrix = load_fasttext(
                Path(self.fasttext_path),
                self.vocabulary,
                embedding_dim=self.embedding_dim,
            )
            self.fasttext_coverage = load_fasttext.last_coverage
            print(f"[BiLSTM] fastText coverage: {self.fasttext_coverage:.2%}", flush=True)
        ids, lengths = encode_texts(texts, self.vocabulary, max_len=self.max_len)
        train_x = torch.tensor(ids, dtype=torch.long)
        train_l = torch.tensor(lengths, dtype=torch.long)
        train_y = torch.tensor(labels, dtype=torch.long)
        self._network = self._make_network(len(self.vocabulary)).to(self.device)
        optimizer = torch.optim.Adam(self._network.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        best_state = None
        best_score = -float("inf")
        print(f"[BiLSTM] Training for {self.epochs} epoch(s)", flush=True)
        for epoch in range(1, self.epochs + 1):
            self._network.train()
            order = torch.randperm(len(train_y))
            epoch_loss = 0.0
            batches = 0
            for start in range(0, len(order), self.batch_size):
                batch = order[start:start + self.batch_size]
                optimizer.zero_grad()
                loss = criterion(
                    self._network(train_x[batch].to(self.device), train_l[batch].to(self.device)),
                    train_y[batch].to(self.device),
                )
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach().cpu())
                batches += 1
            score = self._macro_f1(dev_texts, dev_labels) if dev_texts is not None else 0.0
            print(
                f"[BiLSTM] Epoch {epoch}/{self.epochs} - loss: {epoch_loss / max(1, batches):.4f}"
                + (f" - dev_macro_f1: {score:.4f}" if dev_texts is not None else ""),
                flush=True,
            )
            if best_state is None or score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in self._network.state_dict().items()}
        if best_state is not None:
            self._network.load_state_dict(best_state)

    def _macro_f1(self, texts: Sequence[str], labels: Sequence[int]) -> float:
        predictions = np.argmax(self.predict_proba(texts), axis=1)
        expected = np.asarray(labels)
        scores = []
        for label in range(NUM_CLASSES):
            true_positive = np.sum((expected == label) & (predictions == label))
            false_positive = np.sum((expected != label) & (predictions == label))
            false_negative = np.sum((expected == label) & (predictions != label))
            precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
            recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
            scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
        return float(np.mean(scores)) if scores else 0.0

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.floating]:
        torch, _ = self._require_torch()
        if self._network is None or not self.vocabulary:
            raise RuntimeError("Mô hình chưa được huấn luyện hoặc nạp checkpoint.")
        ids, lengths = encode_texts(texts, self.vocabulary, max_len=self.max_len)
        if not len(ids):
            return np.empty((0, NUM_CLASSES), dtype=np.float32)
        self._network.eval()
        with torch.no_grad():
            device = self.device or torch.device("cpu")
            logits = self._network(
                torch.tensor(ids, device=device), torch.tensor(lengths, device=device)
            )
            return torch.softmax(logits, dim=1).cpu().numpy().astype(np.float32)

    @classmethod
    def _checkpoint_path(cls, path: Path) -> Path:
        path = Path(path)
        return path / cls._CHECKPOINT_FILE if path.is_dir() else path

    def save(self, path: Path) -> None:
        torch, _ = self._require_torch()
        if self._network is None:
            raise RuntimeError("Không thể lưu mô hình chưa được huấn luyện.")
        path = self._checkpoint_path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        config = {
            key: value for key, value in self.__dict__.items()
            if key not in {"_network", "vocabulary", "embedding_matrix"}
        }
        torch.save({"config": config, "vocabulary": self.vocabulary, "state_dict": self._network.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "BiLSTMClassifier":
        torch, _ = cls._require_torch()
        payload = torch.load(cls._checkpoint_path(path), map_location="cpu", weights_only=False)
        model = cls(**payload["config"])
        model.vocabulary = payload["vocabulary"]
        model._network = model._make_network(len(model.vocabulary))
        model._network.load_state_dict(payload["state_dict"])
        return model
