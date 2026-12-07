import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import f1_score

from sentiment.models.base import BaseSentimentModel
from sentiment.utils.config import Config

NUM_CLASSES = 3


def _require_libs():
    try:
        import torch
        import transformers
    except ModuleNotFoundError as exc:
        if exc.name in {"torch", "transformers"}:
            raise ModuleNotFoundError(
                "Cần cài nhóm neural để chạy PhoBERT: python -m pip install -e '.[neural]'."
            ) from exc
        raise
    return torch, transformers


class PhoBERTClassifier(BaseSentimentModel):
    """Fine-tune toàn bộ PhoBERT-base cùng đầu phân loại 3 lớp.

    Văn bản vào đã được runner tách từ (use_segment: true), mô hình chỉ chạy tokenizer BPE.
    """

    _META_FILE = "phobert_meta.json"

    def __init__(self, *, config: Config | None = None) -> None:
        config = dict(config or {})
        self.pretrained = str(config.get("pretrained", "vinai/phobert-base"))
        self.max_len = int(config.get("max_len", 128))
        self.batch_size = int(config.get("batch_size", 16))
        self.eval_batch_size = int(config.get("eval_batch_size", 64))
        self.grad_accum_steps = int(config.get("grad_accum_steps", 1))
        self.lr = float(config.get("lr", 2e-5))
        self.epochs = int(config.get("epochs", 3))
        self.warmup_ratio = float(config.get("warmup_ratio", 0.1))
        self.weight_decay = float(config.get("weight_decay", 0.01))
        self.fp16 = bool(config.get("fp16", True))
        self.device_name = str(config.get("device", "auto"))
        self.seed = config.get("seed")
        self.use_segment = config.get("use_segment")
        self.segmenter = config.get("segmenter", "underthesea")
        if not 2 < self.max_len <= 256:
            raise ValueError("max_len của PhoBERT phải nằm trong (2, 256].")
        if self.device_name not in {"auto", "cpu", "cuda"}:
            raise ValueError("device phải là 'auto', 'cpu' hoặc 'cuda'.")
        self.history: list[dict[str, float]] = []
        self.truncation_rate: dict[str, float] = {}
        self.last_truncation_rate: float | None = None
        self.trainable_params: int | None = None
        self.total_params: int | None = None
        self._tokenizer = None
        self._model = None
        self._device = None

    # ---------- tiện ích ----------
    def _config(self) -> Config:
        keys = (
            "pretrained", "max_len", "batch_size", "eval_batch_size", "grad_accum_steps", "lr",
            "epochs", "warmup_ratio", "weight_decay", "fp16", "device_name", "seed",
            "use_segment", "segmenter",
        )
        config = {key: getattr(self, key) for key in keys}
        config["device"] = config.pop("device_name")
        return config

    def _resolve_device(self):
        torch, _ = _require_libs()
        if self.device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Đã yêu cầu CUDA nhưng PyTorch không phát hiện GPU CUDA.")
        name = self.device_name
        if name == "auto":
            name = "cuda" if torch.cuda.is_available() else "cpu"
        return torch.device(name)

    def _encode(self, texts: Sequence[str]) -> list[list[int]]:
        """Token hóa không padding, cắt về max_len và giữ token </s> cuối."""
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Mỗi văn bản phải là chuỗi.")
        ids = self._tokenizer(list(texts), add_special_tokens=True, verbose=False)["input_ids"]
        sep = self._tokenizer.sep_token_id
        truncated = sum(len(row) > self.max_len for row in ids)
        self.last_truncation_rate = truncated / len(ids) if ids else 0.0
        return [row if len(row) <= self.max_len else row[: self.max_len - 1] + [sep] for row in ids]

    def _pad(self, rows: list[list[int]]):
        torch, _ = _require_libs()
        width = max(len(row) for row in rows)
        pad = self._tokenizer.pad_token_id
        ids = torch.full((len(rows), width), pad, dtype=torch.long)
        mask = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            ids[index, : len(row)] = torch.tensor(row)
            mask[index, : len(row)] = 1
        return ids.to(self._device), mask.to(self._device)

    def _autocast(self):
        torch, _ = _require_libs()
        enabled = self.fp16 and self._device.type == "cuda"
        return torch.autocast(self._device.type, dtype=torch.float16, enabled=enabled)

    # ---------- giao diện chung ----------
    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        *,
        dev_texts: Sequence[str] | None = None,
        dev_labels: Sequence[int] | None = None,
    ) -> None:
        """Huấn luyện trên tập train với tập dev tùy chọn để đánh giá.
        Truyền dev_texts và dev_labels cùng nhau hoặc để cả hai là None."""
        torch, transformers = _require_libs()
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts và labels phải cùng độ dài và không được rỗng.")
        if (dev_texts is None) != (dev_labels is None) or (
            dev_texts is not None and len(dev_texts) != len(dev_labels)
        ):
            raise ValueError("dev_texts và dev_labels phải cùng được truyền và cùng độ dài.")
        if any(label not in range(NUM_CLASSES) for label in labels):
            raise ValueError("Nhãn train phải thuộc tập {0, 1, 2}.")
        if self.seed is not None:
            transformers.set_seed(int(self.seed))

        self._device = self._resolve_device()
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(self.pretrained)
        self._model = transformers.AutoModelForSequenceClassification.from_pretrained(
            self.pretrained, num_labels=NUM_CLASSES
        ).to(self._device)
        self.total_params = sum(p.numel() for p in self._model.parameters())
        self.trainable_params = sum(p.numel() for p in self._model.parameters() if p.requires_grad)
        print(
            f"[PhoBERT] Device: {self._device}; cập nhật {self.trainable_params:,}/"
            f"{self.total_params:,} tham số (embedding + 12 lớp encoder + classifier)",
            flush=True,
        )

        train_ids = self._encode(texts)
        self.truncation_rate["train"] = self.last_truncation_rate
        if dev_texts is not None:
            self._encode(dev_texts)
            self.truncation_rate["dev"] = self.last_truncation_rate
        print(f"[PhoBERT] max_len={self.max_len}; tỷ lệ câu bị cắt: {self.truncation_rate}", flush=True)

        train_y = torch.tensor(list(labels), dtype=torch.long)
        steps_per_epoch = math.ceil(math.ceil(len(train_ids) / self.batch_size) / self.grad_accum_steps)
        total_steps = steps_per_epoch * self.epochs
        optimizer = torch.optim.AdamW(
            self._model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = transformers.get_linear_schedule_with_warmup(
            optimizer, int(total_steps * self.warmup_ratio), total_steps
        )
        scaler = torch.amp.GradScaler(self._device.type, enabled=self.fp16 and self._device.type == "cuda")

        best_state, best_score = None, -float("inf")
        self.history = []
        for epoch in range(1, self.epochs + 1):
            self._model.train()
            order = torch.randperm(len(train_ids)).tolist()
            batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
            epoch_loss = 0.0
            optimizer.zero_grad()
            for step, batch in enumerate(batches, start=1):
                ids, mask = self._pad([train_ids[i] for i in batch])
                with self._autocast():
                    loss = self._model(
                        input_ids=ids, attention_mask=mask, labels=train_y[batch].to(self._device)
                    ).loss
                scaler.scale(loss / self.grad_accum_steps).backward()
                epoch_loss += float(loss.detach())
                if step % self.grad_accum_steps == 0 or step == len(batches):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()
                if step % 200 == 0:
                    print(f"[PhoBERT] Epoch {epoch} step {step}/{len(batches)} loss={epoch_loss / step:.4f}", flush=True)

            record = {"epoch": epoch, "train_loss": epoch_loss / len(batches)}
            score = 0.0
            if dev_texts is not None:
                predicted = self.predict_proba(dev_texts).argmax(axis=1)
                score = float(f1_score(dev_labels, predicted, labels=[0, 1, 2], average="macro", zero_division=0))
                record["dev_macro_f1"] = score
            self.history.append(record)
            print(f"[PhoBERT] {record}", flush=True)
            if best_state is None or score >= best_score:  # không có dev: giữ epoch cuối
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()}
        self._model.load_state_dict(best_state)
        print(f"[PhoBERT] Giữ checkpoint có dev Macro-F1 tốt nhất: {best_score:.4f}", flush=True)

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.floating]:
        """Trả ma trận (n, 3) với các cột theo ID nhãn 0, 1, 2, cùng thứ tự đầu vào."""
        torch, _ = _require_libs()
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Mô hình chưa được huấn luyện hoặc nạp checkpoint.")
        if len(texts) == 0:
            return np.empty((0, NUM_CLASSES), dtype=np.float32)
        rows = self._encode(texts)
        self._model.eval()
        outputs = []
        with torch.no_grad():
            for start in range(0, len(rows), self.eval_batch_size):
                ids, mask = self._pad(rows[start : start + self.eval_batch_size])
                with self._autocast():
                    logits = self._model(input_ids=ids, attention_mask=mask).logits
                outputs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        return np.concatenate(outputs).astype(np.float32)

    def save(self, path: Path) -> None:
        """Lưu model, tokenizer và phobert_meta.json vào thư mục checkpoint."""
        torch, transformers = _require_libs()
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Không thể lưu mô hình chưa được huấn luyện.")
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(directory)
        self._tokenizer.save_pretrained(directory)
        meta = {
            "config": self._config(),
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
            "label_order": {"0": "negative", "1": "neutral", "2": "positive"},
            "updated_weights": "toàn bộ: embedding, 12 lớp encoder, classifier head",
            "trainable_params": self.trainable_params,
            "total_params": self.total_params,
            "truncation_rate": self.truncation_rate,
            "history": self.history,
        }
        (directory / self._META_FILE).write_text(
            json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> "PhoBERTClassifier":
        """Khôi phục model và tokenizer đã lưu từ thư mục checkpoint."""
        _, transformers = _require_libs()
        directory = Path(path)
        meta = json.loads((directory / cls._META_FILE).read_text(encoding="utf-8"))
        model = cls(config=meta["config"])
        for key in ("trainable_params", "total_params", "truncation_rate", "history"):
            setattr(model, key, meta.get(key))
        model._device = model._resolve_device()
        model._tokenizer = transformers.AutoTokenizer.from_pretrained(directory)
        model._model = transformers.AutoModelForSequenceClassification.from_pretrained(directory).to(model._device)
        return model
