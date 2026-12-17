"""Huấn luyện và nạp lại BiLSTM / PhoBERT cho UIT-ViSFD."""
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sentiment.absa.data import ASPECTS, STATES
from sentiment.absa.metrics import evaluate
from sentiment.absa.models.encoders import BiLSTMEncoder, PhoBERTEncoder
from sentiment.absa.predict import validate_probabilities
from sentiment.embeddings.fasttext import load_fasttext
from sentiment.models.bilstm import build_vocabulary


class NeuralAspectClassifier:
    def __init__(self, config):
        self.cfg = config
        self.pho = config["model_name"] == "phobert"
        if not self.pho and config["model_name"] != "bilstm":
            raise ValueError("Cần model_name bilstm hoặc phobert.")
        device = config.get("device", "auto")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.amp = self.device.type == "cuda" and config.get("fp16", False)
        self.history = []
        self.vocab = {}
        self.network = None
        self.coverage = None

    def _build(self, texts=None, checkpoint=None):
        cfg = self.cfg
        if self.pho:
            from transformers import AutoModel, AutoTokenizer

            source = checkpoint / "encoder" if checkpoint else cfg["pretrained"]
            self.tokenizer = AutoTokenizer.from_pretrained(source)
            self.pad = self.tokenizer.pad_token_id
            encoder = AutoModel.from_pretrained(source, add_pooling_layer=False)
            self.network = PhoBERTEncoder(encoder, cfg["dropout"])
        else:
            if checkpoint is None:
                self.vocab = build_vocabulary(texts)
            self.pad = 0
            self.network = BiLSTMEncoder(cfg, len(self.vocab))
            if checkpoint is None and cfg.get("fasttext_path"):
                matrix = load_fasttext(Path(cfg["fasttext_path"]), self.vocab,
                                       embedding_dim=cfg["embedding_dim"])
                self.network.embedding.weight.data.copy_(torch.from_numpy(matrix))
                self.coverage = load_fasttext.last_coverage
        if checkpoint:
            module = self.network.head if self.pho else self.network
            module.load_state_dict(torch.load(checkpoint / "weights.pt", map_location="cpu",
                                              weights_only=True))
        self.network.to(self.device)

    def _encode(self, texts):
        limit = self.cfg["max_len"]
        if self.pho:
            return self.tokenizer(list(texts), truncation=True, max_length=limit,
                                  verbose=False)["input_ids"]
        return [[self.vocab.get(w, 1) for w in t.split()[:limit]] or [1] for t in texts]

    def _forward(self, rows, indices):
        seq = [rows[i] for i in indices]
        lengths = [len(row) for row in seq]
        width = max(lengths)
        ids = torch.tensor([list(row) + [self.pad] * (width - len(row)) for row in seq],
                           device=self.device)
        with torch.autocast(self.device.type, enabled=self.amp):
            return self.network(ids, ids.ne(self.pad), lengths)

    @torch.inference_mode()
    def _predict(self, rows):
        self.network.eval()
        out = np.empty((len(rows), len(ASPECTS), len(STATES)), dtype=np.float32)
        size = self.cfg.get("eval_batch_size", self.cfg["batch_size"])
        order = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        for start in range(0, len(rows), size):
            idx = order[start:start + size]
            out[idx] = self._forward(rows, idx).float().softmax(-1).cpu().numpy()
        return validate_probabilities(out, len(rows))

    def predict_proba(self, texts):
        if self.network is None or not len(texts):
            raise ValueError("Cần checkpoint đã nạp và ít nhất một câu.")
        return self._predict(self._encode(texts))

    def fit(self, train, dev):
        cfg = self.cfg
        seed = cfg["seed"]
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self._build(train.texts)
        rows = self._encode(train.texts)
        validation = self._encode(dev.texts)
        labels = torch.as_tensor(train.targets, dtype=torch.long, device=self.device)
        size = cfg["batch_size"]
        epochs = cfg["epochs"]
        steps = math.ceil(len(rows) / size) * epochs
        print(f"{cfg['model_name']} device={self.device}, batches={steps}", flush=True)
        if self.pho:
            from transformers import get_linear_schedule_with_warmup

            params = [{"params": self.network.encoder.parameters(), "lr": cfg["lr"]},
                      {"params": self.network.head.parameters(), "lr": cfg["head_lr"]}]
        else:
            params = self.network.parameters()
        optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"],
                                      foreach=False)
        scheduler = (get_linear_schedule_with_warmup(optimizer, int(steps * cfg["warmup_ratio"]), steps)
                     if self.pho else None)
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        criterion = nn.CrossEntropyLoss()
        best = -1
        self.history = []
        for epoch in range(1, epochs + 1):
            self.network.train()
            order = rng.permutation(len(rows))
            total = torch.zeros((), device=self.device)
            for start in range(0, len(order), size):
                idx = order[start:start + size].tolist()
                optimizer.zero_grad(set_to_none=True)
                logits = self._forward(rows, idx)
                loss = criterion(logits.float().reshape(-1, len(STATES)), labels[idx].flatten())
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scheduler and scaler.get_scale() >= old_scale:
                    scheduler.step()
                total += loss.detach() * len(idx)
            score = evaluate(dev.targets, self._predict(validation))["pair_micro"]["f1"]
            record = dict(epoch=epoch, loss=total.item() / len(rows), dev_pair_f1=score)
            self.history.append(record)
            print(record, flush=True)
            if score > best:
                best = score
                self.best_epoch = epoch
                state = {k: v.detach().to("cpu", copy=True) for k, v in self.network.state_dict().items()}
            elif epoch - self.best_epoch >= cfg["patience"]:
                break
        self.network.load_state_dict(state)

    def save(self, directory):
        directory.mkdir(parents=True)
        if self.pho:
            self.tokenizer.save_pretrained(directory / "encoder")
            self.network.encoder.save_pretrained(directory / "encoder")
        module = self.network.head if self.pho else self.network
        torch.save(module.state_dict(), directory / "weights.pt")
        meta = dict(config=self.cfg, aspects=ASPECTS, states=STATES, vocab=self.vocab,
                    best_epoch=self.best_epoch, history=self.history, coverage=self.coverage)
        (directory / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory, device="auto"):
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if tuple(meta["aspects"]) != ASPECTS or tuple(meta["states"]) != STATES:
            raise ValueError("Thứ tự nhãn checkpoint ABSA sai.")
        obj = cls(dict(meta["config"], device=device))
        obj.vocab = meta["vocab"]
        obj.best_epoch = meta["best_epoch"]
        obj.history = meta["history"]
        obj.coverage = meta["coverage"]
        obj._build(checkpoint=directory)
        return obj
