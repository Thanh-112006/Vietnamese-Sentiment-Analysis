"""Encoders ABSA và attention độc lập cho mỗi khía cạnh."""
import sys
from contextlib import nullcontext

import torch
from torch import nn

from sentiment.absa.data import ASPECTS, STATES


class AspectHead(nn.Module):
    """Mỗi khía cạnh học cách chọn token và phân loại bốn trạng thái."""

    def __init__(self, width, dropout):
        super().__init__()
        self.attention = nn.Linear(width, len(ASPECTS), bias=False)
        self.dropout = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.empty(len(ASPECTS), width, len(STATES)))
        self.bias = nn.Parameter(torch.zeros(len(ASPECTS), len(STATES)))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, hidden, mask):
        scores = self.attention(hidden).transpose(1, 2)
        alpha = scores.masked_fill(~mask[:, None, :], -torch.inf).softmax(dim=-1)
        context = self.dropout(torch.bmm(alpha, hidden))
        return torch.einsum("bah,ahc->bac", context, self.weight) + self.bias


class BiLSTMEncoder(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, cfg["embedding_dim"], padding_idx=0)
        self.lstm = nn.LSTM(
            cfg["embedding_dim"], cfg["hidden_size"], num_layers=cfg["num_layers"],
            batch_first=True, bidirectional=True,
            dropout=cfg["dropout"] if cfg["num_layers"] > 1 else 0.0,
        )
        self.head = AspectHead(2 * cfg["hidden_size"], cfg["dropout"])

    def forward(self, ids, mask, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            self.embedding(ids), lengths, batch_first=True, enforce_sorted=False
        )
        # PyTorch 2.11/cu128 trên Windows có thể lỗi khi thoát sau khi dùng cuDNN RNN.
        guard = (torch.backends.cudnn.flags(enabled=False)
                 if ids.is_cuda and sys.platform == "win32" else nullcontext())
        with guard:
            output, _ = self.lstm(packed)
        hidden, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        return self.head(hidden, mask)


class PhoBERTEncoder(nn.Module):
    def __init__(self, encoder, dropout):
        super().__init__()
        self.encoder = encoder
        self.head = AspectHead(encoder.config.hidden_size, dropout)

    def forward(self, ids, mask, lengths):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.head(hidden, mask)
