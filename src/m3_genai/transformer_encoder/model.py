"""Positional Encoding, Encoder Block, and Transformer Encoder classifier."""

import math

import torch
import torch.nn as nn

from .attention import MultiHeadAttention


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 2048, dropout_prob: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout_prob)

        position = torch.arange(max_len).unsqueeze(1)
        exp_term = torch.arange(0, d_model, 2)
        div_term = torch.exp(exp_term * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class EncoderBlock(nn.Module):
    """Transformer Encoder block: Multi-Head Attention + Feed-Forward with LayerNorm."""

    def __init__(self, d_k: int, d_model: int, n_heads: int, dropout_prob: float = 0.1) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mha = MultiHeadAttention(d_k, d_model, n_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout_prob),
        )
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.ln1(x + self.mha(x, x, x, mask))
        x = self.ln2(x + self.ffn(x))
        return self.dropout(x)


class TransformerEncoder(nn.Module):
    """Encoder-only Transformer using the first token ([CLS]) for classification."""

    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        d_k: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        n_classes: int,
        dropout_prob: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout_prob)
        self.blocks = nn.ModuleList(
            [EncoderBlock(d_k, d_model, n_heads, dropout_prob) for _ in range(n_layers)]
        )
        self.ln = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.pos_encoding(self.embedding(x))
        for block in self.blocks:
            x = block(x, mask)
        x = self.ln(x[:, 0, :])
        return self.fc(x)
