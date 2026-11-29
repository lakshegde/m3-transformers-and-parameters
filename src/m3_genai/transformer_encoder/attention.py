"""Bidirectional Multi-Head Self-Attention."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention with optional padding mask."""

    def __init__(self, d_k: int, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_k = d_k
        self.n_heads = n_heads
        self.key = nn.Linear(d_model, d_k * n_heads)
        self.query = nn.Linear(d_model, d_k * n_heads)
        self.value = nn.Linear(d_model, d_k * n_heads)
        self.fc = nn.Linear(d_k * n_heads, d_model)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len_q, _ = q.shape
        seq_len_k = k.shape[1]

        q_proj = self.query(q).view(batch_size, seq_len_q, self.n_heads, self.d_k).transpose(1, 2)
        k_proj = self.key(k).view(batch_size, seq_len_k, self.n_heads, self.d_k).transpose(1, 2)
        v_proj = self.value(v).view(batch_size, seq_len_k, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q_proj, k_proj.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask[:, None, None, :] == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, v_proj)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len_q, self.n_heads * self.d_k
        )
        return self.fc(context)
