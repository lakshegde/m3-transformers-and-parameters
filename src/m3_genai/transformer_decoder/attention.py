"""Causal Multi-Head Self-Attention with lower-triangular lookahead mask."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Masked multi-head self-attention preventing tokens from attending to future positions."""

    def __init__(self, d_k: int, d_model: int, n_heads: int, max_len: int) -> None:
        super().__init__()
        self.d_k = d_k
        self.n_heads = n_heads
        self.key = nn.Linear(d_model, d_k * n_heads)
        self.query = nn.Linear(d_model, d_k * n_heads)
        self.value = nn.Linear(d_model, d_k * n_heads)
        self.fc = nn.Linear(d_k * n_heads, d_model)

        cm = torch.tril(torch.ones(max_len, max_len))
        self.register_buffer("causal_mask", cm.view(1, 1, max_len, max_len))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = q.shape

        q_proj = self.query(q).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        k_proj = self.key(k).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        v_proj = self.value(v).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q_proj, k_proj.transpose(-2, -1)) / math.sqrt(self.d_k)
        if pad_mask is not None:
            scores = scores.masked_fill(pad_mask[:, None, None, :] == 0, float("-inf"))
        scores = scores.masked_fill(
            self.causal_mask[:, :, :seq_len, :seq_len] == 0, float("-inf")
        )

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, v_proj)
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.n_heads * self.d_k
        )
        return self.fc(context)
