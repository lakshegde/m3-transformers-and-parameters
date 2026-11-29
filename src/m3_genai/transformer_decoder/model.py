"""Causal Decoder Block and Decoder-only Transformer Language Model."""

import torch
import torch.nn as nn

from m3_genai.transformer_encoder.model import PositionalEncoding

from .attention import CausalSelfAttention


class DecoderBlock(nn.Module):
    """Causal Transformer Decoder block."""

    def __init__(
        self, d_k: int, d_model: int, n_heads: int, max_len: int, dropout_prob: float = 0.1
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mha = CausalSelfAttention(d_k, d_model, n_heads, max_len)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout_prob),
        )
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.ln1(x + self.mha(x, x, x, pad_mask))
        x = self.ln2(x + self.ffn(x))
        return self.dropout(x)


class TransformerDecoder(nn.Module):
    """Decoder-only Transformer (GPT-style) for next-token prediction."""

    def __init__(
        self,
        vocab_size: int,
        max_len: int,
        d_k: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        dropout_prob: float = 0.1,
    ) -> None:
        super().__init__()
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout_prob)
        self.blocks = nn.ModuleList(
            [DecoderBlock(d_k, d_model, n_heads, max_len, dropout_prob) for _ in range(n_layers)]
        )
        self.ln = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.pos_encoding(self.embedding(x))
        for block in self.blocks:
            x = block(x, pad_mask)
        return self.fc(self.ln(x))

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 20,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Autoregressively generate tokens from an initial prompt tensor."""
        self.eval()
        generated = input_ids
        for _ in range(max_new_tokens):
            cond = generated[:, -self.max_len :]
            logits = self(cond)[:, -1, :] / max(temperature, 1e-6)
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            generated = torch.cat([generated, next_token], dim=1)
        return generated
