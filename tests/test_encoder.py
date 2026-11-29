"""Unit tests for the Transformer Encoder."""

import torch

from m3_genai.transformer_encoder import TransformerEncoder


def test_encoder_forward_and_padding_mask() -> None:
    model = TransformerEncoder(
        vocab_size=100,
        max_len=32,
        d_k=8,
        d_model=16,
        n_heads=2,
        n_layers=2,
        n_classes=2,
        dropout_prob=0.0,
    )
    x = torch.randint(0, 100, (3, 10))
    mask = torch.ones((3, 10), dtype=torch.long)
    mask[:, -2:] = 0
    logits = model(x, mask)
    assert logits.shape == (3, 2)
