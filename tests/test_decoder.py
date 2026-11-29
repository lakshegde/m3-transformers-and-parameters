"""Unit tests for the Causal Transformer Decoder."""

import torch

from m3_genai.transformer_decoder import TransformerDecoder


def test_decoder_forward_and_generate() -> None:
    model = TransformerDecoder(
        vocab_size=100,
        max_len=32,
        d_k=8,
        d_model=16,
        n_heads=2,
        n_layers=2,
        dropout_prob=0.0,
    )
    x = torch.randint(0, 100, (2, 8))
    logits = model(x)
    assert logits.shape == (2, 8, 100)

    out = model.generate(x[:, :3], max_new_tokens=5)
    assert out.shape == (2, 8)
