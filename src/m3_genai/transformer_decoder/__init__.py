"""Causal Decoder-only Transformer (GPT-style) from scratch in PyTorch."""

from .attention import CausalSelfAttention
from .model import DecoderBlock, TransformerDecoder
from .train import train_decoder

__all__ = [
    "CausalSelfAttention",
    "DecoderBlock",
    "TransformerDecoder",
    "train_decoder",
]
