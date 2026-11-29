"""Decoding & sampling strategies (temperature, top-k, top-p) and LLM clients."""

from .llm_clients import generate_with_groq
from .sampling import (
    apply_temperature,
    apply_top_k,
    apply_top_p,
    save_sampling_comparison_plot,
)

__all__ = [
    "apply_temperature",
    "apply_top_k",
    "apply_top_p",
    "generate_with_groq",
    "save_sampling_comparison_plot",
]
