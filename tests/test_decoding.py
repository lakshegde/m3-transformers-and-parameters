"""Unit tests for decoding/sampling functions."""

import torch

from m3_genai.decoding import (
    apply_temperature,
    apply_top_k,
    apply_top_p,
    save_sampling_comparison_plot,
)


def test_temperature_zero_is_greedy_one_hot() -> None:
    logits = torch.tensor([1.0, 5.0, 2.0])
    probs = apply_temperature(logits, temperature=0.0)
    assert torch.allclose(probs, torch.tensor([0.0, 1.0, 0.0]))


def test_top_k_filters_remaining_tokens() -> None:
    logits = torch.tensor([4.0, 3.0, 2.0, 1.0])
    probs = apply_top_k(logits, k=2)
    assert torch.sum(probs > 0).item() == 2
    assert torch.isclose(probs.sum(), torch.tensor(1.0))


def test_top_p_keeps_nucleus() -> None:
    logits = torch.tensor([5.0, 1.0, 0.0, -2.0])
    probs = apply_top_p(logits, p=0.8)
    assert torch.sum(probs > 0).item() >= 1
    assert torch.isclose(probs.sum(), torch.tensor(1.0))


def test_save_sampling_comparison_plot(tmp_path) -> None:
    logits = torch.tensor([4.0, 3.0, 2.0, 1.0])
    out = save_sampling_comparison_plot(logits, ["a", "b", "c", "d"], tmp_path / "temp.png")
    assert out.exists()
