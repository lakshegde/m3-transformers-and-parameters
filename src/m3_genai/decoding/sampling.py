"""Pure PyTorch sampling probability transforms: temperature, top-k, and top-p."""

from pathlib import Path

import matplotlib
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def apply_temperature(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Scale logits by temperature and return softmax probabilities (one-hot if T == 0)."""
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if temperature == 0.0:
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, torch.argmax(logits, dim=-1, keepdim=True), 1.0)
        return probs
    return F.softmax(logits / temperature, dim=-1)


def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep only the top-k highest logits, mask the rest to -inf, and return probabilities."""
    if k <= 0:
        raise ValueError("k must be >= 1")
    k = min(k, logits.size(-1))
    top_vals, _ = torch.topk(logits, k, dim=-1)
    cutoff = top_vals[..., -1, None]
    filtered = logits.masked_fill(logits < cutoff, float("-inf"))
    return F.softmax(filtered, dim=-1)


def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus sampling: keep smallest token set whose cumulative probability >= p."""
    if not (0.0 < p <= 1.0):
        raise ValueError("p must be in (0, 1]")
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

    sorted_indices_to_remove = cumulative_probs > p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = False

    filtered_sorted = sorted_logits.masked_fill(sorted_indices_to_remove, float("-inf"))
    restored = torch.empty_like(logits).scatter_(-1, sorted_indices, filtered_sorted)
    return F.softmax(restored, dim=-1)


def save_sampling_comparison_plot(
    logits: torch.Tensor,
    token_labels: list[str],
    output_path: str | Path,
    temperatures: list[float] | None = None,
) -> Path:
    """Save a comparison bar chart of top-token probabilities across temperatures."""
    temps = temperatures or [0.1, 0.6, 1.0, 1.2]
    top_idx = torch.topk(logits, min(10, logits.size(-1))).indices.tolist()
    labels = [token_labels[i] for i in top_idx]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(labels))
    width = 0.8 / len(temps)
    for idx, t in enumerate(temps):
        probs = apply_temperature(logits, t)[top_idx].tolist()
        offsets = [pos + idx * width for pos in x]
        ax.bar(offsets, probs, width=width, label=f"T={t}")

    ax.set_xticks([pos + width * (len(temps) - 1) / 2 for pos in x])
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Probability")
    ax.set_title("Effect of Temperature on Next-Token Probabilities")
    ax.legend()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
