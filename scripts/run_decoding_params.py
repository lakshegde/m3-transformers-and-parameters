"""CLI demo for LLM decoding parameters (temperature, top-k, top-p) and optional Groq API."""

import argparse
from pathlib import Path

import torch

from m3_genai.decoding import (
    apply_temperature,
    apply_top_k,
    apply_top_p,
    generate_with_groq,
    save_sampling_comparison_plot,
)
from m3_genai.utils import load_yaml_config, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Explore LLM decoding & sampling parameters.")
    parser.add_argument("--config", type=Path, default=Path("configs/model_parameters.yaml"))
    parser.add_argument("--use-groq", action="store_true", help="Also run prompt via Groq API.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_global_seed(int(cfg.get("seed", 42)))

    # Illustrative next-token logits over 10 candidate tokens
    tokens = [
        "attention",
        "scaling",
        "training",
        "models",
        "vectors",
        "weights",
        "loss",
        "layer",
        "token",
        "norm",
    ]
    logits = torch.tensor([5.2, 4.4, 3.8, 3.1, 2.5, 2.0, 1.5, 1.1, 0.7, 0.2])

    for t in cfg.get("temperatures", [0.1, 0.6, 1.0, 1.2]):
        probs = apply_temperature(logits, float(t))
        print(f"Temperature={t:<4} -> top-3 probs: {[round(p, 4) for p in probs[:3].tolist()]}")

    for k in cfg.get("top_k_values", [2, 4]):
        probs = apply_top_k(logits, int(k))
        nonzero = int((probs > 0).sum().item())
        print(f"Top-k={k:<4} -> active tokens: {nonzero}")

    for p in cfg.get("top_p_values", [0.5, 0.8]):
        probs = apply_top_p(logits, float(p))
        nonzero = int((probs > 0).sum().item())
        print(f"Top-p={p:<4} -> nucleus size: {nonzero}")

    plot_file = Path(cfg.get("artifacts_dir", "artifacts/decoding")) / "temperature_comparison.png"
    out_plot = save_sampling_comparison_plot(
        logits=logits,
        token_labels=tokens,
        output_path=plot_file,
        temperatures=list(cfg.get("temperatures", [0.1, 0.6, 1.0, 1.2])),
    )
    print(f"Saved temperature comparison plot to {out_plot}")

    if args.use_groq:
        reply = generate_with_groq(
            prompt=str(cfg.get("prompt", "Hello")),
            model=str(cfg.get("groq_model_id", "llama-3.1-8b-instant")),
            max_tokens=int(cfg.get("max_new_tokens", 128)),
        )
        print(f"\nGroq Response:\n{reply}")


if __name__ == "__main__":
    main()
