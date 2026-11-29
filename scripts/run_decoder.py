"""CLI entrypoint to train the Causal Decoder LM and generate text."""

import argparse
from pathlib import Path

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding

from m3_genai.transformer_decoder import TransformerDecoder, train_decoder
from m3_genai.utils import get_torch_device, load_yaml_config, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Causal Decoder LM and generate text.")
    parser.add_argument("--config", type=Path, default=Path("configs/transformer_decoder.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    set_global_seed(int(cfg.get("seed", 42)))
    device = get_torch_device()
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(cfg.get("tokenizer_name", "distilbert-base-cased"))
    raw = load_dataset(cfg.get("dataset_name", "glue"), cfg.get("dataset_config", "sst2"))

    def tokenize_fn(batch: dict) -> dict:
        return tokenizer(batch["sentence"], truncation=True)

    tokenized = raw.map(tokenize_fn, batched=True)
    tokenized = tokenized.remove_columns(["sentence", "idx", "label"])
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    train_loader = DataLoader(
        tokenized["train"],
        shuffle=True,
        batch_size=int(cfg.get("batch_size", 32)),
        collate_fn=collator,
    )

    model = TransformerDecoder(
        vocab_size=tokenizer.vocab_size,
        max_len=tokenizer.model_max_length,
        d_k=int(cfg.get("d_k", 16)),
        d_model=int(cfg.get("d_model", 64)),
        n_heads=int(cfg.get("n_heads", 4)),
        n_layers=int(cfg.get("n_layers", 2)),
        dropout_prob=float(cfg.get("dropout", 0.1)),
    ).to(device)

    epochs = args.epochs if args.epochs is not None else int(cfg.get("epochs", 4))
    train_decoder(
        model=model,
        train_loader=train_loader,
        device=device,
        pad_token_id=int(tokenizer.pad_token_id),
        epochs=epochs,
        learning_rate=float(cfg.get("learning_rate", 5e-4)),
    )

    prompt = str(cfg.get("prompt", "This movie is"))
    prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][:, :-1].to(device)
    out_ids = model.generate(
        prompt_ids, max_new_tokens=int(cfg.get("max_generate_tokens", 20))
    )
    print(f"\nGenerated:\n{tokenizer.decode(out_ids[0], skip_special_tokens=True)}")


if __name__ == "__main__":
    main()
