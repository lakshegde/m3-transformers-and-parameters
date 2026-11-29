"""CLI entrypoint to train and evaluate the Transformer Encoder on GLUE SST-2."""

import argparse
from pathlib import Path

from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding

from m3_genai.transformer_encoder import TransformerEncoder, train_encoder
from m3_genai.utils import get_torch_device, load_yaml_config, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Transformer Encoder on GLUE SST-2.")
    parser.add_argument("--config", type=Path, default=Path("configs/transformer_encoder.yaml"))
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
    tokenized = tokenized.remove_columns(["sentence", "idx"]).rename_column("label", "labels")
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    batch_size = int(cfg.get("batch_size", 32))
    train_loader = DataLoader(
        tokenized["train"], shuffle=True, batch_size=batch_size, collate_fn=collator
    )
    valid_loader = DataLoader(tokenized["validation"], batch_size=batch_size, collate_fn=collator)

    model = TransformerEncoder(
        vocab_size=tokenizer.vocab_size,
        max_len=tokenizer.model_max_length,
        d_k=int(cfg.get("d_k", 16)),
        d_model=int(cfg.get("d_model", 64)),
        n_heads=int(cfg.get("n_heads", 4)),
        n_layers=int(cfg.get("n_layers", 2)),
        n_classes=int(cfg.get("n_classes", 2)),
        dropout_prob=float(cfg.get("dropout", 0.1)),
    ).to(device)

    epochs = args.epochs if args.epochs is not None else int(cfg.get("epochs", 4))
    train_encoder(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        epochs=epochs,
        learning_rate=float(cfg.get("learning_rate", 5e-4)),
    )


if __name__ == "__main__":
    main()
