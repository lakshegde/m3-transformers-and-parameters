"""Causal Language Modeling training loop (shifted next-token prediction)."""

import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_decoder(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    pad_token_id: int,
    epochs: int = 4,
    learning_rate: float = 5e-4,
) -> list[float]:
    """Train the causal decoder with shifted next-token cross-entropy loss."""
    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses: list[float] = []

    for epoch in range(epochs):
        start = time.time()
        model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)

            inputs = input_ids[:, :-1]
            targets = input_ids[:, 1:]
            pad_mask = mask[:, :-1]

            optimizer.zero_grad()
            logits = model(inputs, pad_mask)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        losses.append(avg_loss)
        print(
            f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f} | Time: {time.time() - start:.2f}s"
        )

    return losses
