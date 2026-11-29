"""Training and evaluation loop for the Transformer Encoder on GLUE SST-2."""

import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_encoder(
    model: nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    device: torch.device,
    epochs: int = 4,
    learning_rate: float = 5e-4,
) -> tuple[list[float], list[float]]:
    """Train and validate the Transformer Encoder classifier."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_losses: list[float] = []
    valid_losses: list[float] = []

    for epoch in range(epochs):
        start = time.time()
        model.train()
        total_train = 0.0
        n_train = 0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_train += loss.item() * input_ids.size(0)
            n_train += input_ids.size(0)

        model.eval()
        total_val = 0.0
        correct = 0
        n_val = 0
        with torch.no_grad():
            for batch in valid_loader:
                input_ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)

                logits = model(input_ids, mask)
                loss = criterion(logits, labels)
                total_val += loss.item() * input_ids.size(0)
                correct += int((logits.argmax(dim=-1) == labels).sum().item())
                n_val += input_ids.size(0)

        t_loss = total_train / max(n_train, 1)
        v_loss = total_val / max(n_val, 1)
        v_acc = 100.0 * correct / max(n_val, 1)
        train_losses.append(t_loss)
        valid_losses.append(v_loss)
        print(
            f"Epoch {epoch + 1}/{epochs} | Train Loss: {t_loss:.4f} | "
            f"Val Loss: {v_loss:.4f} | Val Acc: {v_acc:.2f}% | Time: {time.time() - start:.2f}s"
        )

    return train_losses, valid_losses
