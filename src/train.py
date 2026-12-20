from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# Config dataclass for our training functions and training calls.
@dataclass
class TrainConfig:
    epochs: int=25
    lr: float=1e-3
    weight_decay: float=1e-4
    checkpoint_path: str="checkpoints/best_model.pt"
    grad_clip_norm: float|None=1.0


# Here is the main training function only done one epoch at a time to call in the
# later fit function.
def train(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: float|None=1.0,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    # Usual batch loading for our features and targets.
    for features, targets in loader:
        x_num = features["num"].to(device)
        x_cat = features["cat"].to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        logits = model(x_num, x_cat)
        loss = criterion(logits, targets)
        loss.backward()

        # Here we clip the gradients if there is a parameter given.
        if grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)

        optimizer.step()

        # We calculate and return the training loss and accuracy for the epoch.
        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return total_loss/total, correct/total


# Here is the main evaluate function that we will use to test the model being
# trained. The general format is extremely similar to the train function above.
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    # Usual batch loading for our features and targets.
    for features, targets in loader:
        x_num = features["num"].to(device)
        x_cat = features["cat"].to(device)
        targets = targets.to(device)

        logits = model(x_num, x_cat)
        loss = criterion(logits, targets)

        # We calculate and return the testing loss and accuracy for the epoch.
        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return total_loss/total, correct/total
