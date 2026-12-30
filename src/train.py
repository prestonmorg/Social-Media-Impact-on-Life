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


# Here is the main function that fits the model and calls the previos train and
# evaluate functions.
def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig|None=None,
    criterion: nn.Module|None=None,
    device: torch.device|None=None,
    verbose: bool=False,
) -> dict[str, list[float]]:
    cfg = config or TrainConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Here we initialize the criterion function that calculates the losses
    # alongside the optimizer and scheduler for training purposes.
    criterion = criterion or nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    # These lines create the folder and file for the checkpoint that will hold
    # the weights which produce the best validation loss.
    checkpoint_file = Path(cfg.checkpoint_path)
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }
    best_val_loss = float("inf")

    # Here is the main training loop where we first call the train and evaluate
    # helper functions that we made earlier.
    for epoch in range(cfg.epochs):
        train_loss, train_acc = train(
          model, train_loader, criterion, optimizer, device, cfg.grad_clip_norm
        )
        val_loss, val_acc = evaluate(
          model, val_loader, criterion, device
        )
        # We can make the scheduler step to adjust the learning rate if needed
        # depending on how the validation loss is behaving.
        scheduler.step(val_loss)

        # We then update all of the losses and accuracies.
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # We can then finally update our new best validation loss if applicable,
        # and then save our new checkpoint at this epoch for future pulling and/or
        # in case interruptions happen during training.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
              {
                  "epoch": epoch,
                  "model_state_dict": model.state_dict(),
                  "val_loss": val_loss,
                  "vall_acc": val_acc,
              },
              checkpoint_file,
            )

        if verbose:
            print(
                f"Epoch {epoch+1:02d}/{cfg.epochs:02d} | "
                f"Training Loss = {train_loss: .4f}, Training Acc = {train_acc: .4f} | "
                f"Validation Loss = {val_loss: .4f}, Validation Acc = {val_acc: .4f}"
            )

    return history
