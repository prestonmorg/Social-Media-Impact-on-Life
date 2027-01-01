from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, f1_score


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
    model,
    loader,
    criterion,
    optimizer,
    device,
    grad_clip_norm=1.0,
) -> tuple[float, float]:
    """
    Run one training epoch over the PyTorch tabular DataLoader.

    Parameters
    ----------
    model : torch.nn.Module
      Tabular neural network accepting numerical and categorical embedding
      inputs.
    loader : DataLoader
      Training ``DataLoader`` yielding ``(features, targets)`` batches where
      ``features`` contains ``"num"`` and ``"cat"`` tensors.
    optimizer : torch.optim.Optimizer
      Optimizer used to update trainable model parameters.
    criterion : torch.nn.Module
      Loss function (for example, ``nn.CrossEntropyLoss()``).
    device : torch.device
      Target compute device (CPU or CUDA) for tensors and model execution.
    grad_clip_norm : float or None, default=1.0
      Maximum L2 gradient norm passed to ``clip_grad_norm_`` after
      ``backward()`` and before ``optimizer.step()``. Set to ``None`` to
      disable gradient clipping

    Returns
    -------
    epoch_loss : float
      Mean training loss across all samples in ``loader``.
    epoch_acc : float
      Overall training classification accuracy in ``[0.0, 1.0]``.
    """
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
    model,
    loader,
    criterion,
    device,
) -> tuple[float, float]:
    """
    Evaluate the PyTorch model on a validation or test DataLoader without gradients.

    Parameters
    ----------
    model : torch.nn.Module
      Tabular neural network to evaluate in ``eval()`` mode.
    loader : DataLoader
      Evaluation ``DataLoader`` (typically with ``shuffle=False``) yielding
      ``(features, targets)`` batches.
    criterion : torch.nn.Module
      Loss function used to compute average evaluation loss.
    device : torch.device
      Target compute device (CPU or CUDA) for tensors and model execution.

    Returns
    -------
    eval_loss : float
      Mean evaluation loss across all samples in ``loader``.
    eval_acc : float
      Overall evaluation classification accuracy in ``[0.0, 1.0]``.
    """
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
    model,
    train_loader,
    val_loader,
    config=TrainConfig(),
    optimizer=torch.optim.AdamW,
    criterion=nn.CrossEntropyLoss(),
    device,
    verbose: bool=False,
) -> dict[str, list[float]]:
    """
    Train a PyTorch model across multiple epochs and save the best checkpoint.

    Parameters
    ----------
    model : torch.nn.Module
      Tabular neural network initialized with ``num_col_count`` and
      ``cat_cardinalities``.
    train_loader : DataLoader
      Training ``DataLoader`` for the inner training split.
    val_loader : DataLoader
      Validation ``DataLoader`` used to track generalization and select the
      saved checkpoint.
    config : TrainConfit, default=TrainConfig()
      TrainConfig used to initialize training parameters such as epochs, learning
      rate, etc.
    optimizer : torch.optim.Optimizer, default=torch.optim.AdamW
      Optimizer used during training epochs.
    criterion : torch.nn.Module, default=nn.CrossEntropyLoss()
      Classification loss function.
    device : torch.device
      Target compute device (CPU or CUDA).
    verbose : bool, default=False
      Optional parameter that determines if losses and accuracies are printed for
      each epoch.

    Returns
    -------
    history : dict[str, list[float]]
      Epoch-by-epoch metric lists with keys ``"train_loss"``,
      ``"train_acc"``, ``"val_loss"``, and ``"val_acc"``.
    """
    cfg = config
    device = device
    model = model.to(device)

    # Here we initialize the criterion function that calculates the losses
    # alongside the optimizer and scheduler for training purposes.
    criterion = criterion
    optimizer = optimizer(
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

# This is a helper function that takes the best checkpoint of our model that we've
# saved in our previous fit function, and evaluates the F1 and accuracy scores
# for that checkpoint to compare against other sci-kit learn models.
@torch.no_grad()
def evaluate_pytorch_metrics(
    model,
    val_loader,
    device,
    checkpoint_path=None,
    model_name: str="pytorch_nn"
) -> tuple[dict, np.ndarray, np.ndarray]:
    """
    Evaluate a PyTorch model using scikit-learn metrics.

    Parameters
    ----------
    model : torch.nn.Module
      Tabular neural network initialized with ``num_col_count`` and
      ``cat_cardinalities``.
    val_loader : DataLoader
      Validation ``DataLoader`` used to track generalization and select the
      saved checkpoint.
    device : torch.device
      Target compute device (CPU or CUDA).
    checkpoint_path : str or Path or None, default=None
      Optional path to a saved checkpoint file. When provided, weights are
      loaded (supporting either a ``"model_state_dict"`` entry or a raw
      state dictionary) before running inference.
    model_name : str, default="pytorch_nn"
      Name of the model we are evaluating to help return in the dictionary.

    Returns
    -------
    metrics : dict
      Summary dictionary with keys ``"model"``, ``"val_macro_f1"``,
      ``"val_weighted_f1"``, and ``"val_acc"``.
    y_true : np.ndarray
      Concatenated ground-truth integer class labels with shape ``(N,)``.
    y_pred : np.ndarray
      Concatenated predicted class indices from ``argmax(dim=1)`` with shape
      ``(N,)``.
    """
    # This is to check if we have a pre-set checkpoint we want to run the scores
    # on.
    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict)

    model.to(device)
    model.eval()

    all_preds = []
    all_targets = []

    # We then run the model using the batches from the loader.
    for features, targets in loader:
        num_x = features["num"].to(device)
        cat_x = features["cat"].to(device)

        logits = model(num_x, cat_x)
        preds = logits.argmax(dim=1).cpu().numpy()

        all_preds.append(preds)
        all_targets.append(targets.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)

    # We can then finally calculate the metrics to compare against the sci-kit
    # learn models.
    metrics = {
        "model": model_name,
        "val_macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "val_weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "val_acc": accuracy_score(y_true, y_pred),
    }

    return metrics, y_true, y_pred
