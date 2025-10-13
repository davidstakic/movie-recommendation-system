"""
train_ncf.py
-------------
Training and evaluation functions for the Neural Collaborative Filtering (NCF) model.
Includes RMSE tracking, checkpoint saving, and early stopping.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


def train_ncf(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    epochs: int = 10,
    lr: float = 0.001,
    device: str | None = None,
    weight_decay: float = 1e-5,
    patience: int = 5
) -> None:

    """
    Train the NCF model using MSE loss and evaluate on the validation set each epoch.

    Parameters
    ----------
    model : torch.nn.Module
        The NCF model to train.
    train_loader : DataLoader
        Dataloader for training data.
    val_loader : DataLoader
        Dataloader for validation data.
    epochs : int
        Number of training epochs (default: 10)
    lr : float
        Learning rate for AdamW optimizer (default: 0.001)
    device : str
        Device to run on ("cuda" or "cpu")
    weight_decay : float
        L2 regularization factor (default: 1e-5)
    patience : int
        Number of epochs to wait for improvement before early stopping (default: 5)
    """

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss(reduction="sum")
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=0.5, patience=2)

    best_val_rmse = float("inf")
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        count = 0

        for batch in train_loader:
            user = batch["user"].to(device)
            movie = batch["movie"].to(device)
            rating = batch["rating"].to(device).float()
            rating_norm = (rating - 1.0) / 4.0

            optimizer.zero_grad()
            preds = model(user, movie)
            loss = criterion(preds, rating_norm)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * user.size(0)
            count += user.size(0)

        train_rmse = np.sqrt(total_loss / count) * 4.0

        val_rmse = evaluate_ncf(model, val_loader, device)

        print(f"Epoch {epoch}/{epochs} | Train RMSE: {train_rmse:.4f} | Val RMSE: {val_rmse:.4f}")

        scheduler.step(val_rmse)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save(model.state_dict(), "best_model.pth")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break


def evaluate_ncf(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: str
) -> float:

    """
    Evaluate a trained NCF model on a dataset and return RMSE.
    """
    
    model.eval()
    preds, targets = [], []

    with torch.no_grad():
        for batch in data_loader:
            user = batch["user"].to(device)
            movie = batch["movie"].to(device)
            rating = batch["rating"].to(device).float()
            targets.extend(rating.cpu().numpy())

            output = model(user, movie)
            preds.extend(output.cpu().numpy())

    preds = np.array(preds) * 4.0 + 1.0
    targets = np.array(targets)

    rmse = np.sqrt(np.mean((preds - targets) ** 2))
    return rmse
