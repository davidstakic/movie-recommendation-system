"""
train_ncf.py

Training and evaluation functions for the Neural Collaborative Filtering (NCF) model.
Includes RMSE tracking, checkpoint saving, and validation monitoring.
"""

import torch
import torch.optim as optim
import torch.nn as nn
from sklearn.metrics import mean_squared_error
from math import sqrt


def train_ncf(model, train_loader, val_loader, epochs=10, lr=0.001, device=None, weight_decay=1e-5):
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
    epochs : int, optional
        Number of training epochs (default: 10)
    lr : float, optional
        Learning rate for Adam optimizer (default: 0.001)
    device : str, optional
        Device to run on ("cuda" or "cpu")
    weight_decay : float, optional
        L2 regularization factor (default: 1e-5)
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss(reduction="sum")

    best_val_rmse = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss, train_count = 0.0, 0

        for batch in train_loader:
            user = batch["user"].to(device)
            movie = batch["movie"].to(device)
            rating = batch["rating"].to(device)

            optimizer.zero_grad()
            preds = model(user, movie).float()

            loss = criterion(preds, rating)
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()
            train_count += user.size(0)

        train_rmse = (total_train_loss / train_count) ** 0.5

        model.eval()
        total_val_loss, val_count = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                user = batch["user"].to(device)
                movie = batch["movie"].to(device)
                rating = batch["rating"].to(device)
                preds = model(user, movie).float()
                vloss = criterion(preds, rating)
                total_val_loss += vloss.item()
                val_count += user.size(0)

        val_rmse = (total_val_loss / val_count) ** 0.5

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            torch.save(model.state_dict(), "best_model.pth")

        print(f"Epoch {epoch}/{epochs}  |  Train RMSE: {train_rmse:.4f}  |  Val RMSE: {val_rmse:.4f}")


def evaluate_ncf(model, data_loader, device):
    """
    Evaluate a trained NCF model on a dataset and return RMSE.
    """
    model.eval()
    preds, targets = [], []

    with torch.no_grad():
        for batch in data_loader:
            user = batch["user"].to(device)
            movie = batch["movie"].to(device)
            rating = batch["rating"].to(device)

            output = model(user, movie)
            preds.extend(output.cpu().numpy())
            targets.extend(rating.cpu().numpy())

    rmse = sqrt(mean_squared_error(targets, preds))
    return rmse
