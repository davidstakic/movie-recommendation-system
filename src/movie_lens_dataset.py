"""
movie_lens_dataset.py
----------------------
Simple PyTorch Dataset and DataLoader setup
for MovieLens-style CSV files (userId, movieId, rating).
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd


class MovieLensDataset(Dataset):

    """Basic MovieLens dataset wrapper for PyTorch."""

    def __init__(self, csv_path: str) -> None:
        data = pd.read_csv(csv_path)
        self.users = torch.tensor(data["userId"].values, dtype=torch.long)
        self.movies = torch.tensor(data["movieId"].values, dtype=torch.long)
        self.ratings = torch.tensor(data["rating"].values, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "user": self.users[idx],
            "movie": self.movies[idx],
            "rating": self.ratings[idx],
        }


def get_dataloaders(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    batch_size: int = 256
) -> tuple[DataLoader, DataLoader, DataLoader]:
    
    """
    Create train, validation, and test DataLoaders.

    Parameters
    ----------
    train_csv, val_csv, test_csv : str
        Paths to CSV files (columns: userId, movieId, rating)
    batch_size : int, optional
        Number of samples per batch (default = 256)
    """

    train_ds = MovieLensDataset(train_csv)
    val_ds = MovieLensDataset(val_csv)
    test_ds = MovieLensDataset(test_csv)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
