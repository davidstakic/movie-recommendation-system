import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class MovieLensDataset(Dataset):
    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)

        self.users = torch.tensor(self.data['userId'].values, dtype=torch.long)
        self.movies = torch.tensor(self.data['movieId'].values, dtype=torch.long)
        self.ratings = torch.tensor(self.data['rating'].values, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            'user': self.users[idx],
            'movie': self.movies[idx],
            'rating': self.ratings[idx]
        }

def get_dataloaders(train_path, val_path, test_path, batch_size=256):
    train_dataset = MovieLensDataset(train_path)
    val_dataset = MovieLensDataset(val_path)
    test_dataset = MovieLensDataset(test_path)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
