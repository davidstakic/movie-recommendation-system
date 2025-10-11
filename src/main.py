from ncf import NCF
from train_ncf import train_ncf
from movie_lens_dataset import get_dataloaders

if __name__ == "__main__":
    num_users = 943
    num_movies = 1682

    train_loader, val_loader, test_loader = get_dataloaders("train.csv", "val.csv", "test.csv", batch_size=256)

    model = NCF(num_users=num_users, num_movies=num_movies, embedding_dim=32)
    train_ncf(model, train_loader, val_loader, epochs=10, lr=0.001)
