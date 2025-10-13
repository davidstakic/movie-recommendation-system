from ncf import NCF
from train_ncf import train_ncf, evaluate_ncf
from movie_lens_dataset import get_dataloaders
from baseline_predict import baseline_predict
from preprocess import prepare_data
from knn_predict import knn_predict
from svd_predict import svd_predict
from evaluation import precision_recall_at_k_model
import torch
import pandas as pd
import os
import json


def get_top_k_recommendations(model, user_id, all_movie_ids, rated_movies, device, k=10):
    """
    Returns the top-k recommended movies for a given user that the user has not rated yet.
    """
    model.eval()
    user_tensor = torch.tensor([user_id] * len(all_movie_ids), dtype=torch.long).to(device)
    movie_tensor = torch.tensor(all_movie_ids, dtype=torch.long).to(device)

    with torch.no_grad():
        preds = model(user_tensor, movie_tensor).cpu().numpy()

    preds_df = pd.DataFrame({
        "movie_id": all_movie_ids,
        "pred_rating": preds
    })
    preds_df = preds_df[~preds_df["movie_id"].isin(rated_movies)]
    top_k = preds_df.sort_values(by="pred_rating", ascending=False).head(k)
    return top_k


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}")

    print("◌ Preparing MovieLens 100K dataset")
    num_users, num_movies = prepare_data()

    train_csv = os.path.join("processed", "train.csv")
    val_csv = os.path.join("processed", "val.csv")
    test_csv = os.path.join("processed", "test.csv")

    train_loader, val_loader, test_loader = get_dataloaders(train_csv, val_csv, test_csv)
    print("✔ Data successfully loaded.")

    model = NCF(num_users=num_users, num_movies=num_movies, embedding_dim=64)
    model.to(device)

    print("◌ Training Neural Collaborative Filtering (NCF) model")
    train_ncf(model, train_loader, val_loader, epochs=20, lr=0.001, device=device)
    print("✔ Training complete. Best model saved as best_model.pth.")

    print("\n◌ Evaluating baseline methods (Baseline, kNN, SVD)")
    rmse_baseline = baseline_predict("processed/train.csv", "processed/test.csv")
    rmse_knn = knn_predict("processed/train.csv", "processed/test.csv")
    rmse_svd = svd_predict("processed/train.csv", "processed/test.csv")

    rmse_ncf = evaluate_ncf(model, test_loader, device)

    print("\nModel comparison (RMSE on test set):")
    print("--------------------------------------")
    print(f"Baseline: {rmse_baseline:.4f}")
    print(f"kNN:      {rmse_knn:.4f}")
    print(f"SVD:      {rmse_svd:.4f}")
    print(f"NCF:      {rmse_ncf:.4f}")
    print("--------------------------------------")

    print("\n◌ Evaluating NCF model with Precision@K and Recall@K")

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    user_ids = train_df["userId"].unique()
    item_ids = train_df["movieId"].unique()

    precision_at_k, recall_at_k = precision_recall_at_k_model(
        model=model,
        train_df=train_df,
        test_df=test_df,
        user_ids=user_ids,
        item_ids=item_ids,
        k=10,
        threshold=4.0,
        device=device
    )

    print("\nPrecision@10 and Recall@10 for NCF model:")
    print("------------------------------------------")
    print(f"Precision@10: {precision_at_k:.4f}")
    print(f"Recall@10:    {recall_at_k:.4f}")
    print("------------------------------------------")

    model.load_state_dict(torch.load("best_model.pth", map_location=device))
    model.to(device)

    with open("processed/movie_mapping.json") as f:
        movie_mapping = json.load(f)
    movie_mapping = {int(v): int(k) for k, v in movie_mapping.items()}  # invert mapping

    movie_path = "data/ml-100k/u.item"
    movies_df = pd.read_csv(movie_path, sep="|", header=None, encoding="ISO-8859-1")
    movies_df = movies_df[[0, 1]]
    movies_df.columns = ['movie_id', 'title']

    all_movie_ids = list(movie_mapping.keys())  # these are 0..num_movies-1

    ratings_path = "data/ml-100k/u.data"
    ratings_df = pd.read_csv(ratings_path, sep="\t", header=None)
    ratings_df.columns = ['user_id', 'movie_id', 'rating', 'timestamp']

    print("Enter a user_id to generate personalized recommendations:")
    while True:
        try:
            user_id = int(input(f"\nEnter user_id (0 - {num_users - 1}): "))
            if user_id < 0 or user_id >= num_users:
                print("Invalid user_id. Try again.")
                continue
            break
        except ValueError:
            print("Input must be a number. Try again.")

    rated_movies = pd.read_csv("processed/train.csv")
    rated_movies = rated_movies[rated_movies["userId"] == user_id]["movieId"].tolist()

    print("\n◌ Generating recommendations\n")
    top_k = get_top_k_recommendations(model, user_id, all_movie_ids, rated_movies, device, k=10)

    print(f"Top 10 recommendations for user {user_id}:")
    print("----------------------------------------------")
    for i, row in enumerate(top_k.itertuples(), 1):
        original_id = movie_mapping[row.movie_id]  # convert back to original id
        title = movies_df[movies_df['movie_id'] == original_id]['title'].values[0]
        print(f"{i}. {title}  (predicted rating: {row.pred_rating:.2f})")

    print("\n✔ Program finished successfully.\n")


if __name__ == "__main__":
    main()
