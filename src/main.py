from ncf import NCF
from train_ncf import train_ncf, evaluate_ncf
from movie_lens_dataset import get_dataloaders
from preprocess import prepare_data
from evaluation import precision_recall_at_k_model, precision_recall_at_k_baseline
from baseline import global_mean_baseline, svd_baseline, knn_baseline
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

    preds = preds * 4.0 + 1.0

    preds_df = pd.DataFrame({
        "movie_id": all_movie_ids,
        "pred_rating": preds
    })
    preds_df = preds_df[~preds_df["movie_id"].isin(rated_movies)]
    top_k = preds_df.sort_values(by="pred_rating", ascending=False).head(k)
    return top_k


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}\n")

    num_users, num_movies = prepare_data()

    train_csv = os.path.join("processed", "train.csv")
    val_csv = os.path.join("processed", "val.csv")
    test_csv = os.path.join("processed", "test.csv")

    train_loader, val_loader, test_loader = get_dataloaders(train_csv, val_csv, test_csv)
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    user_ids = train_df["userId"].unique()
    item_ids = train_df["movieId"].unique()
    print("✔ Data successfully loaded.\n")

    print("Training Neural Collaborative Filtering (NCF) model...")
    ncf_model = NCF(num_users=num_users, num_movies=num_movies, embedding_dim=64).to(device)
    train_ncf(ncf_model, train_loader, val_loader, epochs=20, lr=0.001, device=device)
    ncf_model.load_state_dict(torch.load("best_model.pth", map_location=device))
    ncf_model.to(device)
    print("✔ NCF training complete.\n")

    k = 0
    print("Enter the value of K for top-K recommendations:")
    while True:
        try:
            k = int(input("K (e.g., 5, 10, 20): "))
            if k > 0:
                break
            print("K must be a positive integer. Try again.")
        except ValueError:
            print("Input must be a number. Try again.")

    print("\nEvaluating NCF model...")
    rmse_ncf = evaluate_ncf(ncf_model, test_loader, device)
    prec_ncf, rec_ncf = precision_recall_at_k_model(
        model=ncf_model,
        train_df=train_df,
        test_df=test_df,
        user_ids=user_ids,
        item_ids=item_ids,
        k=k,
        threshold=4.0,
        device=device
    )
    print(f"NCF Results -> RMSE: {rmse_ncf:.4f}, Precision@{k}: {prec_ncf:.4f}, Recall@{k}: {rec_ncf:.4f}\n")

    rmse_global, global_mean = global_mean_baseline(train_df, test_df)
    predict_fn_global = lambda u, i: global_mean
    prec_global, rec_global = precision_recall_at_k_baseline(
        predict_fn_global, train_df, test_df, user_ids, item_ids, k
    )

    rmse_svd, svd_algo = svd_baseline(train_df, test_df)
    predict_fn_svd = lambda u, i: svd_algo.predict(u, i).est
    prec_svd, rec_svd = precision_recall_at_k_baseline(
        predict_fn_svd, train_df, test_df, user_ids, item_ids, k
    )

    rmse_knn, knn_algo = knn_baseline(train_df, test_df)
    predict_fn_knn = lambda u, i: knn_algo.predict(u, i).est
    prec_knn, rec_knn = precision_recall_at_k_baseline(
        predict_fn_knn, train_df, test_df, user_ids, item_ids, k
    )

    print("\nComparison of Recommender Models:")
    print("--------------------------------------------------------")
    print(f"{'Model':<15} {'RMSE':<10} {f'Precision@{k}':<15} {f'Recall@{k}':<10}")
    print("--------------------------------------------------------")
    print(f"{'NCF':<15} {rmse_ncf:<10.4f} {prec_ncf:<15.4f} {rec_ncf:<10.4f}")
    print(f"{'Global Mean':<15} {rmse_global:<10.4f} {prec_global:<15.4f} {rec_global:<10.4f}")
    print(f"{'SVD':<15} {rmse_svd:<10.4f} {prec_svd:<15.4f} {rec_svd:<10.4f}")
    print(f"{'k-NN':<15} {rmse_knn:<10.4f} {prec_knn:<15.4f} {rec_knn:<10.4f}")
    print("--------------------------------------------------------\n")

    with open("processed/movie_mapping.json") as f:
        movie_mapping = json.load(f)
    movie_mapping = {int(v): int(k) for k, v in movie_mapping.items()}

    movie_path = "data/ml-100k/u.item"
    movies_df = pd.read_csv(movie_path, sep="|", header=None, encoding="ISO-8859-1")
    movies_df = movies_df[[0, 1]]
    movies_df.columns = ['movie_id', 'title']
    all_movie_ids = list(movie_mapping.keys())

    print("Enter a user_id to generate personalized recommendations:")
    while True:
        try:
            user_id = int(input(f"(0 - {num_users - 1}): "))
            if 0 <= user_id < num_users:
                break
            print("Invalid user_id. Try again.")
        except ValueError:
            print("Input must be a number. Try again.")

    rated_movies = train_df[train_df["userId"] == user_id]["movieId"].tolist()
    top_k = get_top_k_recommendations(ncf_model, user_id, all_movie_ids, rated_movies, device, k)

    print(f"\nTop {k} Recommended Movies for User {user_id}:")
    print("--------------------------------------------------------")
    for i, row in enumerate(top_k.itertuples(), 1):
        original_id = movie_mapping[row.movie_id]
        title = movies_df[movies_df['movie_id'] == original_id]['title'].values[0]
        print(f"{i}. {title} (predicted rating: {row.pred_rating:.2f})")
    print("--------------------------------------------------------\n")
    print("✔ Program finished successfully.")


if __name__ == "__main__":
    main()
