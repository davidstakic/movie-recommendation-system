"""
knn_predict.py

Simple KNN-based recommender system using cosine similarity.
Supports both user-based and item-based CF. Evaluated with RMSE.
"""

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error
from math import sqrt


def knn_predict(train_csv: str, test_csv: str, k: int = 20, user_based: bool = True) -> float:
    """
    Train and evaluate a KNN-based recommender system using weighted neighbor ratings.

    Parameters
    ----------
    train_csv : str
        Path to training data (CSV with userId, movieId, rating)
    test_csv : str
        Path to test data (same format as training)
    k : int, optional
        Number of neighbors (default = 20)
    user_based : bool, optional
        If True → user-based CF; if False → item-based CF

    Returns
    -------
    float
        RMSE score on the test dataset.
    """
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)

    # user-item matrix
    pivot = train.pivot(index="userId", columns="movieId", values="rating").fillna(0)

    # transpose for item-based mode
    if not user_based:
        pivot = pivot.T

    # train KNN model (cosine similarity)
    model = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=k)
    model.fit(pivot)

    global_mean = train["rating"].mean()
    preds = []

    for _, row in test.iterrows():
        user, movie = row["userId"], row["movieId"]

        # skip unknown users/items
        if user not in pivot.index or movie not in pivot.columns:
            preds.append(global_mean)
            continue

        # find k nearest neighbors
        idx = pivot.index.get_loc(user)
        distances, indices = model.kneighbors([pivot.iloc[idx].values], n_neighbors=k)

        neighbor_ratings = pivot.iloc[indices[0], pivot.columns.get_loc(movie)].values
        similarities = 1 - distances[0]  # convert cosine distance → similarity

        # consider only neighbors who rated this movie
        mask = neighbor_ratings > 0
        neighbor_ratings = neighbor_ratings[mask]
        similarities = similarities[mask]

        if len(neighbor_ratings) > 0 and similarities.sum() > 0:
            pred = np.dot(neighbor_ratings, similarities) / similarities.sum()
        else:
            pred = global_mean

        preds.append(pred)

    rmse = sqrt(mean_squared_error(test["rating"], preds))
    
    return rmse
