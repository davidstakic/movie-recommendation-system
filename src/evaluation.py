"""
evaluation.py
--------------
Implements Precision@K and Recall@K evaluation for recommender models.
Works with both neural models (PyTorch) and simple scoring functions.
"""

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm


def precision_recall_at_k_model(
    model: torch.nn.Module,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user_ids: list[int],
    item_ids: list[int],
    k: int = 10,
    threshold: float = 4.0,
    device: str | None = None,
    batch_size: int = 1024
) -> tuple[float, float]:
    
    """
    Evaluate a recommendation model using Precision@K and Recall@K.

    Parameters
    ----------
    model : torch.nn.Module
        Trained recommender model that returns a score for (user, item) pairs.
    train_df : pd.DataFrame
        Training set with columns ['userId', 'movieId', 'rating'].
    test_df : pd.DataFrame
        Test set with the same columns.
    user_ids : list[int]
        List of user IDs to evaluate.
    item_ids : list[int]
        List of all available movie IDs.
    k : int, optional
        Number of top recommendations to consider (default = 10).
    threshold : float, optional
        Minimum rating considered as “relevant” (default = 4.0).
    device : str, optional
        Device for model evaluation ('cuda' or 'cpu'). Automatically detected if None.
    batch_size : int, optional
        Number of items to score per batch for efficiency (default = 1024).

    Returns
    -------
    (float, float)
        Average Precision@K and Recall@K across all evaluated users.
    """

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    test_pos = (
        test_df[test_df["rating"] >= threshold]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )

    train_items = train_df.groupby("userId")["movieId"].apply(set).to_dict()
    all_items = set(item_ids)

    precisions, recalls = [], []

    for user in tqdm(user_ids, desc="Evaluating Precision@K"):
        seen_items = train_items.get(user, set())
        candidate_items = list(all_items - seen_items)

        scores = []
        for i in range(0, len(candidate_items), batch_size):
            batch_items = candidate_items[i:i + batch_size]
            user_tensor = torch.tensor([user] * len(batch_items), dtype=torch.long, device=device)
            item_tensor = torch.tensor(batch_items, dtype=torch.long, device=device)

            with torch.no_grad():
                preds = model(user_tensor, item_tensor).cpu().numpy()

            scores.extend(zip(batch_items, preds))

        top_k = sorted(scores, key=lambda x: x[1], reverse=True)[:k]
        top_k_items = {item for item, _ in top_k}

        relevant_items = test_pos.get(user, set())
        if not relevant_items:
            continue

        hits = len(top_k_items & relevant_items)
        precisions.append(hits / k)
        recalls.append(hits / len(relevant_items))

    avg_precision = np.mean(precisions) if precisions else 0.0
    avg_recall = np.mean(recalls) if recalls else 0.0

    return avg_precision, avg_recall


def precision_recall_at_k_baseline(
    predict_fn: callable,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    user_ids: list[int],
    item_ids: list[int],
    k: int = 10,
    threshold: float = 4.0
) -> tuple[float, float]:
    
    """
    Evaluate a baseline recommender using Precision@K and Recall@K.

    Parameters
    ----------
    predict_fn : callable
        Function with signature predict_fn(user_id, item_id) -> predicted_rating
    train_df : pd.DataFrame
        Training set with columns ['userId', 'movieId', 'rating'].
    test_df : pd.DataFrame
        Test set with the same columns.
    user_ids : list[int]
        List of user IDs to evaluate.
    item_ids : list[int]
        List of all available movie IDs.
    k : int, optional
        Number of top recommendations to consider (default = 10).
    threshold : float, optional
        Minimum rating considered as “relevant” (default = 4.0).

    Returns
    -------
    (float, float)
        Average Precision@K and Recall@K across all evaluated users.
    """
    
    test_pos = (
        test_df[test_df["rating"] >= threshold]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )

    train_items = train_df.groupby("userId")["movieId"].apply(set).to_dict()
    all_items = set(item_ids)

    precisions, recalls = [], []

    for user in user_ids:
        seen_items = train_items.get(user, set())
        candidate_items = list(all_items - seen_items)

        scores = [(item, predict_fn(user, item)) for item in candidate_items]

        top_k_items = {item for item, _ in sorted(scores, key=lambda x: x[1], reverse=True)[:k]}

        relevant_items = test_pos.get(user, set())
        if not relevant_items:
            continue

        hits = len(top_k_items & relevant_items)
        precisions.append(hits / k)
        recalls.append(hits / len(relevant_items))

    avg_precision = np.mean(precisions) if precisions else 0.0
    avg_recall = np.mean(recalls) if recalls else 0.0

    return avg_precision, avg_recall
