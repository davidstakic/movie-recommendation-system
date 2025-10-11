import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

def precision_recall_at_k_model(model, train_df, test_df, user_ids, item_ids, k=10, threshold=4.0, device=None, batch_size=1024):
    """
    Vrati (avg_precision_at_k, avg_recall_at_k).
    - model: PyTorch model, vraća skoru (veća = relevantnija)
    - train_df/test_df: pandas DataFrame sa kolonama ['userId','movieId','rating']
    - user_ids: lista svih korisnika koje želiš evaluirati
    - item_ids: lista svih item id-eva (0..num_items-1)
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # ground truth relevant items po testu (rating >= threshold)
    test_pos = test_df[test_df['rating'] >= threshold].groupby('userId')['movieId'].apply(set).to_dict()
    train_items = train_df.groupby('userId')['movieId'].apply(set).to_dict()

    precisions = []
    recalls = []

    all_items = set(item_ids)

    for user in tqdm(user_ids, desc="Precision@K eval"):
        user_train = train_items.get(user, set())
        candidate_items = list(all_items - user_train)

        # scoreiranje kandidata u batch-ovima
        scores = []
        for i in range(0, len(candidate_items), batch_size):
            batch_items = candidate_items[i:i+batch_size]
            user_tensor = torch.tensor([user] * len(batch_items), dtype=torch.long).to(device)
            item_tensor = torch.tensor(batch_items, dtype=torch.long).to(device)
            with torch.no_grad():
                preds = model(user_tensor, item_tensor).cpu().numpy()
            scores.extend(zip(batch_items, preds))

        # top-K
        top_k = sorted(scores, key=lambda x: x[1], reverse=True)[:k]
        top_k_items = set([it for it, _ in top_k])

        relevant = test_pos.get(user, set())
        if len(relevant) == 0:
            # Ne računamo korisnike bez relevantnih test stavki (ili računamo sa recall=0)
            continue

        hits = len(top_k_items & relevant)
        precisions.append(hits / k)
        recalls.append(hits / len(relevant))

    avg_prec = np.mean(precisions) if len(precisions) > 0 else 0.0
    avg_recall = np.mean(recalls) if len(recalls) > 0 else 0.0
    return avg_prec, avg_recall
