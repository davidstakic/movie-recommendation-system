"""
preprocess.py
---------------
Data preprocessing module for the MovieLens 100K recommendation system project.
This script:
  - Loads the raw MovieLens 100K data
  - Maps user/movie IDs to consecutive indices
  - Normalizes ratings to [0, 1] range
  - Filters out sparse users/movies
  - Splits data into train, validation, and test sets
  - Saves processed datasets and metadata for reuse
"""

import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_data():

    """
    Loads, cleans, splits, and saves the MovieLens 100K dataset.

    Returns:
        tuple: (num_users, num_movies)
    """
    
    data_path = os.path.join("data", "ml-100k", "u.data")
    processed_dir = "processed"

    if all(os.path.exists(os.path.join(processed_dir, f"{x}.csv")) for x in ["train", "val", "test"]):
        print("Processed data already exists, skipping preprocessing.")
        with open(os.path.join(processed_dir, "meta.json")) as f:
            meta = json.load(f)
        return meta["num_users"], meta["num_movies"]

    print("Starting preprocessing of MovieLens 100K dataset...")

    df = pd.read_csv(data_path, sep="\t", names=["userId", "movieId", "rating", "timestamp"])

    # id mapping
    user_id_mapping = {int(old): int(new) for new, old in enumerate(sorted(df["userId"].unique()))}
    movie_id_mapping = {int(old): int(new) for new, old in enumerate(sorted(df["movieId"].unique()))}

    df["userId"] = df["userId"].map(user_id_mapping)
    df["movieId"] = df["movieId"].map(movie_id_mapping)

    # rating normalization
    df["rating"] = df["rating"].astype(float)
    df["rating_normalized"] = (df["rating"] - 1) / 4.0

    # filtering out users and movies with too few interactions
    user_counts = df["userId"].value_counts()
    movie_counts = df["movieId"].value_counts()
    df = df[df["userId"].isin(user_counts[user_counts >= 5].index)]
    df = df[df["movieId"].isin(movie_counts[movie_counts >= 3].index)]

    train, temp = train_test_split(df, test_size=0.3, random_state=42, stratify=df["userId"])
    val, test = train_test_split(temp, test_size=0.5, random_state=42, stratify=temp["userId"])

    os.makedirs(processed_dir, exist_ok=True)
    train.to_csv(os.path.join(processed_dir, "train.csv"), index=False)
    val.to_csv(os.path.join(processed_dir, "val.csv"), index=False)
    test.to_csv(os.path.join(processed_dir, "test.csv"), index=False)

    with open(os.path.join(processed_dir, "user_mapping.json"), "w") as f:
        json.dump({str(k): v for k, v in user_id_mapping.items()}, f, indent=2)
    with open(os.path.join(processed_dir, "movie_mapping.json"), "w") as f:
        json.dump({str(k): v for k, v in movie_id_mapping.items()}, f, indent=2)

    num_users = len(user_id_mapping)
    num_movies = len(movie_id_mapping)

    with open(os.path.join(processed_dir, "meta.json"), "w") as f:
        json.dump({"num_users": num_users, "num_movies": num_movies}, f, indent=2)

    print(f"✔ Preprocessing complete. Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    return num_users, num_movies
