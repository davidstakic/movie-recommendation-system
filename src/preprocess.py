import pandas as pd
import numpy as np
import os, json
from sklearn.model_selection import train_test_split

data_path = os.path.join("data", "ml-100k", "u.data")
df = pd.read_csv(data_path, sep="\t", names=["userId", "movieId", "rating", "timestamp"])

user_id_mapping = {id_: idx for idx, id_ in enumerate(sorted(df["userId"].unique()))}
movie_id_mapping = {id_: idx for idx, id_ in enumerate(sorted(df["movieId"].unique()))}
df["userId"] = df["userId"].map(user_id_mapping)
df["movieId"] = df["movieId"].map(movie_id_mapping)

# normalizacija
df["rating"] = df["rating"].astype(float)
df["rating_normalized"] = (df["rating"] - 1) / 4.0

# izbacivanje korisnika i filmova sa premalo ocena
user_counts = df["userId"].value_counts()
movie_counts = df["movieId"].value_counts()
df = df[df["userId"].isin(user_counts[user_counts >= 5].index)]
df = df[df["movieId"].isin(movie_counts[movie_counts >= 3].index)]

train, temp = train_test_split(df, test_size=0.3, random_state=42, stratify=df["userId"])
val, test = train_test_split(temp, test_size=0.5, random_state=42, stratify=temp["userId"])

os.makedirs("processed", exist_ok=True)
train.to_csv("processed/train.csv", index=False)
val.to_csv("processed/val.csv", index=False)
test.to_csv("processed/test.csv", index=False)

with open("processed/user_mapping.json", "w") as f:
    json.dump(user_id_mapping, f)
with open("processed/movie_mapping.json", "w") as f:
    json.dump(movie_id_mapping, f)

num_users = len(user_id_mapping)
num_movies = len(movie_id_mapping)
with open("processed/meta.json", "w") as f:
    json.dump({"num_users": num_users, "num_movies": num_movies}, f)

print(f"Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
