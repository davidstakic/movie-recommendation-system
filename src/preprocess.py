import pandas as pd
from sklearn.model_selection import train_test_split
import os

data_path = os.path.join("data", "ml-100k", "u.data")
df = pd.read_csv(data_path, sep="\t", names=["userId", "movieId", "rating", "timestamp"])

user_id_mapping = {id_: idx for idx, id_ in enumerate(sorted(df["userId"].unique()))}
movie_id_mapping = {id_: idx for idx, id_ in enumerate(sorted(df["movieId"].unique()))}

df["userId"] = df["userId"].map(user_id_mapping)
df["movieId"] = df["movieId"].map(movie_id_mapping)

num_users = df["userId"].nunique()
num_movies = df["movieId"].nunique()

train, temp = train_test_split(df, test_size=0.3, random_state=42)
val, test = train_test_split(temp, test_size=0.5, random_state=42)

train.to_csv("train.csv", index=False)
val.to_csv("val.csv", index=False)
test.to_csv("test.csv", index=False)

# I should add more steps in dataset preprocessing
