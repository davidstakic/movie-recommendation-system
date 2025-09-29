import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "data\ml-100k\\u.data"
MOVIE_PATH = "data\ml-100k\\u.item"

df = pd.read_csv(DATA_PATH, sep="\t", names=["userId", "movieId", "rating", "timestamp"])

print("Prvih 5 redova:")
print(df.head())

print("\nBroj korisnika:", df["userId"].nunique())
print("Broj filmova:", df["movieId"].nunique())
print("Ukupno ocena:", len(df))

df["rating"].hist(bins=5)
plt.xlabel("Ocena")
plt.ylabel("Broj ocena")
plt.title("Distribucija ocena u MovieLens 100K")
plt.show()
