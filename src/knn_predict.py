import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error
from math import sqrt

def knn_predict(train_csv, test_csv, k=20, user_based=True):
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)

    pivot = train.pivot(index='userId', columns='movieId', values='rating').fillna(0)

    if not user_based:
        pivot = pivot.T

    model = NearestNeighbors(metric='cosine', algorithm='brute', n_neighbors=k)
    model.fit(pivot)

    preds = []
    for _, row in test.iterrows():
        user, movie = row['userId'], row['movieId']
        if user in pivot.index and movie in pivot.columns:
            idx = pivot.index.get_loc(user)
            distances, indices = model.kneighbors([pivot.iloc[idx].values], n_neighbors=k)
            neighbor_ratings = pivot.iloc[indices[0], pivot.columns.get_loc(movie)]
            pred = neighbor_ratings[neighbor_ratings > 0].mean() if neighbor_ratings.sum() > 0 else train['rating'].mean()
        else:
            pred = train['rating'].mean()
        preds.append(pred)

    rmse = sqrt(mean_squared_error(test['rating'], preds))
    return rmse
