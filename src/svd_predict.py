"""
svd_predict.py

SVD-based recommender using the Surprise library.
Trains on the given dataset and evaluates performance using RMSE.
"""

from surprise import SVD, Dataset, Reader, accuracy
import pandas as pd


def svd_predict(train_csv: str, test_csv: str) -> float:
    """
    Trains and tests an SVD model on movie rating data.

    Parameters
    ----------
    train_csv : str
        Path to training data (CSV with userId, movieId, rating)
    test_csv : str
        Path to test data (same format as training)

    Returns
    -------
    float
        RMSE score on the test dataset.
    """
    reader = Reader(line_format="user item rating", sep=",", skip_lines=1)

    train_data = Dataset.load_from_file(train_csv, reader=reader)
    trainset = train_data.build_full_trainset()

    algo = SVD()
    algo.fit(trainset)

    test_df = pd.read_csv(test_csv)
    testset = [
        (int(row["userId"]), int(row["movieId"]), float(row["rating"]))
        for _, row in test_df.iterrows()
    ]

    predictions = algo.test(testset)
    rmse = accuracy.rmse(predictions, verbose=True)

    return rmse
