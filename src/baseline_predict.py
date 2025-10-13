"""
baseline_predict.py

Simple baseline model that always predicts 
the average rating from the training data.
Used for quick RMSE comparison with other models.
"""

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from math import sqrt


def baseline_predict(train_csv: str, test_csv: str) -> float:
    """
    Calculates RMSE for a basic recommender that 
    always predicts the global mean rating.

    Parameters
    ----------
    train_csv : str
        Path to the training CSV file.
    test_csv : str
        Path to the testing CSV file.

    Returns
    -------
    float
        RMSE score on the test data.
    """
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)

    # global average rating from training data
    global_mean = train["rating"].mean()

    # predicting same rating for every test sample
    predictions = np.full(len(test), global_mean)

    rmse = sqrt(mean_squared_error(test["rating"], predictions))

    return rmse
