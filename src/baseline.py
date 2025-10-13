"""
baseline.py
------------
Implements simple baseline recommender models for MovieLens dataset:
 - Global Mean: Predicts the overall average rating for all user-item pairs.
 - SVD: Matrix factorization model using Surprise library.
 - k-NN: User-based or item-based collaborative filtering using k-nearest neighbors (Surprise library).
Each model returns RMSE on the test set and a trained model object (for SVD/k-NN) or mean rating (for Global Mean).
"""

from surprise import Dataset, Reader, SVD, KNNBasic
from sklearn.metrics import mean_squared_error
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd


def global_mean_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame
) -> Tuple[float, float]:

    """
    Baseline model that predicts the global mean rating for all user-item pairs.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training dataset with columns ['userId', 'movieId', 'rating'].
    test_df : pd.DataFrame
        Test dataset with the same columns.

    Returns
    -------
    rmse : float
        Root Mean Squared Error on the test set.
    mean_rating : float
        Global mean rating computed from the training set.
    """

    mean_rating = train_df['rating'].mean()
    y_true = test_df['rating'].values
    y_pred = np.full_like(y_true, fill_value=mean_rating, dtype=float)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return rmse, mean_rating


def svd_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_factors: int = 100,
    n_epochs: int = 50,
    lr_all: float = 0.005,
    reg_all: float = 0.02
) -> Tuple[float, SVD]:

    """
    SVD collaborative filtering model using Surprise library.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training dataset with columns ['userId', 'movieId', 'rating'].
    test_df : pd.DataFrame
        Test dataset with the same columns.
    n_factors : int
        Number of latent factors (default=100).
    n_epochs : int
        Number of training epochs (default=50).
    lr_all : float
        Learning rate for all parameters (default=0.005).
    reg_all : float
        Regularization term for all parameters (default=0.02).

    Returns
    -------
    rmse : float
        Root Mean Squared Error on the test set.
    algo : Surprise SVD object
        Trained SVD model for further predictions.
    """

    reader = Reader(rating_scale=(1,5))
    data = Dataset.load_from_df(train_df[['userId','movieId','rating']], reader)
    trainset = data.build_full_trainset()
    algo = SVD(n_factors=n_factors, n_epochs=n_epochs, lr_all=lr_all, reg_all=reg_all)
    algo.fit(trainset)
    
    testset = list(zip(test_df['userId'], test_df['movieId'], test_df['rating']))
    y_true = [r for (_, _, r) in testset]
    y_pred = [algo.predict(u, i).est for (u, i, _) in testset]
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return rmse, algo


def knn_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = 60,
    sim_options: Dict[str, Any] = {'name': 'pearson_baseline', 'user_based': True}
) -> Tuple[float, KNNBasic]:

    """
    k-NN collaborative filtering model using Surprise library.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training dataset with columns ['userId', 'movieId', 'rating'].
    test_df : pd.DataFrame
        Test dataset with the same columns.
    k : int
        Number of neighbors to consider (default=60).
    sim_options : dict
        Similarity options for the KNN model (default={'name':'pearson_baseline', 'user_based':True}).

    Returns
    -------
    rmse : float
        Root Mean Squared Error on the test set.
    algo : Surprise KNNBasic object
        Trained KNN model for further predictions.
    """
    
    reader = Reader(rating_scale=(1,5))
    data = Dataset.load_from_df(train_df[['userId','movieId','rating']], reader)
    trainset = data.build_full_trainset()
    algo = KNNBasic(k=k, sim_options=sim_options)
    algo.fit(trainset)
    
    testset = list(zip(test_df['userId'], test_df['movieId'], test_df['rating']))
    y_true = [r for (_, _, r) in testset]
    y_pred = [algo.predict(u, i).est for (u, i, _) in testset]
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return rmse, algo
