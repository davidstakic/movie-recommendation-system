import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from math import sqrt

def baseline_predict(train_csv, test_csv):
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)

    global_mean = train['rating'].mean()

    predictions = np.full(len(test), global_mean)

    rmse = sqrt(mean_squared_error(test['rating'], predictions))
    return rmse
