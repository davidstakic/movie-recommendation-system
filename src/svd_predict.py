from surprise import SVD, Dataset, Reader
from surprise.model_selection import train_test_split
from surprise import accuracy

def svd_predict(train_csv, test_csv):
    reader = Reader(line_format='user item rating', sep=',', skip_lines=1)
    data = Dataset.load_from_file(train_csv, reader=reader)

    trainset, valset = train_test_split(data, test_size=0.2)

    algo = SVD()
    algo.fit(trainset)

    predictions = algo.test(valset)
    rmse = accuracy.rmse(predictions, verbose=True)

    return rmse
