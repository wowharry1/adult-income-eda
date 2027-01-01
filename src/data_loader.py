import pandas as pd
from ucimlrepo import fetch_ucirepo

def load_data():
    """
    Load the Adult Income dataset from the UCI Machine Learning Repository.
    """
    dataset = fetch_ucirepo(id=2)

    X = dataset.data.features
    y = dataset.data.targets

    df = pd.concat([X, y], axis = 1)

    return df
