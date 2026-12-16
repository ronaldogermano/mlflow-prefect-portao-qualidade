from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from config import SEMENTE


def carregar(test_size=0.25):
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    return train_test_split(X, y, test_size=test_size, random_state=SEMENTE, stratify=y)
