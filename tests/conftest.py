import copy

import pandas as pd
import pytest
from sklearn.datasets import make_classification

from src.config import carregar_config


@pytest.fixture
def cfg_rapido():
    """Config real com CV reduzida, para os testes rodarem em segundos."""
    cfg = copy.deepcopy(carregar_config())
    cfg["cv"] = {"externo": 3, "interno": 2, "n_iter": 2, "final": 2}
    return cfg


@pytest.fixture
def sintetico():
    """400 linhas, 6 features (f0..f5), ~25% positivos."""
    X, y = make_classification(n_samples=400, n_features=6, n_informative=4, n_redundant=0,
                               weights=[0.75], random_state=0)
    feats = [f"f{i}" for i in range(6)]
    return pd.DataFrame(X, columns=feats), pd.Series(y, name="flag"), feats
