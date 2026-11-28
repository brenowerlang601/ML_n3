import numpy as np
import pandas as pd
import pytest

from src.config import carregar_config
from src.dados import (
    ALVO,
    ID,
    colunas_constantes,
    colunas_erc20,
    deduplicar,
    limpar,
    normalizar_nome,
    preparar_dados,
    sem_erc20,
    separar_treino_teste,
)

CFG = carregar_config()


def _bruto(n=4):
    return pd.DataFrame({
        "Unnamed: 0": range(n),
        "Index": range(1, n + 1),
        "Address": [f" 0xAB{i} " for i in range(n)],
        "FLAG": [0, 1] * (n // 2),
        "Sent tnx": np.arange(n, dtype=float),
        " ERC20 total Ether received": np.arange(n, dtype=float),
        " ERC20 most sent token type": ["a"] * n,
        " ERC20_most_rec_token_type": ["b"] * n,
    })


def test_normalizar_nome():
    assert normalizar_nome(" ERC20 total Ether received") == "erc20_total_ether_received"
    assert normalizar_nome("Time Diff between first and last (Mins)") == "time_diff_between_first_and_last_mins"


def test_limpar_remove_identificadores_e_categoricas():
    df = limpar(_bruto(), CFG)
    assert ID in df.columns and ALVO in df.columns
    for c in ("unnamed_0", "Unnamed: 0", "index", "Index",
              "erc20_most_sent_token_type", "erc20_most_rec_token_type"):
        assert c not in df.columns
    assert set(df.columns) == {ID, ALVO, "sent_tnx", "erc20_total_ether_received"}
    assert df[ID].iloc[0] == "0xab0"
    assert df[ALVO].dtype.kind == "i"


def test_deduplicar_mantem_primeira():
    df = pd.DataFrame({ID: ["a", "b", "a"], ALVO: [1, 0, 1], "x": [10.0, 20.0, 30.0]})
    out = deduplicar(df)
    assert len(out) == 2
    assert out.loc[out[ID] == "a", "x"].item() == 10.0
    assert list(out.index) == [0, 1]


def _sintetico(n=1000, taxa=0.22, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[: int(n * taxa)] = 1
    return pd.DataFrame({ID: [f"w{i}" for i in range(n)], ALVO: y, "x": rng.normal(size=n)})


def test_split_estratificado_e_disjunto():
    df = _sintetico()
    treino, teste = separar_treino_teste(df, CFG)
    assert len(teste) == 200 and len(treino) == 800
    assert abs(treino[ALVO].mean() - 0.22) <= 0.01
    assert abs(teste[ALVO].mean() - 0.22) <= 0.01
    assert not set(treino[ID]) & set(teste[ID])
    treino2, teste2 = separar_treino_teste(df, CFG)
    assert list(teste2[ID]) == list(teste[ID])


def test_constantes_so_no_treino():
    treino = pd.DataFrame({"a": [1.0, 1.0, np.nan], "b": [1.0, 2.0, 3.0]})
    assert colunas_constantes(treino, ["a", "b"]) == ["a"]


def test_colunas_erc20():
    feats = ["sent_tnx", "total_erc20_tnxs", "erc20_min_val_rec", "avg_val_sent"]
    assert colunas_erc20(feats) == ["total_erc20_tnxs", "erc20_min_val_rec"]


def test_sem_erc20():
    df = pd.DataFrame({
        "sent_tnx": [1.0, 2.0],
        "total_erc20_tnxs": [np.nan, 3.0],
        "erc20_min_val_rec": [np.nan, np.nan],
    })
    feats = list(df.columns)
    assert list(sem_erc20(df, feats)) == [True, False]


@pytest.mark.integracao
def test_preparar_dados_real():
    d = preparar_dados()
    assert len(d.treino) + len(d.teste) == 9816
    assert not set(d.treino[ID]) & set(d.teste[ID])
    assert len(d.features) == 38
    assert ALVO not in d.features and ID not in d.features
    assert d.descartadas["erc20_most_sent_token_type"] == "categórica de alta cardinalidade"
    assert set(d.treino.columns) == {ID, ALVO, *d.features}
