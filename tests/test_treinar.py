import copy

import pandas as pd
import pytest

from src.config import carregar_config
from src.treinar import executar_treino

CHAVES = {"algoritmo", "hiperparametros", "limiar", "features", "medianas", "metricas_cv",
          "metricas_oof", "metricas_teste", "metricas_teste_baseline", "n_treino", "n_teste",
          "versoes", "data_treino", "colunas_ignoradas"}


@pytest.mark.integracao
def test_executar_treino_rapido(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["cv"] = {"externo": 2, "interno": 2, "n_iter": 1, "final": 2}
    cfg["saida"] = {k: str(tmp_path / v) for k, v in cfg["saida"].items()}
    meta = executar_treino(cfg, algoritmos=["dummy", "logistic_regression"])
    assert CHAVES <= set(meta)
    assert meta["algoritmo"] == "logistic_regression"
    assert 0 < meta["limiar"] < 1
    assert meta["metricas_teste"]["n"] == meta["n_teste"]
    assert set(meta["medianas"]) == set(meta["features"])
    assert (tmp_path / "models/modelo_final.joblib").exists()
    tabela = pd.read_csv(tmp_path / "reports/comparacao_cv.csv", index_col="algoritmo")
    assert list(tabela.index) == ["dummy", "logistic_regression"]


@pytest.mark.integracao
def test_metadados_listam_colunas_ignoradas(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["cv"] = {"externo": 2, "interno": 2, "n_iter": 1, "final": 2}
    cfg["saida"] = {k: str(tmp_path / v) for k, v in cfg["saida"].items()}
    meta = executar_treino(cfg, algoritmos=["dummy", "logistic_regression"], salvar=False)
    assert "unnamed_0" in meta["colunas_ignoradas"]
    assert "erc20_most_sent_token_type" in meta["colunas_ignoradas"]
    assert not set(meta["colunas_ignoradas"]) & set(meta["features"])


@pytest.mark.integracao
def test_executar_treino_grava_top_features(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["cv"] = {"externo": 2, "interno": 2, "n_iter": 1, "final": 2}
    cfg["saida"] = {k: str(tmp_path / v) for k, v in cfg["saida"].items()}
    meta = executar_treino(cfg, algoritmos=["dummy", "logistic_regression"])
    assert len(meta["top_features"]) == 8
    assert set(meta["top_features"]) <= set(meta["features"])
    imp = pd.read_csv(tmp_path / "reports/importancia.csv")
    assert list(imp.columns) == ["feature", "media", "desvio"]
    assert list(imp["feature"][:8]) == meta["top_features"]
