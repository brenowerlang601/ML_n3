from unittest.mock import patch

import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import carregar_config
from src.modelos import (
    METRICAS,
    ajustar_final,
    avaliar_cv_aninhada,
    comparar_modelos,
    escolher_modelo,
    grade,
    montar_pipeline,
)

ALGORITMOS = ["dummy", "logistic_regression", "random_forest", "xgboost"]


@pytest.mark.parametrize("algoritmo", ALGORITMOS)
def test_pipeline_tem_pre_e_modelo(algoritmo, sintetico, cfg_rapido):
    X, y, feats = sintetico
    pipe = montar_pipeline(algoritmo, feats, y, cfg_rapido)
    assert list(pipe.named_steps) == ["pre", "modelo"]
    proba = pipe.fit(X, y).predict_proba(X)[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_algoritmo_desconhecido(sintetico, cfg_rapido):
    X, y, feats = sintetico
    with pytest.raises(ValueError):
        montar_pipeline("svm", feats, y, cfg_rapido)


def test_scale_pos_weight_do_treino(cfg_rapido):
    y = pd.Series([0] * 300 + [1] * 100)
    pipe = montar_pipeline("xgboost", ["f0"], y, cfg_rapido)
    assert pipe.named_steps["modelo"].scale_pos_weight == 3.0


def test_params_sobrescrevem_fixos(cfg_rapido, sintetico):
    _, y, feats = sintetico
    pipe = montar_pipeline("logistic_regression", feats, y, cfg_rapido, params={"C": 0.5})
    modelo = pipe.named_steps["modelo"]
    assert modelo.C == 0.5 and modelo.class_weight == "balanced" and modelo.random_state == 42


def test_grade_com_prefixo():
    cfg = carregar_config()
    assert grade("logistic_regression", cfg) == {"modelo__C": [0.01, 0.1, 1.0, 10.0]}
    assert grade("dummy", cfg) == {}


def test_cv_aninhada_formato(sintetico, cfg_rapido):
    X, y, feats = sintetico
    res = avaliar_cv_aninhada("logistic_regression", X, y, feats, cfg_rapido)
    assert set(res) == set(METRICAS)
    for m in METRICAS:
        assert len(res[m]["folds"]) == 3
        assert 0 <= res[m]["media"] <= 1
        assert res[m]["desvio"] >= 0


class _Espiao(BaseEstimator, TransformerMixin):
    tamanhos: list = []

    def fit(self, X, y=None):
        _Espiao.tamanhos.append(len(X))
        return self

    def transform(self, X):
        return X


def test_cv_aninhada_sem_vazamento(sintetico, cfg_rapido):
    X, y, feats = sintetico
    _Espiao.tamanhos = []
    with patch("src.modelos.montar_preprocessador", lambda f: _Espiao()):
        avaliar_cv_aninhada("logistic_regression", X, y, feats, cfg_rapido)
    assert _Espiao.tamanhos, "o pré-processador nunca foi ajustado"
    assert max(_Espiao.tamanhos) < len(X)


def _tabela(valores):
    return pd.DataFrame(
        {"average_precision_media": [v[0] for v in valores.values()],
         "average_precision_desvio": [v[1] for v in valores.values()]},
        index=pd.Index(list(valores), name="algoritmo"),
    )


def test_escolher_modelo_melhor():
    t = _tabela({"logistic_regression": (0.70, 0.01), "xgboost": (0.90, 0.01)})
    assert escolher_modelo(t, carregar_config()) == "xgboost"


def test_escolher_modelo_empate_prefere_simples():
    t = _tabela({"logistic_regression": (0.895, 0.02), "xgboost": (0.90, 0.02)})
    assert escolher_modelo(t, carregar_config()) == "logistic_regression"


def test_escolher_ignora_dummy():
    t = _tabela({"dummy": (0.99, 0.0), "logistic_regression": (0.70, 0.01), "xgboost": (0.90, 0.01)})
    assert escolher_modelo(t, carregar_config()) == "xgboost"


def test_comparar_modelos_tabela(sintetico, cfg_rapido):
    X, y, feats = sintetico
    t = comparar_modelos(X, y, feats, cfg_rapido, algoritmos=["dummy", "logistic_regression"])
    assert list(t.index) == ["dummy", "logistic_regression"]
    assert t.index.name == "algoritmo"
    for m in METRICAS:
        assert f"{m}_media" in t.columns and f"{m}_desvio" in t.columns
    assert t.loc["logistic_regression", "average_precision_media"] > t.loc["dummy", "average_precision_media"]


def test_ajustar_final_devolve_params(sintetico, cfg_rapido):
    X, y, feats = sintetico
    pipe, params = ajustar_final("logistic_regression", X, y, feats, cfg_rapido)
    assert set(params) == {"C"}
    assert pipe.predict_proba(X).shape == (len(X), 2)
    pipe_d, params_d = ajustar_final("dummy", X, y, feats, cfg_rapido)
    assert params_d == {} and pipe_d.predict_proba(X).shape == (len(X), 2)


def test_candidatos_configurados():
    assert carregar_config()["modelos"]["candidatos"] == ["dummy", "logistic_regression", "random_forest", "xgboost"]


def test_pipeline_rf_balanceado(sintetico):
    _, y, feats = sintetico
    pipe = montar_pipeline("random_forest", feats, y, carregar_config())
    assert pipe.named_steps["modelo"].class_weight == "balanced"
