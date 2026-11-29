import copy

import joblib
import numpy as np
import pytest

from src.artefato import caminho_xgboost, carregar_modelo, salvar_modelo
from src.avaliacao import metricas
from src.config import carregar_config
from src.dados import ALVO, preparar_dados
from src.modelos import montar_pipeline


def _cfg_em(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["saida"] = {k: str(tmp_path / v) for k, v in cfg["saida"].items()}
    return cfg


def test_salvar_carregar_ida_volta(tmp_path, sintetico):
    X, y, feats = sintetico
    cfg = _cfg_em(tmp_path)
    pipe = montar_pipeline("logistic_regression", feats, y, cfg).fit(X, y)
    meta = {"algoritmo": "logistic_regression", "limiar": 0.42, "features": feats,
            "medianas": {f: float(np.median(X[f])) for f in feats}, "texto": "não-ASCII ✓"}
    salvar_modelo(pipe, meta, cfg)
    pipe2, meta2 = carregar_modelo(cfg)
    np.testing.assert_allclose(pipe2.predict_proba(X), pipe.predict_proba(X))
    assert meta2 == meta


def test_carregar_sem_modelo_mensagem(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m src.treinar"):
        carregar_modelo(_cfg_em(tmp_path))


def test_xgboost_salva_arvores_em_formato_portatil(tmp_path, sintetico):
    """As árvores vão para o .ubj (formato do XGBoost) e o joblib fica sem elas."""
    X, y, feats = sintetico
    cfg = _cfg_em(tmp_path)
    pipe = montar_pipeline("xgboost", feats, y, cfg, {"n_estimators": 20, "max_depth": 3}).fit(X, y)
    salvar_modelo(pipe, {"algoritmo": "xgboost"}, cfg)

    arq = caminho_xgboost(tmp_path / cfg["saida"]["modelo"])
    assert arq.exists() and arq.name == "modelo_final_xgb.ubj"
    sem_arvores = joblib.load(tmp_path / cfg["saida"]["modelo"]).steps[-1][1]
    assert not sem_arvores.__sklearn_is_fitted__()

    pipe2, _ = carregar_modelo(cfg)
    np.testing.assert_array_equal(pipe2.predict_proba(X), pipe.predict_proba(X))
    assert pipe2.steps[-1][1].get_params()["max_depth"] == 3
    assert pipe.steps[-1][1].__sklearn_is_fitted__()  # salvar não altera o pipeline original


def test_xgboost_sem_arquivo_de_arvores_mensagem(tmp_path, sintetico):
    X, y, feats = sintetico
    cfg = _cfg_em(tmp_path)
    pipe = montar_pipeline("xgboost", feats, y, cfg, {"n_estimators": 5}).fit(X, y)
    salvar_modelo(pipe, {"algoritmo": "xgboost"}, cfg)
    caminho_xgboost(tmp_path / cfg["saida"]["modelo"]).unlink()
    with pytest.raises(FileNotFoundError, match="modelo_final_xgb.ubj"):
        carregar_modelo(cfg)


def test_outro_modelo_remove_arvores_antigas(tmp_path, sintetico):
    """Treinar de novo com outro algoritmo não deixa o .ubj do treino anterior para trás."""
    X, y, feats = sintetico
    cfg = _cfg_em(tmp_path)
    salvar_modelo(montar_pipeline("xgboost", feats, y, cfg, {"n_estimators": 5}).fit(X, y), {}, cfg)
    logistica = montar_pipeline("logistic_regression", feats, y, cfg).fit(X, y)
    salvar_modelo(logistica, {}, cfg)
    assert not caminho_xgboost(tmp_path / cfg["saida"]["modelo"]).exists()
    pipe2, _ = carregar_modelo(cfg)
    np.testing.assert_allclose(pipe2.predict_proba(X), logistica.predict_proba(X))


@pytest.mark.integracao
def test_modelo_versionado_reproduz_metricas_de_teste():
    """O modelo em models/ abre neste sistema e dá as métricas de teste gravadas no treino."""
    pipeline, meta = carregar_modelo()
    dados = preparar_dados()
    assert dados.features == meta["features"]
    proba = pipeline.predict_proba(dados.teste[dados.features])[:, 1]
    obtido = metricas(dados.teste[ALVO], proba, meta["limiar"])
    for chave, esperado in meta["metricas_teste"].items():
        assert obtido[chave] == pytest.approx(esperado, abs=1e-6), chave
