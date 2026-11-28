import json

import numpy as np
import pandas as pd
import pytest

from src.config import caminho
from src.modelos import montar_pipeline
from src.predicao import carteira_tipica, explicar, main, preparar_entrada, prever


@pytest.fixture
def modelo(sintetico, cfg_rapido):
    X, y, feats = sintetico
    pipe = montar_pipeline("logistic_regression", feats, y, cfg_rapido).fit(X, y)
    meta = {"features": feats, "medianas": {f: float(X[f].median()) for f in feats},
            "limiar": 0.5, "colunas_ignoradas": ["index"]}
    return pipe, meta


def test_entrada_parcial_preenche_mediana(modelo):
    _, meta = modelo
    entrada, preenchidos = preparar_entrada({"f0": 1.0}, meta)
    assert preenchidos == ["f1", "f2", "f3", "f4", "f5"]
    assert list(entrada.columns) == meta["features"]
    assert entrada.loc[0, "f0"] == 1.0
    assert entrada.loc[0, "f3"] == meta["medianas"]["f3"]


def test_nome_original_do_kaggle():
    meta = {"features": ["total_erc20_tnxs", "sent_tnx"], "medianas": {"total_erc20_tnxs": 0.0, "sent_tnx": 1.0},
            "limiar": 0.5}
    entrada, preenchidos = preparar_entrada({" Total ERC20 tnxs": 3, "Sent tnx": 2}, meta)
    assert entrada.loc[0, "total_erc20_tnxs"] == 3 and preenchidos == []


def test_ignora_identificadores_e_descartadas(modelo):
    _, meta = modelo
    entrada, _ = preparar_entrada({"Address": "0xabc", "FLAG": 1, "Index": 7, "f0": 2.0}, meta)
    assert list(entrada.columns) == meta["features"]


def test_campo_desconhecido(modelo):
    _, meta = modelo
    with pytest.raises(ValueError, match="campo_x"):
        preparar_entrada({"campo_x": 1.0}, meta)


def test_valor_invalido(modelo):
    _, meta = modelo
    with pytest.raises(ValueError, match="f0"):
        preparar_entrada({"f0": "abc"}, meta)


def test_none_vira_mediana(modelo):
    _, meta = modelo
    entrada, preenchidos = preparar_entrada({"f0": None, "f1": float("nan")}, meta)
    assert "f0" in preenchidos and "f1" in preenchidos
    assert entrada.loc[0, "f0"] == meta["medianas"]["f0"]


def test_prever_classe_coerente_com_limiar(modelo):
    pipe, meta = modelo
    res = prever({"f0": 1.0}, pipe, {**meta, "limiar": 0.0})
    assert res["classe"] == "fraude"
    assert 0 <= res["probabilidade"] <= 1
    assert prever({"f0": 1.0}, pipe, {**meta, "limiar": 1.01})["classe"] == "legítima"
    assert set(res) == {"probabilidade", "classe", "limiar", "contribuicoes", "campos_preenchidos", "mensagem",
                        "avisos"}


def test_explicar_ordena_e_direcao(modelo, sintetico):
    pipe, meta = modelo
    X, _, _ = sintetico
    contrib = explicar(pipe, X.iloc[[0]], meta, top_n=4)
    assert len(contrib) == 4
    efeitos = [abs(c["efeito"]) for c in contrib]
    assert efeitos == sorted(efeitos, reverse=True)
    for c in contrib:
        assert c["direcao"] == ("fraude" if c["efeito"] > 0 else "legítima")
        assert set(c) == {"feature", "valor", "mediana", "efeito", "direcao"}


def test_cli_imprime(tmp_path, capsys, monkeypatch, modelo):
    pipe, meta = modelo
    monkeypatch.setattr("src.predicao.carregar_modelo", lambda cfg=None: (pipe, meta))
    arq = tmp_path / "carteiras.json"
    arq.write_text(json.dumps([{"f0": 1.0}, {"f0": -1.0}]), encoding="utf-8")
    assert main([str(arq)]) == 0
    assert capsys.readouterr().out.count("Probabilidade") == 2


@pytest.mark.integracao
def test_prever_modelo_real():
    carteira = json.loads(caminho("exemplos/carteira_exemplo.json").read_text(encoding="utf-8"))
    res = prever(carteira)
    assert res["classe"] == "fraude"
    assert np.isfinite(res["probabilidade"])


@pytest.fixture
def modelo_erc20(sintetico, cfg_rapido):
    X, y, _ = sintetico
    X = X.rename(columns={"f4": "erc20_a", "f5": "total_erc20_tnxs"})
    feats = list(X.columns)
    pipe = montar_pipeline("logistic_regression", feats, y, cfg_rapido).fit(X, y)
    meta = {"features": feats, "medianas": {f: float(X[f].median()) for f in feats}, "limiar": 0.5}
    return pipe, meta


def test_prever_avisa_erc20_preenchido(modelo_erc20):
    pipe, meta = modelo_erc20
    res = prever({"f0": 1.0}, pipe, meta)
    assert len(res["avisos"]) == 1 and "ERC20" in res["avisos"][0]
    completo = prever({"f0": 1.0, "erc20_a": 0.3, "total_erc20_tnxs": 2.0}, pipe, meta)
    assert completo["avisos"] == []


def test_carteira_tipica():
    df = pd.DataFrame({
        "flag": [0, 0, 0, 1, 0],
        "sent_tnx": [1.0, 5.0, 100.0, 5.0, 5.0],
        "total_erc20_tnxs": [0.0, 2.0, 50.0, 2.0, np.nan],
    })
    feats = ["sent_tnx", "total_erc20_tnxs"]
    legit = carteira_tipica(df, feats, 0)
    assert legit.name == 1                      # a do meio entre as legítimas com dados ERC20
    assert carteira_tipica(df, feats, 1).name == 3
    assert list(legit.index) == list(df.columns)


def test_valor_infinito(modelo):
    _, meta = modelo
    with pytest.raises(ValueError, match="f1"):
        preparar_entrada({"f0": 1.0, "f1": float("inf")}, meta)
