import numpy as np
import pytest

from src.avaliacao import escolher_limiar, metricas, probabilidades_oof
from src.modelos import montar_pipeline


def test_limiar_caso_conhecido():
    assert escolher_limiar([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.35


def test_limiar_empate_prefere_menor():
    # 0.2 e 0.9 empatam com F1 = 0,667; 0.3 → 0,4; 0.4 → 0,5
    assert escolher_limiar([1, 0, 0, 1], [0.2, 0.3, 0.4, 0.9]) == 0.2


def test_limiar_separavel():
    y, p = [0, 0, 1, 1], [0.1, 0.2, 0.7, 0.9]
    t = escolher_limiar(y, p)
    assert t == 0.7
    assert metricas(y, p, t)["f1"] == 1.0


def test_metricas_matriz():
    y = [1, 1, 1, 0, 0, 0]
    p = [0.9, 0.8, 0.1, 0.7, 0.2, 0.3]
    m = metricas(y, p, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"], m["n"]) == (2, 1, 1, 2, 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert all(isinstance(m[k], int) for k in ("tp", "fp", "fn", "tn", "n"))
    assert 0 <= m["roc_auc"] <= 1 and 0 <= m["average_precision"] <= 1


def test_oof_tamanho_e_intervalo(sintetico, cfg_rapido):
    X, y, feats = sintetico
    pipe = montar_pipeline("logistic_regression", feats, y, cfg_rapido)
    proba = probabilidades_oof(pipe, X, y, cfg_rapido)
    assert proba.shape == (400,)
    assert ((proba >= 0) & (proba <= 1)).all()
    np.testing.assert_allclose(proba, probabilidades_oof(pipe, X, y, cfg_rapido))


# --- análises do modelo final (Task 10) -------------------------------------
import pandas as pd

from src.avaliacao import experimento_erc20, importancia_permutacao, tabela_erros
from src.dados import Dados


def test_tabela_erros_tipos():
    df = pd.DataFrame({"x": [1, 2, 3, 4]})
    t = tabela_erros(df, [1, 0, 1, 0], [0.9, 0.8, 0.1, 0.2], 0.5)
    assert list(t["tipo"]) == ["VP", "FP", "FN", "VN"]
    assert list(t["previsto"]) == [1, 1, 0, 0]
    assert list(t["probabilidade"]) == [0.9, 0.8, 0.1, 0.2]
    assert "tipo" not in df.columns


def test_importancia_formato(cfg_rapido):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=["f0", "f1", "f2", "f3"])
    y = pd.Series((X["f0"] > 0).astype(int))
    pipe = montar_pipeline("logistic_regression", list(X.columns), y, cfg_rapido).fit(X, y)
    imp = importancia_permutacao(pipe, X, y, cfg_rapido, n_repeats=3)
    assert list(imp.columns) == ["feature", "media", "desvio"]
    assert imp.iloc[0]["feature"] == "f0"
    assert list(imp["media"]) == sorted(imp["media"], reverse=True)


def _dados_erc20(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    df = pd.DataFrame({
        "address": [f"w{i}" for i in range(n)], "flag": y,
        "sent_tnx": rng.normal(size=n) + y,
        "erc20_a": rng.normal(size=n), "total_erc20_tnxs": rng.normal(size=n),
    })
    sem = (y == 1) & (rng.random(n) < 0.4)
    df.loc[sem, ["erc20_a", "total_erc20_tnxs"]] = np.nan
    feats = ["sent_tnx", "erc20_a", "total_erc20_tnxs"]
    return Dados(df.iloc[:300].reset_index(drop=True), df.iloc[300:].reset_index(drop=True), feats), sem


def test_experimento_erc20_cenarios(cfg_rapido):
    dados, sem = _dados_erc20()
    t = experimento_erc20(dados, "logistic_regression", {}, 0.5, cfg_rapido)
    assert list(t.index) == ["teste completo", "teste só com dados ERC20",
                             "sem carteiras sem ERC20 (treino e teste)"]
    assert t.index.name == "cenario"
    assert t.loc["teste completo", "n"] == 100
    assert t.loc["teste só com dados ERC20", "n"] == int((~sem[300:]).sum())
    assert t.loc["sem carteiras sem ERC20 (treino e teste)", "n"] == int((~sem[300:]).sum())
    assert {"f1", "recall", "precision", "average_precision"} <= set(t.columns)
