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
