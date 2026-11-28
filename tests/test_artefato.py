import copy

import numpy as np
import pytest

from src.artefato import carregar_modelo, salvar_modelo
from src.config import carregar_config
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
