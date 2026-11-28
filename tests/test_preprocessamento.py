import numpy as np
import pandas as pd

from src.preprocessamento import log_com_sinal, montar_preprocessador

FEATS = ["a", "b"]


def test_log_com_sinal():
    out = log_com_sinal(np.array([-9.0, 0.0, 9.0]))
    np.testing.assert_allclose(out, [-np.log(10), 0.0, np.log(10)])


def test_preprocessador_mantem_nomes():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0.0, 5.0, 10.0], "extra": [7, 7, 7]})
    out = montar_preprocessador(FEATS).fit_transform(df)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == FEATS


def test_imputacao_usa_mediana_do_treino():
    treino = pd.DataFrame({"a": [0.0, 9.0, 99.0], "b": [1.0, 2.0, 3.0]})
    pre = montar_preprocessador(FEATS).fit(treino)
    linha_mediana = pre.transform(pd.DataFrame({"a": [9.0], "b": [2.0]}))
    linha_nan = pre.transform(pd.DataFrame({"a": [np.nan], "b": [2.0]}))
    np.testing.assert_allclose(linha_nan.to_numpy(), linha_mediana.to_numpy())


def test_valores_extremos_sem_erro():
    rng = np.random.default_rng(0)
    treino = pd.DataFrame({"a": rng.normal(size=50), "b": rng.exponential(size=50)})
    pre = montar_preprocessador(FEATS).fit(treino)
    out = pre.transform(pd.DataFrame({"a": [-5.0], "b": [1e12]}))
    assert np.isfinite(out.to_numpy()).all()
