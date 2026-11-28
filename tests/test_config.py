import pandas as pd
import pytest

from src.config import caminho, carregar_config


def test_carrega_config_padrao():
    cfg = carregar_config()
    assert cfg["seed"] == 42
    assert cfg["split"]["teste"] == 0.20


def test_caminho_independe_do_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert caminho("config.yaml").exists()
    assert carregar_config()["seed"] == 42


@pytest.mark.integracao
def test_csv_original_integro():
    cfg = carregar_config()
    df = pd.read_csv(caminho(cfg["dados"]["csv"]))
    assert df.shape == (9841, 51)
    assert int(df["FLAG"].sum()) == 2179
