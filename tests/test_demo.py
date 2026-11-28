import pytest
from streamlit.testing.v1 import AppTest

from src.config import caminho

APP = str(caminho("app/demo.py"))


def _app():
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def _metricas(at):
    return {m.label: m.value for m in at.metric}


@pytest.mark.integracao
def test_demo_sobe():
    at = _app()
    m = _metricas(at)
    assert m["Probabilidade de fraude"].endswith("%")
    assert m["Classe real"] in ("Fraude", "Legítima")


@pytest.mark.integracao
def test_demo_atalho_falso_positivo():
    at = _app()
    next(b for b in at.button if b.label == "Falso positivo").click().run()
    assert not at.exception
    m = _metricas(at)
    assert m["Classe prevista"] == "Fraude" and m["Classe real"] == "Legítima"


@pytest.mark.integracao
def test_demo_atalho_falso_negativo():
    at = _app()
    next(b for b in at.button if b.label == "Falso negativo").click().run()
    m = _metricas(at)
    assert m["Classe prevista"] == "Legítima" and m["Classe real"] == "Fraude"


@pytest.mark.integracao
def test_demo_nova_carteira():
    at = _app()
    at.sidebar.radio[0].set_value("Nova carteira").run()
    assert not at.exception
    m = _metricas(at)
    assert m["Probabilidade de fraude"].endswith("%")
    assert "Classe real" not in m
    assert len(at.number_input) == 8
    assert m["Classe prevista"] == "Legítima"          # parte de uma carteira legítima típica


@pytest.mark.integracao
def test_demo_nova_carteira_fraude_tipica():
    at = _app()
    at.sidebar.radio[0].set_value("Nova carteira").run()
    at.radio(key="base_nova").set_value("Carteira fraudulenta típica").run()
    assert not at.exception
    assert _metricas(at)["Classe prevista"] == "Fraude"
