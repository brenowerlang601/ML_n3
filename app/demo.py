"""Demonstração: detector de fraude em carteiras Ethereum.

    streamlit run app/demo.py

Toda a lógica de ML está em ``src/``; este arquivo só desenha o que ``src.predicao.prever`` devolve.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.artefato import carregar_modelo  # noqa: E402
from src.avaliacao import tabela_erros  # noqa: E402
from src.dados import ALVO, ID, preparar_dados  # noqa: E402
from src.predicao import carteira_tipica, prever  # noqa: E402

NOMES = {
    "total_erc20_tnxs": "Total de transações ERC20",
    "unique_received_from_addresses": "Endereços distintos que enviaram para a carteira",
    "unique_sent_to_addresses": "Endereços distintos para os quais a carteira enviou",
    "time_diff_between_first_and_last_mins": "Minutos entre a 1ª e a última transação",
    "total_transactions_including_tnx_to_create_contract": "Total de transações (inclui criação de contratos)",
    "avg_val_received": "Valor médio recebido (ETH)",
    "avg_val_sent": "Valor médio enviado (ETH)",
    "erc20_max_val_rec": "Maior valor ERC20 recebido",
    "erc20_total_ether_received": "Total ERC20 recebido",
    "erc20_min_val_rec": "Menor valor ERC20 recebido",
    "erc20_max_val_sent": "Maior valor ERC20 enviado",
    "erc20_avg_val_rec": "Valor médio ERC20 recebido",
    "total_ether_received": "Total de ether recebido",
    "total_ether_sent": "Total de ether enviado",
    "total_ether_balance": "Saldo de ether",
    "avg_min_between_received_tnx": "Minutos médios entre recebimentos",
    "avg_min_between_sent_tnx": "Minutos médios entre envios",
    "sent_tnx": "Transações enviadas",
    "received_tnx": "Transações recebidas",
    "max_value_received": "Maior valor recebido (ETH)",
    "min_value_received": "Menor valor recebido (ETH)",
}
MODO_TESTE, MODO_NOVA = "Carteira do conjunto de teste", "Nova carteira"


def nome(f: str) -> str:
    return NOMES.get(f, f)


def pct(v: float) -> str:
    return f"{v:.1%}".replace(".", ",")


@st.cache_resource
def modelo():
    return carregar_modelo()


@st.cache_data
def carteiras_teste():
    """Teste com probabilidade, previsão e tipo de acerto/erro (VP, FP, FN, VN)."""
    pipe, meta = modelo()
    teste = preparar_dados().teste
    proba = pipe.predict_proba(teste[meta["features"]])[:, 1]
    return tabela_erros(teste, teste[ALVO], proba, meta["limiar"])


def grafico_contribuicoes(contrib: list[dict]):
    itens = contrib[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.55 * len(itens) + 0.8))
    cores = ["#C44E52" if c["direcao"] == "fraude" else "#4C72B0" for c in itens]
    ax.barh([nome(c["feature"]) for c in itens], [c["efeito"] for c in itens], color=cores)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("quanto a probabilidade mudaria se a feature fosse a mediana do treino")
    ax.set_title("vermelho empurra para fraude · azul empurra para legítima", fontsize=9)
    fig.tight_layout()
    return fig


def mostrar(res: dict, real: int | None = None):
    cols = st.columns(3 if real is not None else 2)
    cols[0].metric("Probabilidade de fraude", pct(res["probabilidade"]))
    cols[1].metric("Classe prevista", res["classe"].capitalize())
    if real is not None:
        cols[2].metric("Classe real", "Fraude" if real == 1 else "Legítima")
    st.progress(min(max(res["probabilidade"], 0.0), 1.0))
    st.caption(f"Limiar de decisão: {res['limiar']:.4f} (escolhido com validação cruzada no treino)".replace(".", ","))
    (st.error if res["classe"] == "fraude" else st.success)(res["mensagem"])
    st.subheader("O que mais pesou")
    fig = grafico_contribuicoes(res["contribuicoes"])
    st.pyplot(fig)
    plt.close(fig)
    if res["campos_preenchidos"]:
        st.caption(f"{len(res['campos_preenchidos'])} campos não informados foram preenchidos com a mediana do treino.")
    for aviso in res.get("avisos", []):
        st.warning(aviso)


def _escolher(tipo: str, ordem_desc: bool):
    df = carteiras_teste()
    sub = df[df["tipo"] == tipo].sort_values("probabilidade", ascending=not ordem_desc)
    st.session_state["endereco"] = sub[ID].iloc[0]


def modo_teste(meta):
    df = carteiras_teste()
    st.sidebar.markdown("**Atalhos**")
    st.sidebar.button("Fraude detectada", on_click=_escolher, args=("VP", True), width="stretch")
    st.sidebar.button("Falso positivo", on_click=_escolher, args=("FP", True), width="stretch")
    st.sidebar.button("Falso negativo", on_click=_escolher, args=("FN", False), width="stretch")
    st.sidebar.button("Legítima correta", on_click=_escolher, args=("VN", False), width="stretch")
    if "endereco" not in st.session_state:
        _escolher("VP", True)
    endereco = st.selectbox("Carteira (endereço)", df[ID].tolist(), key="endereco")
    linha = df.loc[df[ID] == endereco].iloc[0]
    st.caption("Carteiras do conjunto de teste: o modelo nunca as viu durante o treino.")
    res = prever(linha[meta["features"]].to_dict(), *modelo())
    mostrar(res, real=int(linha[ALVO]))
    with st.expander("Ver todos os valores da carteira"):
        st.dataframe(linha[meta["features"]].rename(nome).to_frame("valor"))


BASES = {"Carteira legítima típica": 0, "Carteira fraudulenta típica": 1}


@st.cache_data
def base_tipica(classe: int) -> dict:
    _, meta = modelo()
    linha = carteira_tipica(carteiras_teste(), meta["features"], classe)
    return {f: (None if pd.isna(linha[f]) else float(linha[f])) for f in meta["features"]}


def modo_nova(meta):
    st.markdown("Ajuste as características que mais pesam para o modelo. A carteira parte de uma **carteira real "
                "típica** do conjunto de teste; as demais características ficam como nela.")
    rotulo = st.radio("Partir de", list(BASES), horizontal=True, key="base_nova")
    base = base_tipica(BASES[rotulo])
    carteira = dict(base)
    cols = st.columns(2)
    for i, f in enumerate(meta["top_features"]):
        inicial = base[f] if base[f] is not None else float(meta["medianas"][f])
        carteira[f] = cols[i % 2].number_input(nome(f), value=inicial, key=f"nova_{BASES[rotulo]}_{f}",
                                               format="%.4f")
    mostrar(prever(carteira, *modelo()))


def main():
    st.set_page_config(page_title="Detector de fraude Ethereum", page_icon="🛡️", layout="wide")
    st.title("Detector de fraude em carteiras Ethereum")
    st.write("Probabilidade de uma carteira ser fraudulenta, a partir das estatísticas das suas transações, "
             "e as características que mais pesaram na decisão.")
    _, meta = modelo()
    modo = st.sidebar.radio("Modo", [MODO_TESTE, MODO_NOVA])
    if modo == MODO_TESTE:
        modo_teste(meta)
    else:
        modo_nova(meta)
    st.info("**Limitação:** no dataset, carteiras sem nenhum dado de tokens ERC20 são sempre fraudes (artefato da "
            "coleta). O modelo aprende esse atalho; nas carteiras com dados ERC20, o F1 no teste é de cerca de 0,94 "
            "(contra 0,965 no total). A amostra tem 22% de fraudes, bem mais que na realidade, então em uso real "
            "haveria mais alarmes falsos. "
            "Use o resultado para **priorizar revisões**, não como veredito automático.")
    st.sidebar.caption(f"Modelo: {meta['algoritmo']} · treinado em {meta['n_treino']:,} carteiras".replace(",", "."))


main()
