"""Carga, limpeza, deduplicação e separação treino/teste do dataset de fraude Ethereum.

Fluxo (``preparar_dados``)::

    CSV original ─► limpar ─► deduplicar ─► separar_treino_teste ─► remover constantes (só olhando o treino)

Nada aqui depende de estatísticas do conjunto inteiro: a limpeza é coluna a coluna, a
deduplicação usa só o identificador e as colunas constantes são detectadas apenas no
treino. Imputação e padronização ficam no ``Pipeline`` do modelo (``src.preprocessamento``),
para serem ajustadas dentro de cada dobra da validação cruzada.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import caminho, carregar_config

ID, ALVO = "address", "flag"


def normalizar_nome(coluna: str) -> str:
    """``' ERC20 total Ether received'`` → ``'erc20_total_ether_received'``."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(coluna).strip()).strip("_").lower()


def carregar_bruto(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or carregar_config()
    return pd.read_csv(caminho(cfg["dados"]["csv"]))


def motivos_descarte(cfg: dict) -> dict[str, str]:
    """Colunas que nunca viram feature, já com o nome normalizado, e o motivo."""
    d = cfg["dados"]
    motivos = {normalizar_nome(c): "identificador" for c in d["colunas_descartadas"]}
    motivos |= {normalizar_nome(c): "categórica de alta cardinalidade" for c in d["categoricas_descartadas"]}
    return motivos


def limpar(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Padroniza os nomes em snake_case e remove identificadores e categóricas descartadas."""
    d = cfg["dados"]
    df = df.copy()
    renomear = {c: normalizar_nome(c) for c in df.columns}
    renomear[next(c for c in df.columns if c.strip() == d["id"])] = ID
    renomear[next(c for c in df.columns if c.strip() == d["alvo"])] = ALVO
    df = df.rename(columns=renomear)
    df = df.drop(columns=[c for c in motivos_descarte(cfg) if c in df.columns])
    df[ID] = df[ID].astype(str).str.strip().str.lower()
    df[ALVO] = df[ALVO].astype(int)
    return df


def deduplicar(df: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por carteira (a primeira ocorrência), para a mesma carteira não cair em treino e teste."""
    return df.drop_duplicates(subset=ID, keep="first").reset_index(drop=True)


def separar_treino_teste(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold-out estratificado pelo alvo, com seed fixa."""
    treino, teste = train_test_split(
        df, test_size=cfg["split"]["teste"], stratify=df[ALVO], random_state=cfg["seed"]
    )
    return treino.reset_index(drop=True), teste.reset_index(drop=True)


def colunas_constantes(treino: pd.DataFrame, candidatas: list[str]) -> list[str]:
    """Colunas com no máximo 1 valor distinto NO TREINO (val/teste não são olhados)."""
    return [c for c in candidatas if treino[c].nunique(dropna=True) <= 1]


def colunas_erc20(features: list[str]) -> list[str]:
    """Features que vêm das transações de tokens ERC20."""
    return [f for f in features if f.startswith("erc20") or f == "total_erc20_tnxs"]


def sem_erc20(df: pd.DataFrame, features: list[str]) -> pd.Series:
    """True para as carteiras sem nenhum dado ERC20 (todas as colunas ERC20 ausentes)."""
    cols = colunas_erc20(features)
    return df[cols].isna().all(axis=1)


@dataclass
class Dados:
    treino: pd.DataFrame
    teste: pd.DataFrame
    features: list[str]
    descartadas: dict[str, str] = field(default_factory=dict)


def preparar_dados(cfg: dict | None = None) -> Dados:
    """CSV → limpeza → deduplicação → split estratificado → remoção das constantes do treino."""
    cfg = cfg or carregar_config()
    df = deduplicar(limpar(carregar_bruto(cfg), cfg))
    treino, teste = separar_treino_teste(df, cfg)

    candidatas = [c for c in df.columns if c not in (ID, ALVO)]
    constantes = colunas_constantes(treino, candidatas)
    features = [c for c in candidatas if c not in constantes]
    descartadas = motivos_descarte(cfg) | {c: "constante no treino" for c in constantes}

    colunas = [ID, ALVO, *features]
    return Dados(treino[colunas], teste[colunas], features, descartadas)
