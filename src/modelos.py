"""Candidatos, busca de hiperparâmetros e validação cruzada aninhada.

Cada candidato é um ``Pipeline(pre → modelo)``: o pré-processamento é ajustado junto com o
modelo, dentro de cada dobra. A comparação usa **CV aninhada**:

    laço externo (StratifiedKFold, cv.externo dobras)  → estima o desempenho
        laço interno (RandomizedSearchCV, cv.interno)  → escolhe os hiperparâmetros
                                                          usando só o treino da dobra externa

Assim o número da tabela não é o mesmo que foi usado para escolher os hiperparâmetros, e a
comparação entre algoritmos não fica otimista.
"""
from __future__ import annotations

from math import prod

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.preprocessamento import montar_preprocessador

METRICAS = ("average_precision", "f1", "precision", "recall", "roc_auc")
PREFIXO = "modelo__"


def razao_classes(y: pd.Series) -> float:
    """legítimas / fraudes: peso da classe positiva no XGBoost."""
    y = np.asarray(y)
    positivos = int((y == 1).sum())
    if positivos == 0:
        raise ValueError("não há nenhuma fraude nos dados de treino")
    return float((y == 0).sum() / positivos)


def _estimador(algoritmo: str, y: pd.Series, cfg: dict, params: dict):
    seed = cfg["seed"]
    if algoritmo == "dummy":
        return DummyClassifier(strategy="stratified", random_state=seed)
    if algoritmo not in ("logistic_regression", "random_forest", "xgboost"):
        raise ValueError(f"algoritmo desconhecido: {algoritmo}")
    kwargs = {**cfg["modelos"][algoritmo].get("fixos", {}), **params, "random_state": seed}
    if algoritmo == "logistic_regression":
        return LogisticRegression(**kwargs)
    if algoritmo == "random_forest":
        return RandomForestClassifier(**kwargs)
    return XGBClassifier(**kwargs, scale_pos_weight=razao_classes(y))


def montar_pipeline(algoritmo: str, features: list[str], y: pd.Series, cfg: dict,
                    params: dict | None = None) -> Pipeline:
    """``Pipeline(pre → modelo)`` não ajustado. ``params`` sobrescrevem os ``fixos`` do config."""
    return Pipeline([
        ("pre", montar_preprocessador(features)),
        ("modelo", _estimador(algoritmo, y, cfg, params or {})),
    ])


def grade(algoritmo: str, cfg: dict) -> dict[str, list]:
    """Grade de busca do config, com o prefixo do passo ``modelo`` do pipeline."""
    if algoritmo == "dummy":
        return {}
    return {PREFIXO + k: list(v) for k, v in cfg["modelos"][algoritmo].get("grade", {}).items()}


def _dobras(n_splits: int, cfg: dict) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg["seed"])


def buscador(algoritmo: str, features: list[str], y: pd.Series, cfg: dict, n_splits: int):
    """``RandomizedSearchCV`` sobre o pipeline; sem grade (baseline), o próprio pipeline."""
    pipe = montar_pipeline(algoritmo, features, y, cfg)
    g = grade(algoritmo, cfg)
    if not g:
        return pipe
    return RandomizedSearchCV(
        pipe, g,
        n_iter=min(cfg["cv"]["n_iter"], prod(len(v) for v in g.values())),
        scoring=cfg["selecao"]["metrica"],
        cv=_dobras(n_splits, cfg),
        random_state=cfg["seed"],
        refit=True,
        n_jobs=1,
    )


def avaliar_cv_aninhada(algoritmo: str, X: pd.DataFrame, y: pd.Series, features: list[str],
                        cfg: dict) -> dict[str, dict]:
    """``{metrica: {"media", "desvio", "folds"}}`` medidos nas dobras externas."""
    res = cross_validate(
        buscador(algoritmo, features, y, cfg, cfg["cv"]["interno"]),
        X, y, cv=_dobras(cfg["cv"]["externo"], cfg), scoring=list(METRICAS), n_jobs=1,
    )
    saida = {}
    for m in METRICAS:
        folds = [float(v) for v in res[f"test_{m}"]]
        saida[m] = {"media": float(np.mean(folds)), "desvio": float(np.std(folds)), "folds": folds}
    return saida


def comparar_modelos(X: pd.DataFrame, y: pd.Series, features: list[str], cfg: dict,
                     algoritmos: list[str] | None = None) -> pd.DataFrame:
    """Tabela com média e desvio de cada métrica (CV aninhada), uma linha por algoritmo."""
    algoritmos = algoritmos or cfg["modelos"]["candidatos"]
    linhas = {}
    for alg in algoritmos:
        res = avaliar_cv_aninhada(alg, X, y, features, cfg)
        linhas[alg] = {f"{m}_{k}": res[m][k] for m in METRICAS for k in ("media", "desvio")}
    tabela = pd.DataFrame.from_dict(linhas, orient="index")
    tabela.index.name = "algoritmo"
    return tabela


def escolher_modelo(tabela: pd.DataFrame, cfg: dict) -> str:
    """Maior média da métrica de seleção; empate (dentro de 1 desvio do melhor) → o mais simples.

    O baseline (``dummy``) nunca é escolhido: ele só serve de referência.
    """
    m = cfg["selecao"]["metrica"]
    t = tabela.drop(index="dummy", errors="ignore")
    melhor = t[f"{m}_media"].idxmax()
    corte = t.loc[melhor, f"{m}_media"] - t.loc[melhor, f"{m}_desvio"]
    empatados = set(t.index[t[f"{m}_media"] >= corte])
    for alg in cfg["selecao"]["ordem_simplicidade"]:
        if alg in empatados:
            return alg
    return melhor


def ajustar_final(algoritmo: str, X: pd.DataFrame, y: pd.Series, features: list[str],
                  cfg: dict) -> tuple[Pipeline, dict]:
    """Busca no treino inteiro (``cv.final`` dobras) e devolve ``(pipeline ajustado, params)``."""
    est = buscador(algoritmo, features, y, cfg, cfg["cv"]["final"]).fit(X, y)
    if isinstance(est, Pipeline):
        return est, {}
    params = {k.removeprefix(PREFIXO): v for k, v in est.best_params_.items()}
    return est.best_estimator_, params
