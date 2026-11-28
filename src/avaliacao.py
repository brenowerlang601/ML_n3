"""Avaliação: limiar de decisão, métricas e análises do modelo final.

O limiar é escolhido com previsões **out-of-fold** do treino (cada carteira prevista por um
modelo que não a viu), então o teste continua intocado até a avaliação final.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.dados import ALVO, sem_erc20
from src.modelos import montar_pipeline


def probabilidades_oof(pipeline, X, y, cfg: dict) -> np.ndarray:
    """Probabilidade de fraude de cada linha, prevista por um modelo treinado sem ela."""
    dobras = StratifiedKFold(n_splits=cfg["cv"]["final"], shuffle=True, random_state=cfg["seed"])
    return cross_val_predict(clone(pipeline), X, y, cv=dobras, method="predict_proba")[:, 1]


def escolher_limiar(y, proba) -> float:
    """Limiar que maximiza o F1 da classe fraude; empate → o menor limiar (favorece o recall)."""
    y, proba = np.asarray(y), np.asarray(proba)
    precisao, revocacao, limiares = precision_recall_curve(y, proba)
    p, r = precisao[:-1], revocacao[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    melhores = np.isclose(f1, f1.max())
    return round(float(limiares[melhores].min()), 4)


def metricas(y, proba, limiar: float) -> dict:
    """Métricas da classe fraude no limiar dado + matriz de confusão."""
    y, proba = np.asarray(y).astype(int), np.asarray(proba)
    pred = (proba >= limiar).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    ambas = len(np.unique(y)) > 1
    return {
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "average_precision": float(average_precision_score(y, proba)) if ambas else float("nan"),
        "roc_auc": float(roc_auc_score(y, proba)) if ambas else float("nan"),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn), "n": int(len(y)),
    }


# --------------------------------------------------------------------------- #
# Análises do modelo final
# --------------------------------------------------------------------------- #
def tabela_erros(df: pd.DataFrame, y, proba, limiar: float) -> pd.DataFrame:
    """Cópia de ``df`` com ``probabilidade``, ``previsto`` e ``tipo`` (VP, FP, FN, VN)."""
    y, proba = np.asarray(y).astype(int), np.asarray(proba)
    prev = (proba >= limiar).astype(int)
    tipo = np.select([(y == 1) & (prev == 1), (y == 0) & (prev == 1), (y == 1) & (prev == 0)],
                     ["VP", "FP", "FN"], default="VN")
    return df.assign(probabilidade=proba, previsto=prev, tipo=tipo)


def importancia_permutacao(pipeline, X: pd.DataFrame, y, cfg: dict, n_repeats: int = 10) -> pd.DataFrame:
    """Queda média da métrica de seleção ao embaralhar cada feature (maior = mais importante)."""
    res = permutation_importance(pipeline, X, y, scoring=cfg["selecao"]["metrica"],
                                 n_repeats=n_repeats, random_state=cfg["seed"], n_jobs=1)
    tabela = pd.DataFrame({"feature": list(X.columns), "media": res.importances_mean,
                           "desvio": res.importances_std})
    return tabela.sort_values("media", ascending=False, kind="stable").reset_index(drop=True)


def experimento_erc20(dados, algoritmo: str, params: dict, limiar: float, cfg: dict) -> pd.DataFrame:
    """Quanto do desempenho vem do artefato "fraude sem nenhum dado ERC20"?

    - ``teste completo``: modelo treinado no treino inteiro, avaliado no teste inteiro;
    - ``teste só com dados ERC20``: o mesmo modelo, só nas carteiras do teste com dados ERC20;
    - ``sem carteiras sem ERC20 (treino e teste)``: modelo re-treinado sem as carteiras sem ERC20
      e avaliado só nas carteiras do teste com dados ERC20 (o atalho deixa de existir).
    """
    feats = dados.features
    tr, te = dados.treino, dados.teste
    com_tr, com_te = ~sem_erc20(tr, feats), ~sem_erc20(te, feats)

    completo = montar_pipeline(algoritmo, feats, tr[ALVO], cfg, params).fit(tr[feats], tr[ALVO])
    p_te = completo.predict_proba(te[feats])[:, 1]

    tr2 = tr[com_tr]
    sem_atalho = montar_pipeline(algoritmo, feats, tr2[ALVO], cfg, params).fit(tr2[feats], tr2[ALVO])
    te2 = te[com_te]

    linhas = {
        "teste completo": metricas(te[ALVO], p_te, limiar),
        "teste só com dados ERC20": metricas(te.loc[com_te, ALVO], p_te[com_te.to_numpy()], limiar),
        "sem carteiras sem ERC20 (treino e teste)":
            metricas(te2[ALVO], sem_atalho.predict_proba(te2[feats])[:, 1], limiar),
    }
    tabela = pd.DataFrame.from_dict(linhas, orient="index")
    tabela.index.name = "cenario"
    return tabela
