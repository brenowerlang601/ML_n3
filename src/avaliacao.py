"""Avaliação: limiar de decisão, métricas e análises do modelo final.

O limiar é escolhido com previsões **out-of-fold** do treino (cada carteira prevista por um
modelo que não a viu), então o teste continua intocado até a avaliação final.
"""
from __future__ import annotations

import numpy as np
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
from sklearn.model_selection import StratifiedKFold, cross_val_predict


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
