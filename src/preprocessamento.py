"""Pré-processamento numérico: log com sinal → imputação pela mediana → padronização.

O ``ColumnTransformer`` devolvido NÃO está ajustado: ele entra como primeiro passo do
``Pipeline`` de cada modelo, então mediana, média e desvio são calculados só com os dados de
treino de cada dobra da validação cruzada (sem vazamento para validação ou teste).

Por que cada passo (detalhes no notebook 01_eda):
- ``sign(x)·log1p(|x|)``: as features têm caudas muito pesadas (assimetria até ~80) e algumas
  aceitam negativos (saldo); o log comprime as caudas sem estado, então não vaza informação.
- mediana: robusta às caudas; preenche as 829 carteiras sem nenhum dado ERC20.
- ``StandardScaler``: a Regressão Logística é sensível à escala; para árvores é neutro.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def log_com_sinal(x):
    """``sign(x) * log1p(|x|)``: comprime caudas pesadas e aceita valores negativos."""
    return np.sign(x) * np.log1p(np.abs(x))


def montar_preprocessador(features: list[str]) -> ColumnTransformer:
    passos = Pipeline([
        ("log", FunctionTransformer(log_com_sinal, feature_names_out="one-to-one")),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    ct = ColumnTransformer(
        [("num", passos, list(features))],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return ct.set_output(transform="pandas")
