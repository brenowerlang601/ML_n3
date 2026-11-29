"""Treino de ponta a ponta do modelo final.

    python -m src.treinar

1. prepara os dados (limpeza, deduplicação, split 80/20 estratificado);
2. compara os candidatos com validação cruzada aninhada no treino → ``reports/comparacao_cv.csv``;
3. escolhe o algoritmo (maior PR-AUC; empate → o mais simples);
4. busca os hiperparâmetros no treino inteiro e ajusta o modelo final;
5. escolhe o limiar com previsões out-of-fold do treino;
6. avalia UMA vez no teste (modelo final e baseline) e mede a importância por permutação;
7. salva ``models/modelo_final.joblib``, ``models/modelo_final_xgb.ubj`` (árvores, se o modelo
   final for XGBoost) e ``models/modelo_final.json``.
"""
from __future__ import annotations

import platform
from datetime import datetime, timezone

import pandas as pd
import sklearn
import xgboost

from src.artefato import salvar_modelo
from src.avaliacao import escolher_limiar, importancia_permutacao, metricas, probabilidades_oof
from src.config import caminho, carregar_config
from src.dados import ALVO, preparar_dados
from src.modelos import ajustar_final, comparar_modelos, escolher_modelo


def executar_treino(cfg: dict | None = None, algoritmos: list[str] | None = None,
                    salvar: bool = True) -> dict:
    cfg = cfg or carregar_config()
    dados = preparar_dados(cfg)
    feats = dados.features
    X, y = dados.treino[feats], dados.treino[ALVO]
    X_te, y_te = dados.teste[feats], dados.teste[ALVO]

    tabela = comparar_modelos(X, y, feats, cfg, algoritmos)
    if salvar:
        arq = caminho(cfg["saida"]["comparacao"])
        arq.parent.mkdir(parents=True, exist_ok=True)
        tabela.to_csv(arq)

    algoritmo = escolher_modelo(tabela, cfg)
    modelo, params = ajustar_final(algoritmo, X, y, feats, cfg)

    proba_oof = probabilidades_oof(modelo, X, y, cfg)
    limiar = escolher_limiar(y, proba_oof)

    baseline, _ = ajustar_final("dummy", X, y, feats, cfg)

    # importância por permutação no teste: o que o modelo final usa em dados que não viu
    importancia = importancia_permutacao(modelo, X_te, y_te, cfg)
    if salvar:
        arq = caminho(cfg["saida"]["importancia"])
        arq.parent.mkdir(parents=True, exist_ok=True)
        importancia.to_csv(arq, index=False)
    metadados = {
        "algoritmo": algoritmo,
        "hiperparametros": params,
        "limiar": limiar,
        "features": feats,
        "colunas_ignoradas": sorted(dados.descartadas),
        "medianas": {f: float(v) for f, v in X.median().items()},
        "top_features": list(importancia["feature"][:8]),
        "metricas_cv": tabela.to_dict(orient="index"),
        "metricas_oof": metricas(y, proba_oof, limiar),
        "metricas_teste": metricas(y_te, modelo.predict_proba(X_te)[:, 1], limiar),
        "metricas_teste_baseline": metricas(y_te, baseline.predict_proba(X_te)[:, 1], limiar),
        "n_treino": int(len(X)),
        "n_teste": int(len(X_te)),
        "versoes": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                    "xgboost": xgboost.__version__, "pandas": pd.__version__},
        "data_treino": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if salvar:
        salvar_modelo(modelo, metadados, cfg)
    return metadados


def resumo(meta: dict) -> str:
    cv = meta["metricas_cv"][meta["algoritmo"]]
    te, base = meta["metricas_teste"], meta["metricas_teste_baseline"]
    return "\n".join([
        f"Modelo escolhido: {meta['algoritmo']} {meta['hiperparametros']}",
        f"CV aninhada (treino): PR-AUC {cv['average_precision_media']:.4f} ± {cv['average_precision_desvio']:.4f}"
        f" | F1@0,5 {cv['f1_media']:.4f} ± {cv['f1_desvio']:.4f}",
        f"Limiar (OOF): {meta['limiar']:.4f} | F1 OOF {meta['metricas_oof']['f1']:.4f}",
        f"Teste ({meta['n_teste']} carteiras): F1 {te['f1']:.4f} | precision {te['precision']:.4f}"
        f" | recall {te['recall']:.4f} | PR-AUC {te['average_precision']:.4f} | ROC-AUC {te['roc_auc']:.4f}",
        f"  matriz: VP {te['tp']} FP {te['fp']} FN {te['fn']} VN {te['tn']}",
        f"Baseline no teste: F1 {base['f1']:.4f} | PR-AUC {base['average_precision']:.4f}",
    ])


def main() -> None:
    print(resumo(executar_treino()))


if __name__ == "__main__":
    main()
