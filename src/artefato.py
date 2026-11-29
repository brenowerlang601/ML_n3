"""Persistência do modelo final: ``Pipeline`` em joblib + metadados em JSON.

Quando o modelo final é um XGBoost, as árvores são gravadas à parte, no formato próprio do
XGBoost (``save_model``, UBJSON), e o joblib guarda o pipeline com o XGBoost "vazio" (só os
hiperparâmetros). Motivo: dentro de um pickle/joblib o XGBoost grava também o estado interno
do gerador de números aleatórios, cujo formato muda de um sistema para outro. Um modelo
salvo assim no Linux ou no macOS falha ao abrir no Windows ("input stream corrupted"). O
formato do ``save_model`` é o que a biblioteca garante entre sistemas.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import caminho, carregar_config


def _json_padrao(obj):
    """Converte tipos do numpy para tipos do Python ao gravar o JSON."""
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"não serializável: {type(obj)}")


def caminho_xgboost(arq_modelo: Path) -> Path:
    """``models/modelo_final.joblib`` → ``models/modelo_final_xgb.ubj``."""
    return arq_modelo.with_name(arq_modelo.stem + "_xgb.ubj")


def salvar_modelo(pipeline, metadados: dict, cfg: dict | None = None) -> None:
    cfg = cfg or carregar_config()
    arq_modelo, arq_meta = caminho(cfg["saida"]["modelo"]), caminho(cfg["saida"]["metadados"])
    arq_xgb = caminho_xgboost(arq_modelo)
    arq_modelo.parent.mkdir(parents=True, exist_ok=True)

    nome, modelo = pipeline.steps[-1]
    if isinstance(modelo, XGBClassifier):
        modelo.save_model(arq_xgb)
        # mesmo pipeline, com o XGBoost sem as árvores (elas voltam do arquivo .ubj ao carregar)
        joblib.dump(Pipeline([*pipeline.steps[:-1], (nome, clone(modelo))]), arq_modelo)
    else:
        arq_xgb.unlink(missing_ok=True)  # não deixa árvores de um treino anterior para trás
        joblib.dump(pipeline, arq_modelo)

    arq_meta.write_text(json.dumps(metadados, indent=2, ensure_ascii=False, default=_json_padrao) + "\n",
                        encoding="utf-8")


def carregar_modelo(cfg: dict | None = None):
    """``(pipeline, metadados)`` do modelo final salvo por ``python -m src.treinar``."""
    cfg = cfg or carregar_config()
    arq_modelo, arq_meta = caminho(cfg["saida"]["modelo"]), caminho(cfg["saida"]["metadados"])
    if not arq_modelo.exists() or not arq_meta.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em {cfg['saida']['modelo']}: rode `python -m src.treinar`"
        )
    pipeline = joblib.load(arq_modelo)
    modelo = pipeline.steps[-1][1]
    if isinstance(modelo, XGBClassifier):
        arq_xgb = caminho_xgboost(arq_modelo)
        if not arq_xgb.exists():
            raise FileNotFoundError(
                f"Faltam as árvores do XGBoost ({arq_xgb.name}): rode `python -m src.treinar`"
            )
        modelo.load_model(arq_xgb)
    return pipeline, json.loads(arq_meta.read_text(encoding="utf-8"))
