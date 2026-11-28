"""Persistência do modelo final: ``Pipeline`` em joblib + metadados em JSON."""
from __future__ import annotations

import json

import joblib

from src.config import caminho, carregar_config


def _json_padrao(obj):
    """Converte tipos do numpy para tipos do Python ao gravar o JSON."""
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"não serializável: {type(obj)}")


def salvar_modelo(pipeline, metadados: dict, cfg: dict | None = None) -> None:
    cfg = cfg or carregar_config()
    arq_modelo, arq_meta = caminho(cfg["saida"]["modelo"]), caminho(cfg["saida"]["metadados"])
    arq_modelo.parent.mkdir(parents=True, exist_ok=True)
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
    return joblib.load(arq_modelo), json.loads(arq_meta.read_text(encoding="utf-8"))
