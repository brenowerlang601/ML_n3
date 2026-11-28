"""Configuração do projeto e caminhos resolvidos a partir da raiz do repositório.

Os caminhos nunca dependem da pasta atual: os notebooks rodam em ``notebooks/`` e a
demo em ``app/``, e os dois precisam achar o mesmo ``config.yaml`` e os mesmos dados.
"""
from __future__ import annotations

from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
CONFIG_PADRAO = RAIZ / "config.yaml"


def caminho(rel: str | Path) -> Path:
    """Caminho absoluto de ``rel`` (relativo à raiz do repositório)."""
    return RAIZ / rel


def carregar_config(caminho_config: str | Path | None = None) -> dict:
    """Lê o ``config.yaml`` (o da raiz, por padrão)."""
    arquivo = Path(caminho_config) if caminho_config else CONFIG_PADRAO
    with open(arquivo, encoding="utf-8") as f:
        return yaml.safe_load(f)
