"""Predição para novas carteiras, com explicação das features que mais pesaram.

Uso como função::

    from src.predicao import prever
    prever({"Sent tnx": 3, "Received Tnx": 1, "total ether received": 0.5})

Uso pela linha de comando (um objeto JSON ou uma lista de objetos)::

    python -m src.predicao exemplos/carteira_exemplo.json

Os nomes podem vir no formato original do Kaggle (``" Total ERC20 tnxs"``) ou já normalizados
(``total_erc20_tnxs``). Campos ausentes, ``null`` ou ``NaN`` recebem a mediana do treino e são
listados em ``campos_preenchidos``.

Explicação: para cada feature, a feature é trocada pela mediana do treino e mede-se quanto a
probabilidade de fraude muda. Funciona igual para qualquer modelo final.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from src.artefato import carregar_modelo
from src.dados import ALVO, ID, colunas_erc20, normalizar_nome, sem_erc20
from src.preprocessamento import log_com_sinal

SEMPRE_IGNORADAS = {ID, ALVO}
AVISO_ERC20 = ("Campos ERC20 não informados foram preenchidos com a mediana do treino. Nos dados de treino, "
               "esses valores aparecem nas fraudes sem nenhum dado ERC20, e o modelo associa esse padrão a fraude "
               "(artefato da coleta). Informe os campos ERC20 para um resultado confiável.")


def _valor_ausente(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _uma_carteira(carteira: dict, meta: dict) -> tuple[dict, list[str]]:
    feats = meta["features"]
    ignoradas = SEMPRE_IGNORADAS | set(meta.get("colunas_ignoradas", []))
    valores: dict[str, float] = {}
    desconhecidos = []
    for nome, v in carteira.items():
        n = normalizar_nome(nome)
        if n in ignoradas:
            continue
        if n not in feats:
            desconhecidos.append(str(nome).strip())
            continue
        if _valor_ausente(v):
            continue
        if isinstance(v, bool):
            raise ValueError(f"valor inválido para '{n}': {v!r} (esperado um número)")
        try:
            valores[n] = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"valor inválido para '{n}': {v!r} (esperado um número)") from None
        if math.isnan(valores[n]):
            del valores[n]
        elif math.isinf(valores[n]):
            raise ValueError(f"valor inválido para '{n}': {v!r} (esperado um número finito)")
    if desconhecidos:
        raise ValueError(f"campos desconhecidos: {', '.join(desconhecidos)}")
    preenchidos = [f for f in feats if f not in valores]
    linha = {f: valores.get(f, meta["medianas"][f]) for f in feats}
    return linha, preenchidos


def preparar_entrada(carteira: dict | pd.DataFrame, metadados: dict) -> tuple[pd.DataFrame, list[str]]:
    """DataFrame com as features na ordem do modelo + campos preenchidos com a mediana.

    Para um DataFrame com várias linhas, ``campos_preenchidos`` reúne os de todas as linhas.
    """
    registros = carteira.to_dict(orient="records") if isinstance(carteira, pd.DataFrame) else [carteira]
    linhas, preenchidos = [], []
    for r in registros:
        linha, p = _uma_carteira(r, metadados)
        linhas.append(linha)
        preenchidos += [f for f in p if f not in preenchidos]
    return pd.DataFrame(linhas, columns=metadados["features"]), preenchidos


def explicar(pipeline, entrada: pd.DataFrame, metadados: dict, top_n: int = 5) -> list[dict]:
    """Features que mais mudam a probabilidade quando trocadas pela mediana (1ª linha de ``entrada``)."""
    feats = metadados["features"]
    linha = entrada[feats].iloc[[0]].reset_index(drop=True)
    p0 = float(pipeline.predict_proba(linha)[0, 1])
    variacoes = pd.concat([linha] * len(feats), ignore_index=True)
    for i, f in enumerate(feats):
        variacoes.loc[i, f] = metadados["medianas"][f]
    p_alt = pipeline.predict_proba(variacoes)[:, 1]
    itens = [{
        "feature": f,
        "valor": float(linha.loc[0, f]),
        "mediana": float(metadados["medianas"][f]),
        "efeito": p0 - float(p_alt[i]),
        "direcao": "fraude" if p0 - float(p_alt[i]) > 0 else "legítima",
    } for i, f in enumerate(feats)]
    itens.sort(key=lambda c: abs(c["efeito"]), reverse=True)
    return itens[:top_n]


def _mensagem(prob: float, classe: str, contrib: list[dict]) -> str:
    rel = [c for c in contrib if c["direcao"] == classe and abs(c["efeito"]) > 1e-4][:3]
    inicio = (f"Alta chance de fraude ({prob:.0%})." if classe == "fraude"
              else f"Baixa chance de fraude ({prob:.0%}).")
    if not rel:
        return inicio
    motivos = ", ".join(f"{c['feature']} = {c['valor']:g}" for c in rel)
    return f"{inicio} O que mais pesou para '{classe}': {motivos}."


def prever(carteira: dict | pd.DataFrame, pipeline=None, metadados: dict | None = None,
           top_n: int = 5) -> dict:
    """Probabilidade de fraude, classe pelo limiar salvo e explicação, para uma carteira."""
    if pipeline is None or metadados is None:
        pipeline, metadados = carregar_modelo()
    entrada, preenchidos = preparar_entrada(carteira, metadados)
    entrada = entrada.iloc[[0]]
    prob = float(pipeline.predict_proba(entrada)[0, 1])
    limiar = float(metadados["limiar"])
    classe = "fraude" if prob >= limiar else "legítima"
    contrib = explicar(pipeline, entrada, metadados, top_n)
    avisos = [AVISO_ERC20] if set(preenchidos) & set(colunas_erc20(metadados["features"])) else []
    return {
        "probabilidade": prob,
        "classe": classe,
        "limiar": limiar,
        "contribuicoes": contrib,
        "campos_preenchidos": preenchidos,
        "mensagem": _mensagem(prob, classe, contrib),
        "avisos": avisos,
    }


def carteira_tipica(df: pd.DataFrame, features: list[str], classe: int) -> pd.Series:
    """Carteira real da ``classe`` mais próxima da mediana da própria classe (só entre as com dados ERC20).

    Serve de ponto de partida para a entrada manual: um vetor de medianas não é uma carteira real e, por causa
    da imputação, ainda imita o padrão "sem dados ERC20".
    """
    sub = df[(df[ALVO] == classe) & ~sem_erc20(df, features)]
    z = log_com_sinal(sub[features].astype(float))
    escala = z.std().replace(0, 1).fillna(1)
    distancia = ((z - z.median()) / escala).abs().sum(axis=1)
    return df.loc[distancia.idxmin()]


def formatar_resultado(resultado: dict) -> str:
    linhas = [
        f"Probabilidade de fraude: {resultado['probabilidade']:.1%} (limiar {resultado['limiar']:.4f})",
        f"Classe prevista: {resultado['classe'].upper()}",
        resultado["mensagem"],
        "Features que mais pesaram (valor → efeito na probabilidade se fosse a mediana):",
    ]
    for c in resultado["contribuicoes"]:
        linhas.append(f"  {c['feature']:<45} {c['valor']:>14g}  {c['efeito']:+.3f} → {c['direcao']}")
    if resultado["campos_preenchidos"]:
        linhas.append(f"Campos preenchidos com a mediana do treino: {len(resultado['campos_preenchidos'])}")
    linhas += [f"ATENÇÃO: {a}" for a in resultado.get("avisos", [])]
    return "\n".join(linhas)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prevê se carteiras Ethereum são fraudulentas.")
    parser.add_argument("arquivo", type=Path, help="JSON com uma carteira (objeto) ou várias (lista)")
    parser.add_argument("--top", type=int, default=5, help="quantas features explicar")
    args = parser.parse_args(argv)
    dados = json.loads(args.arquivo.read_text(encoding="utf-8"))
    carteiras = dados if isinstance(dados, list) else [dados]
    pipeline, meta = carregar_modelo()
    for i, carteira in enumerate(carteiras, 1):
        if len(carteiras) > 1:
            print(f"--- carteira {i} ---")
        print(formatar_resultado(prever(carteira, pipeline, meta, args.top)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
