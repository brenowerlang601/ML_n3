# Detecção de fraude em carteiras Ethereum com Aprendizagem de Máquina

Projeto N3 de Aprendizagem de Máquina — Católica de Santa Catarina.
Grupo: Breno, Daniel, Eduarda, Eduardo e Laura.

## Objetivo

Classificar uma carteira Ethereum como **fraudulenta** ou **legítima** a partir das estatísticas agregadas das suas
transações (quantidade, valores, intervalos, contratos, tokens ERC20), devolvendo a **probabilidade de fraude** e as
**features que mais pesaram** na decisão.

**Quem usaria:** exchanges e custodiantes (bloquear ou revisar depósitos de carteiras suspeitas), equipes de
compliance/AML (priorizar investigações), carteiras e plataformas DeFi (alertar o usuário antes de enviar fundos) e
auditorias de blockchain.

**Dados:** [Ethereum Fraud Detection Dataset](https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset)
(Vagif Aliyev, Kaggle, licença ODbL v1.0): 9.841 carteiras × 51 colunas, 22,1% de fraudes. Detalhes em
[`data/README.md`](data/README.md).

## Como executar

Requer **Python 3.12**.

```bash
git clone git@github.com:brenowerlang601/ML_n3.git && cd ML_n3
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest -q                                              # testes
python -m src.treinar                                  # treina e avalia (≈ 7 min), grava models/ e reports/
python -m src.predicao exemplos/carteira_exemplo.json  # prevê uma carteira nova
```

O modelo treinado já está versionado em `models/`, então a predição funciona sem treinar de novo.

## Como funciona

```text
CSV ─► limpeza (nomes, identificadores, categóricas sujas) ─► deduplicação por endereço
    ─► split estratificado 80% treino / 20% teste
    ─► treino: CV aninhada (5 dobras externas × 3 internas) compara baseline, Regressão Logística, Random Forest e XGBoost
         Pipeline = log com sinal → imputação pela mediana → padronização → modelo   (ajustado dentro de cada dobra)
    ─► escolha do modelo pela PR-AUC (empate → o mais simples)
    ─► limiar de decisão escolhido com previsões out-of-fold do treino (máximo F1)
    ─► avaliação ÚNICA no teste
```

## Principais resultados

Validação cruzada aninhada no treino (7.852 carteiras), média ± desvio das 5 dobras externas:

| Modelo | PR-AUC | F1 (limiar 0,5) | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline (aleatório estratificado) | 0,223 ± 0,003 | 0,227 ± 0,015 | 0,225 | 0,230 | 0,502 |
| Regressão Logística | 0,895 ± 0,022 | 0,879 ± 0,013 | 0,811 | 0,959 | 0,977 |
| Random Forest | 0,994 ± 0,001 | 0,964 ± 0,003 | 0,969 | 0,959 | 0,998 |
| **XGBoost** | **0,996 ± 0,001** | **0,973 ± 0,005** | **0,975** | **0,971** | **0,999** |

Modelo final: **XGBoost** (200 árvores, profundidade 6, taxa de aprendizado 0,1), limiar **0,5106**.

Teste (1.964 carteiras nunca usadas em nenhuma escolha):

| | F1 | Precision | Recall | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **0,965** | **0,979** | **0,952** | **0,995** | **0,998** |
| Baseline | 0,244 | 0,243 | 0,245 | 0,227 | 0,513 |

Matriz de confusão no teste: 415 fraudes detectadas, 21 fraudes não detectadas, 9 alarmes falsos e 1.519 carteiras
legítimas corretas.

> **Ressalva importante:** 38% das fraudes não têm nenhum dado de tokens ERC20, o que nunca acontece com carteiras
> legítimas. Isso é um artefato da coleta dos dados e dá ao modelo um atalho; parte do desempenho acima pode não se
> repetir em dados reais.

## Integrantes e contribuições

| Integrante | Contribuição |
|---|---|
| Breno | _a preencher pelo grupo_ |
| Daniel | _a preencher pelo grupo_ |
| Eduarda | _a preencher pelo grupo_ |
| Eduardo | _a preencher pelo grupo_ |
| Laura | _a preencher pelo grupo_ |
