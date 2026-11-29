# Detecção de fraude em carteiras Ethereum com Aprendizagem de Máquina

Projeto N3 de Aprendizagem de Máquina — Católica de Santa Catarina.
Grupo: Breno, Daniel, Eduarda, Eduardo e Laura.

## Introdução

Golpes com criptomoedas (phishing, esquemas Ponzi, falsos *airdrops*) usam carteiras criadas para receber o dinheiro
das vítimas e sumir. Quem movimenta fundos precisa decidir rápido se uma carteira é confiável, e não dá para investigar
cada uma manualmente.

**Objetivo.** Classificar uma carteira Ethereum como **fraudulenta** ou **legítima** a partir das estatísticas
agregadas das suas transações (quantidade, valores, intervalos, contratos, tokens ERC20), devolvendo a
**probabilidade de fraude** e as **características que mais pesaram** na decisão.

**Quem usaria.** Exchanges e custodiantes (revisar depósitos vindos de carteiras suspeitas), equipes de
compliance/AML (priorizar investigações), carteiras e plataformas DeFi (alertar o usuário antes de enviar fundos) e
auditorias de blockchain.

**Dados.** [Ethereum Fraud Detection Dataset](https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset)
(Vagif Aliyev, Kaggle, licença ODbL v1.0): 9.841 carteiras × 51 colunas, **22,1% de fraudes**. Uma linha = uma
carteira. Detalhes em [`data/README.md`](data/README.md).

## Conceitos e organização

```text
CSV ─► limpeza ─► deduplicação por endereço ─► split estratificado 80% treino / 20% teste
                                                    │
        treino ─────────────────────────────────────┤
          │ CV aninhada: 5 dobras externas (estimativa) × 3 internas (busca de hiperparâmetros)
          │   candidatos: baseline · Regressão Logística · Random Forest · XGBoost
          │   Pipeline = log com sinal → imputação pela mediana → padronização → modelo  (ajustado dentro da dobra)
          ├─► escolha do modelo: maior PR-AUC (empate dentro de 1 desvio → o mais simples)
          ├─► busca final no treino inteiro
          └─► limiar de decisão: máximo F1 nas previsões out-of-fold do treino
                                                    │
        teste ─► avaliação ÚNICA ─► análise de erros, importância por permutação, experimento ERC20
```

| Escolha | Por quê |
|---|---|
| **Deduplicar antes do split** | 25 carteiras repetidas; a mesma carteira no treino e no teste mediria memória |
| **`sign(x)·log1p(|x|)` + mediana + `StandardScaler`** | caudas muito pesadas (assimetria > 10 em 33 de 38 features); sem estado, não vaza; mediana é robusta |
| **Pré-processamento dentro do `Pipeline`** | imputação e escala ajustadas só com o treino de cada dobra (há teste automatizado disso) |
| **PR-AUC para escolher o modelo** | independe do limiar e é mais informativa que a ROC-AUC com a classe positiva minoritária |
| **CV aninhada** | o número usado para comparar modelos não é o mesmo usado para escolher hiperparâmetros: comparação sem otimismo |
| **Pesos de classe** (`class_weight`, `scale_pos_weight`) | lidam com os 22% de fraudes sem criar dados sintéticos |
| **Limiar out-of-fold** | o limiar é escolhido sem olhar o teste, com cada carteira prevista por um modelo que não a viu |
| **Teste usado uma vez** | número final honesto, depois de todas as escolhas feitas |

```text
ML_n3/
├── config.yaml              # seeds, split, CV, grades de busca, métrica de seleção, caminhos
├── data/raw/                # CSV original (ODbL)
├── src/
│   ├── dados.py             # limpeza, deduplicação, split, colunas constantes, ERC20
│   ├── preprocessamento.py  # log com sinal → mediana → padronização
│   ├── modelos.py           # candidatos, busca, CV aninhada, regra de escolha
│   ├── avaliacao.py         # limiar OOF, métricas, erros, importância, experimento ERC20
│   ├── treinar.py           # python -m src.treinar (fluxo completo)
│   ├── artefato.py          # salva/carrega o modelo final
│   └── predicao.py          # prever(carteira) com explicação; python -m src.predicao
├── notebooks/               # 01_eda · 02_modelagem · 03_avaliacao (executados, com saídas)
├── app/demo.py              # demonstração em Streamlit
├── models/                  # modelo final (joblib + árvores do XGBoost em .ubj) + metadados (json)
├── reports/                 # tabela da CV, importância e figuras
├── exemplos/                # carteira de exemplo para a CLI
└── tests/                   # 70 testes (pytest)
```

## Como executar

Requer **Python 3.12**.

```bash
git clone https://github.com/brenowerlang601/ML_n3.git && cd ML_n3
python3.12 -m venv .venv && source .venv/bin/activate   # Windows: py -3.12 -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app/demo.py                               # demonstração (http://localhost:8501)
python -m src.predicao exemplos/carteira_exemplo.json   # prevê uma carteira pela linha de comando
python -m src.treinar                                   # refaz todo o treino e a avaliação (≈ 7 min)
jupyter notebook notebooks/                             # notebooks 01 → 03

pytest -q                                               # 67 testes (≈ 40 s)
pytest -m lento                                         # executa os 3 notebooks do zero (≈ 7 min)
```

O modelo treinado já está em `models/`, então a demo e a CLI funcionam sem treinar, em Windows, Linux ou macOS (as
árvores do XGBoost ficam no formato próprio da biblioteca, que é o mesmo em qualquer sistema). Tudo usa seed fixa (42):
rodar `python -m src.treinar` de novo no mesmo sistema reproduz os mesmos números; em outro sistema operacional os
hiperparâmetros e o limiar escolhidos podem mudar um pouco (o F1 de teste variou de 0,965 para 0,962 num teste em
Windows), sem alterar as conclusões.

Como função:

```python
from src.predicao import prever
prever({"Sent tnx": 1, "Received Tnx": 3, "Unique Received From Addresses": 3, " Total ERC20 tnxs": 2})
# {'probabilidade': ..., 'classe': 'fraude' | 'legítima', 'contribuicoes': [...], 'mensagem': '...', 'avisos': [...]}
```

## Principais resultados

### Análise exploratória ([`01_eda`](notebooks/01_eda.ipynb))

- 22,1% de fraudes; 25 endereços duplicados; 7 colunas constantes; 2 categóricas com centenas de valores sujos.
- Distribuições com caudas muito pesadas, então aplicamos log com sinal.
- Na mediana, fraudes têm **vida muito curta** (≈ 5 dias entre a primeira e a última transação, contra ≈ 84 dias),
  enviam menos transações e recebem valores médios menores.
- **Achado principal:** 38% das fraudes **não têm nenhum dado ERC20**, o que nunca acontece com as legítimas.

![Ausência de dados ERC20](reports/figuras/01_ausencia_erc20.png)

### Comparação dos modelos ([`02_modelagem`](notebooks/02_modelagem.ipynb))

Validação cruzada aninhada no treino (7.852 carteiras), média ± desvio nas 5 dobras externas:

| Modelo | PR-AUC | F1 (limiar 0,5) | Precision | Recall | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline (aleatório estratificado) | 0,223 ± 0,003 | 0,227 ± 0,015 | 0,225 | 0,230 | 0,502 |
| Regressão Logística | 0,895 ± 0,022 | 0,879 ± 0,013 | 0,811 | 0,959 | 0,977 |
| Random Forest | 0,994 ± 0,001 | 0,964 ± 0,003 | 0,969 | 0,959 | 0,998 |
| **XGBoost** | **0,996 ± 0,001** | **0,973 ± 0,005** | **0,975** | **0,971** | **0,999** |

![Comparação dos modelos](reports/figuras/02_comparacao_modelos.png)

A Regressão Logística encontra quase todas as fraudes, mas com muitos falsos alarmes: a separação depende de
**interações** que as árvores capturam. Modelo final: **XGBoost** (200 árvores, profundidade 6, taxa de aprendizado 0,1).

### Avaliação no teste ([`03_avaliacao`](notebooks/03_avaliacao.ipynb))

Limiar escolhido nas previsões out-of-fold: **0,5106**. Teste com 1.964 carteiras, nunca usadas em nenhuma escolha:

| | F1 | Precision | Recall | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | **0,965** | **0,979** | **0,952** | **0,995** | **0,998** |
| Baseline | 0,244 | 0,243 | 0,245 | 0,227 | 0,513 |

415 fraudes detectadas, **21 não detectadas**, **9 alarmes falsos** e 1.519 legítimas corretas.

![Teste](reports/figuras/03_teste.png)

**Erros.** As fraudes não detectadas parecem carteiras normais: vida mais longa (≈ 170 dias), mais transações
enviadas, com dados ERC20. Os alarmes falsos são legítimas com perfil de golpe: vida curta e pouco ether recebido.

### O atalho ERC20

A feature mais importante, de longe, é `total_erc20_tnxs`. As carteiras sem dados ERC20 recebem a mediana na
imputação, e como **todas** elas são fraudes, o modelo aprendeu que "ERC20 exatamente na mediana" significa fraude.
Uma carteira montada só com medianas sai com 99% de fraude; com `total_erc20_tnxs = 0`, cai para 0,4%.

Para medir quanto do desempenho vem desse atalho:

| Cenário | F1 | Precision | Recall | PR-AUC |
|---|---:|---:|---:|---:|
| Teste completo | 0,965 | 0,979 | 0,952 | 0,995 |
| Só carteiras do teste **com** dados ERC20 | 0,947 | 0,967 | 0,929 | 0,989 |
| Re-treinado e testado **sem** carteiras sem ERC20 | **0,944** | 0,963 | 0,925 | 0,987 |

Sem o atalho, o F1 cai cerca de 2 pontos (em parte só porque as fraudes sem ERC20 eram as mais fáceis): **o modelo
continua forte**, e ~0,94 é a melhor estimativa, nesta amostra, para carteiras com dados ERC20.

![Importância por permutação](reports/figuras/03_importancia.png)

## Demonstração

`streamlit run app/demo.py` abre uma página com dois modos:

- **Carteira do conjunto de teste**: escolha uma carteira, ou use os atalhos *Fraude detectada*, *Falso positivo*,
  *Falso negativo* e *Legítima correta*. A página mostra a probabilidade, a classe prevista, a classe real e um gráfico
  com as características que mais empurraram para fraude (vermelho) ou para legítima (azul).
- **Nova carteira**: parte de uma carteira real típica (legítima ou fraudulenta) e deixa editar as 8 características
  mais importantes. A previsão e a explicação são atualizadas na hora.

Pela linha de comando:

```text
$ python -m src.predicao exemplos/carteira_exemplo.json
Probabilidade de fraude: 96.2% (limiar 0.5106)
Classe prevista: FRAUDE
Alta chance de fraude (96%). O que mais pesou para 'fraude': erc20_max_val_rec = 415855, ...
```

A explicação troca cada característica pela mediana do treino e mede quanto a probabilidade muda, então vale para
qualquer modelo. Quando campos ERC20 não são informados, a resposta traz um aviso sobre o atalho.

## Considerações finais

- Um XGBoost escolhido por **validação cruzada aninhada** detecta ~95% das fraudes com ~98% de precisão no teste, muito
  acima do baseline e da Regressão Logística.
- A EDA revelou um **artefato de coleta** (fraudes sem dados ERC20) que o modelo usa como atalho. Ele foi medido em vez
  de escondido: vale cerca de 2 pontos de F1, e o mecanismo (a imputação vira uma "assinatura") foi explicado e tratado
  na demonstração.
- **Limitações:** a amostra tem 22% de fraudes, muito acima da proporção real (em produção a precision e o F1 seriam
  menores e o limiar teria de ser recalibrado); dados estáticos de 2021, sem deriva temporal; rótulos de listas públicas (fraudes não denunciadas
  aparecem como legítimas); features agregadas, sem a sequência de transações nem o grafo de contrapartes; ~10 mil
  carteiras frente a milhões de endereços ativos.
- **Uso recomendado:** priorizar revisões humanas, não bloquear automaticamente.
- **Próximos passos:** coletar as carteiras legítimas e fraudulentas pela mesma fonte (eliminando o artefato), usar
  features de grafo (quem transaciona com quem), validar em dados mais recentes e calibrar o limiar pelo custo real de
  cada tipo de erro.
- **Relação com o trabalho anterior:** o mesmo dataset foi usado pelo grupo num pipeline de MLOps (Análise
  Preditiva), com retreinamento agendado e promoção de modelos, disponível em
  [danielfercope/ml_ops_eth](https://github.com/danielfercope/ml_ops_eth). Aqui o foco passou para a modelagem e a
  avaliação: validação aninhada, limiar, análise de erros e o artefato ERC20.

## Referências

- ALIYEV, V. *Ethereum Fraud Detection Dataset*. Kaggle, 2021. Disponível em:
  <https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset>. Acesso em: 23 nov. 2026.
- PEDREGOSA, F. et al. Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, v. 12,
  p. 2825–2830, 2011.
- CHEN, T.; GUESTRIN, C. XGBoost: A Scalable Tree Boosting System. In: *Proceedings of the 22nd ACM SIGKDD*, 2016.
  p. 785–794.
- BREIMAN, L. Random Forests. *Machine Learning*, v. 45, n. 1, p. 5–32, 2001.
- SAITO, T.; REHMSMEIER, M. The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary
  Classifiers on Imbalanced Datasets. *PLoS ONE*, v. 10, n. 3, e0118432, 2015.
- VARMA, S.; SIMON, R. Bias in error estimation when using cross-validation for model selection.
  *BMC Bioinformatics*, v. 7, 91, 2006.
- BREIMAN, L. Statistical Modeling: The Two Cultures. *Statistical Science*, v. 16, n. 3, p. 199–231, 2001
  (importância por permutação).
- Streamlit. Documentação. Disponível em: <https://docs.streamlit.io>. Acesso em: 23 nov. 2026.

## Integrantes e contribuições

O projeto teve duas etapas. A primeira foi o pipeline de MLOps, no repositório
[danielfercope/ml_ops_eth](https://github.com/danielfercope/ml_ops_eth): os arquivos de dados e ETL, votação de features,
competição e promoção de modelos, workflow e painel citados na tabela estão lá, com o histórico de commits de cada
integrante. A segunda é a fase final, neste repositório: modelagem, avaliação e demonstração.

Todos participaram da definição do problema, da escolha do dataset e da revisão final dos resultados, acompanhando cada etapa do projeto. Cada integrante ficou responsável por uma etapa do fluxo, conforme a tabela abaixo:

| Integrante | Frente | Contribuição |
|---|---|---|
| Laura | Dados, ETL e versionamento | Ingestão e pré-processamento dos dados (`01_etl.ipynb`, `src/ingestao.py`, `src/preprocessamento.py`), divisão em lotes, versionamento dos dados (`data_version`), configuração central (`config.yaml`) e relatório em PDF; README final. |
| Eduarda | Seleção e votação de features | Seleção de features por votação entre métodos (`02_votacao_features.ipynb`, `src/features.py`) e registro da tabela de votos no MLflow; Elaboração dos slides para apresentação do projeto. |
| Breno | Competição e promoção de modelos; Fase final do projeto | Treino e competição entre modelos (`03_treino_competicao.ipynb`, `src/modelagem.py`) e regra de seleção e promoção do modelo vigente (`04_selecao_promocao.ipynb`, `src/promocao.py`, `models/modelo_vigente.json`); Validação cruzada aninhada, escolha do limiar out-of-fold, avaliação única no teste, análise de erros e experimento ERC20, demonstração em Streamlit e CLI, notebooks 01–03, testes automatizados e README final. |
| Daniel | Workflow, MLflow e previsões | Workflow automatizado (`pipeline_mlops.yml`), rastreamento de experimentos no MLflow (`src/rastreio.py`), persistência entre ciclos, previsões (`05_previsoes.ipynb`); README final. |
| Eduardo | Painel de acompanhamento | Painel web em Vite + React + TypeScript (`web/`), exportação dos dados para o painel (`src/exportar_painel.py`) e deploy no GitHub Pages. |
