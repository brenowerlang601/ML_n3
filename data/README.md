# Dados — fonte e licença

`data/raw/transaction_dataset.csv` é o **Ethereum Fraud Detection Dataset**, de **Vagif Aliyev**, publicado no Kaggle:
<https://www.kaggle.com/datasets/vagifa/ethereum-frauddetection-dataset> (versão 1, 03/01/2021).

- 9.841 linhas × 51 colunas; uma linha = uma carteira Ethereum (`Address`) com estatísticas agregadas das suas
  transações normais e de tokens ERC20.
- Alvo: `FLAG` (1 = carteira fraudulenta, 0 = legítima). 2.179 fraudes (22,1%).

## Licença

O dataset é disponibilizado sob a **Open Database License (ODbL) v1.0**
(<https://opendatacommons.org/licenses/odbl/1-0/>). Em cumprimento à licença:

- **Atribuição:** os créditos do dataset pertencem ao autor citado acima.
- **Mesma licença:** este arquivo continua sob a ODbL v1.0.
- **Modificações:** o arquivo foi reconstruído a partir dos dois lotes (70% / 30%) usados no trabalho anterior do
  grupo (pipeline de MLOps), concatenados e reordenados pela coluna `Unnamed: 0`. Nenhum valor foi alterado.
