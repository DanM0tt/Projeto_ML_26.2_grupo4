# runs/ – cada execução registrada

Cada pasta é uma execução do pipeline, criada automaticamente por `executar.py` ou `tunar.py`. Nenhum número do
relatório é digitado à mão: todos saem destas pastas.

## Como ler o nome

`<modelo>_<cenário>_<balanceamento>_<etiqueta>_<data>_<hora>`

| Parte | Valores |
|---|---|
| modelo | `logreg`, `svm`, `arvore`, `random_forest`, `gboost`, `mlp`, `dummy` (referência que chuta) |
| cenário | `aplicacao` (só cadastro) ou `aplicacao_comportamental` (cadastro + histórico) |
| balanceamento | `nenhum`, `class_weight` ou `smote` |
| etiqueta | `base`, `bal_class_weight`, `bal_smote`, `cen_aplicacao`, `selecao`, `macro`, `com_municipio` (testes de hipótese); `tune` (busca do Optuna); `tunado` e `tunado_aplicacao` (modelo final de cada cenário) |

Quais pastas são as oficiais de cada modelo está em `entregas/<modelo>/runs.yaml`.

## O que tem em cada pasta

| Arquivo | Conteúdo |
|---|---|
| `config.yaml` | configuração exata usada |
| `features.yaml` | colunas que entraram no modelo |
| `cv_por_fold.csv` | métricas de cada uma das 10 rodadas da validação cruzada |
| `metricas_validacao.json` | média e desvio das métricas na validação |
| `metricas_teste.json` | métricas no teste, com intervalo de 95% (só nas pastas `tunado`) |
| `log.txt` | registro da execução |
| `explicabilidade/` | importância, PDP, razões de chances e LIME (só no modelo final e na referência) |
| `trials.csv`, `melhores_params.yaml`, `config_tunada.yaml` | tentativas e resultado do Optuna (pastas `tune`) |

As previsões por cliente (`oof.csv`, `preds_teste.csv`) e os modelos treinados (`modelo.joblib`) não são versionados,
porque contêm dados da Praso. São recriados ao rodar o projeto com os dados.
