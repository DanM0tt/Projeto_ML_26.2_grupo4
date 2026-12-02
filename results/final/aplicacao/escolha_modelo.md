# Escolha do modelo final (regra definida antes dos resultados)

Referência (maior roc_auc média): **gboost**

| modelo | roc_auc média | diferença p/ referência | p Holm | empata com a referência? | ordem de preferência |
|---|---|---|---|---|---|
| gboost | 0.7783 | +0.0000 | 1.0000 | sim | 4 |
| random_forest | 0.7743 | -0.0039 | 0.2324 | sim | 3 |
| svm | 0.7685 | -0.0098 | 0.1289 | sim | 5 |
| logreg | 0.7668 | -0.0115 | 0.0586 | sim | 1 |
| mlp | 0.7606 | -0.0176 | 0.0234 | não | 6 |
| arvore | 0.7495 | -0.0288 | 0.0098 | não | 2 |

**Escolhido: logreg** (`logreg_aplicacao_nenhum_tunado_aplicacao_20261130_091836`)