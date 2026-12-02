# Escolha do modelo final (regra definida antes dos resultados)

Referência (maior roc_auc média): **gboost**

| modelo | roc_auc média | diferença p/ referência | p Holm | empata com a referência? | ordem de preferência |
|---|---|---|---|---|---|
| gboost | 0.7943 | +0.0000 | 1.0000 | sim | 4 |
| random_forest | 0.7922 | -0.0021 | 0.2617 | sim | 3 |
| mlp | 0.7875 | -0.0068 | 0.2617 | sim | 6 |
| svm | 0.7862 | -0.0082 | 0.1934 | sim | 5 |
| logreg | 0.7813 | -0.0130 | 0.0547 | sim | 1 |
| arvore | 0.7498 | -0.0445 | 0.0098 | não | 2 |

**Escolhido: logreg** (`logreg_aplicacao_comportamental_nenhum_tunado_20261130_091828`)