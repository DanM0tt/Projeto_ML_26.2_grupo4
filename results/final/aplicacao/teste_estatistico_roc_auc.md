# Teste estatístico – métrica: roc_auc (10 rodadas CV 5x2)

| run | média | dp |
|---|---|---|
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | 0.5000 | 0.0000 |
| arvore_aplicacao_nenhum_tunado_aplicacao_20261130_142045 | 0.7495 | 0.0146 |
| gboost_aplicacao_nenhum_tunado_aplicacao_20261201_041153 | 0.7783 | 0.0166 |
| logreg_aplicacao_nenhum_tunado_aplicacao_20261130_091836 | 0.7668 | 0.0187 |
| mlp_aplicacao_nenhum_tunado_aplicacao_20261130_233009 | 0.7606 | 0.0160 |
| random_forest_aplicacao_nenhum_tunado_aplicacao_20261130_145512 | 0.7743 | 0.0165 |
| svm_aplicacao_nenhum_tunado_aplicacao_20261130_092127 | 0.7685 | 0.0172 |

**Friedman**: estatística=40.071, p=0.0000 -> há diferença significativa (α=0,05)

| A | B | média A − B | p Wilcoxon | p Holm | significativo? |
|---|---|---|---|---|---|
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | arvore_aplicacao_nenhum_tunado_aplicacao_20261130_142045 | -0.2495 | 0.0020 | 0.0410 | sim |
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | gboost_aplicacao_nenhum_tunado_aplicacao_20261201_041153 | -0.2783 | 0.0020 | 0.0410 | sim |
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | logreg_aplicacao_nenhum_tunado_aplicacao_20261130_091836 | -0.2668 | 0.0020 | 0.0410 | sim |
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | mlp_aplicacao_nenhum_tunado_aplicacao_20261130_233009 | -0.2606 | 0.0020 | 0.0410 | sim |
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | random_forest_aplicacao_nenhum_tunado_aplicacao_20261130_145512 | -0.2743 | 0.0020 | 0.0410 | sim |
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | svm_aplicacao_nenhum_tunado_aplicacao_20261130_092127 | -0.2685 | 0.0020 | 0.0410 | sim |
| arvore_aplicacao_nenhum_tunado_aplicacao_20261130_142045 | gboost_aplicacao_nenhum_tunado_aplicacao_20261201_041153 | -0.0288 | 0.0020 | 0.0410 | sim |
| arvore_aplicacao_nenhum_tunado_aplicacao_20261130_142045 | logreg_aplicacao_nenhum_tunado_aplicacao_20261130_091836 | -0.0172 | 0.0098 | 0.1074 | não |
| arvore_aplicacao_nenhum_tunado_aplicacao_20261130_142045 | mlp_aplicacao_nenhum_tunado_aplicacao_20261130_233009 | -0.0111 | 0.0840 | 0.5879 | não |
| arvore_aplicacao_nenhum_tunado_aplicacao_20261130_142045 | random_forest_aplicacao_nenhum_tunado_aplicacao_20261130_145512 | -0.0248 | 0.0020 | 0.0410 | sim |
| arvore_aplicacao_nenhum_tunado_aplicacao_20261130_142045 | svm_aplicacao_nenhum_tunado_aplicacao_20261130_092127 | -0.0190 | 0.0059 | 0.0762 | não |
| gboost_aplicacao_nenhum_tunado_aplicacao_20261201_041153 | logreg_aplicacao_nenhum_tunado_aplicacao_20261130_091836 | +0.0115 | 0.0195 | 0.1953 | não |
| gboost_aplicacao_nenhum_tunado_aplicacao_20261201_041153 | mlp_aplicacao_nenhum_tunado_aplicacao_20261130_233009 | +0.0176 | 0.0059 | 0.0762 | não |
| gboost_aplicacao_nenhum_tunado_aplicacao_20261201_041153 | random_forest_aplicacao_nenhum_tunado_aplicacao_20261130_145512 | +0.0039 | 0.2324 | 0.9297 | não |
| gboost_aplicacao_nenhum_tunado_aplicacao_20261201_041153 | svm_aplicacao_nenhum_tunado_aplicacao_20261130_092127 | +0.0098 | 0.0645 | 0.5156 | não |
| logreg_aplicacao_nenhum_tunado_aplicacao_20261130_091836 | mlp_aplicacao_nenhum_tunado_aplicacao_20261130_233009 | +0.0061 | 0.4316 | 0.9297 | não |
| logreg_aplicacao_nenhum_tunado_aplicacao_20261130_091836 | random_forest_aplicacao_nenhum_tunado_aplicacao_20261130_145512 | -0.0076 | 0.1602 | 0.8008 | não |
| logreg_aplicacao_nenhum_tunado_aplicacao_20261130_091836 | svm_aplicacao_nenhum_tunado_aplicacao_20261130_092127 | -0.0018 | 0.6250 | 0.9297 | não |
| mlp_aplicacao_nenhum_tunado_aplicacao_20261130_233009 | random_forest_aplicacao_nenhum_tunado_aplicacao_20261130_145512 | -0.0137 | 0.0273 | 0.2461 | não |
| mlp_aplicacao_nenhum_tunado_aplicacao_20261130_233009 | svm_aplicacao_nenhum_tunado_aplicacao_20261130_092127 | -0.0079 | 0.1309 | 0.7852 | não |
| random_forest_aplicacao_nenhum_tunado_aplicacao_20261130_145512 | svm_aplicacao_nenhum_tunado_aplicacao_20261130_092127 | +0.0058 | 0.2754 | 0.9297 | não |

Obs.: rodadas de CV não são totalmente independentes (folds compartilham dados de treino); trate o p-valor como indicativo e comente isso no relatório.