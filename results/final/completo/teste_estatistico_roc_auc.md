# Teste estatístico – métrica: roc_auc (10 rodadas CV 5x2)

| run | média | dp |
|---|---|---|
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | 0.5000 | 0.0000 |
| arvore_aplicacao_comportamental_nenhum_tunado_20261130_142036 | 0.7498 | 0.0170 |
| gboost_aplicacao_comportamental_nenhum_tunado_20261201_041028 | 0.7943 | 0.0172 |
| logreg_aplicacao_comportamental_nenhum_tunado_20261130_091828 | 0.7813 | 0.0192 |
| mlp_aplicacao_comportamental_nenhum_tunado_20261130_232913 | 0.7875 | 0.0134 |
| random_forest_aplicacao_comportamental_nenhum_tunado_20261130_145044 | 0.7922 | 0.0171 |
| svm_aplicacao_comportamental_nenhum_tunado_20261130_092040 | 0.7862 | 0.0118 |

**Friedman**: estatística=42.000, p=0.0000 -> há diferença significativa (α=0,05)

| A | B | média A − B | p Wilcoxon | p Holm | significativo? |
|---|---|---|---|---|---|
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | arvore_aplicacao_comportamental_nenhum_tunado_20261130_142036 | -0.2498 | 0.0020 | 0.0410 | sim |
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | gboost_aplicacao_comportamental_nenhum_tunado_20261201_041028 | -0.2943 | 0.0020 | 0.0410 | sim |
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | logreg_aplicacao_comportamental_nenhum_tunado_20261130_091828 | -0.2813 | 0.0020 | 0.0410 | sim |
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | mlp_aplicacao_comportamental_nenhum_tunado_20261130_232913 | -0.2875 | 0.0020 | 0.0410 | sim |
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | random_forest_aplicacao_comportamental_nenhum_tunado_20261130_145044 | -0.2922 | 0.0020 | 0.0410 | sim |
| dummy_aplicacao_comportamental_nenhum_20261201_105228 | svm_aplicacao_comportamental_nenhum_tunado_20261130_092040 | -0.2862 | 0.0020 | 0.0410 | sim |
| arvore_aplicacao_comportamental_nenhum_tunado_20261130_142036 | gboost_aplicacao_comportamental_nenhum_tunado_20261201_041028 | -0.0445 | 0.0020 | 0.0410 | sim |
| arvore_aplicacao_comportamental_nenhum_tunado_20261130_142036 | logreg_aplicacao_comportamental_nenhum_tunado_20261130_091828 | -0.0315 | 0.0059 | 0.0645 | não |
| arvore_aplicacao_comportamental_nenhum_tunado_20261130_142036 | mlp_aplicacao_comportamental_nenhum_tunado_20261130_232913 | -0.0377 | 0.0020 | 0.0410 | sim |
| arvore_aplicacao_comportamental_nenhum_tunado_20261130_142036 | random_forest_aplicacao_comportamental_nenhum_tunado_20261130_145044 | -0.0424 | 0.0020 | 0.0410 | sim |
| arvore_aplicacao_comportamental_nenhum_tunado_20261130_142036 | svm_aplicacao_comportamental_nenhum_tunado_20261130_092040 | -0.0364 | 0.0039 | 0.0469 | sim |
| gboost_aplicacao_comportamental_nenhum_tunado_20261201_041028 | logreg_aplicacao_comportamental_nenhum_tunado_20261130_091828 | +0.0130 | 0.0137 | 0.1367 | não |
| gboost_aplicacao_comportamental_nenhum_tunado_20261201_041028 | mlp_aplicacao_comportamental_nenhum_tunado_20261130_232913 | +0.0068 | 0.1309 | 0.7852 | não |
| gboost_aplicacao_comportamental_nenhum_tunado_20261201_041028 | random_forest_aplicacao_comportamental_nenhum_tunado_20261130_145044 | +0.0021 | 0.2324 | 0.7852 | não |
| gboost_aplicacao_comportamental_nenhum_tunado_20261201_041028 | svm_aplicacao_comportamental_nenhum_tunado_20261130_092040 | +0.0082 | 0.0645 | 0.5156 | não |
| logreg_aplicacao_comportamental_nenhum_tunado_20261130_091828 | mlp_aplicacao_comportamental_nenhum_tunado_20261130_232913 | -0.0062 | 0.1309 | 0.7852 | não |
| logreg_aplicacao_comportamental_nenhum_tunado_20261130_091828 | random_forest_aplicacao_comportamental_nenhum_tunado_20261130_145044 | -0.0109 | 0.0273 | 0.2461 | não |
| logreg_aplicacao_comportamental_nenhum_tunado_20261130_091828 | svm_aplicacao_comportamental_nenhum_tunado_20261130_092040 | -0.0049 | 0.0645 | 0.5156 | não |
| mlp_aplicacao_comportamental_nenhum_tunado_20261130_232913 | random_forest_aplicacao_comportamental_nenhum_tunado_20261130_145044 | -0.0047 | 0.4316 | 0.8633 | não |
| mlp_aplicacao_comportamental_nenhum_tunado_20261130_232913 | svm_aplicacao_comportamental_nenhum_tunado_20261130_092040 | +0.0013 | 0.7695 | 0.8633 | não |
| random_forest_aplicacao_comportamental_nenhum_tunado_20261130_145044 | svm_aplicacao_comportamental_nenhum_tunado_20261130_092040 | +0.0060 | 0.1309 | 0.7852 | não |

Obs.: rodadas de CV não são totalmente independentes (folds compartilham dados de treino); trate o p-valor como indicativo e comente isso no relatório.