# Ponto de operação: o modelo escolhido pela AUC também vai bem com o corte otimizado?

Na validação (o teste não é usado para decidir). Cada modelo com o seu próprio corte otimizado.

| estratégia | melhor F1 | melhor custo por 1.000 | modelo escolhido: F1 / custo |
|---|---|---|---|
| max_f1 | gboost (0.636) | gboost (605) | 0.615 / 683 |
| youden | gboost (0.636) | gboost (604) | 0.616 / 683 |
| eer | gboost (0.631) | gboost (604) | 0.608 / 649 |
| custo | svm (0.575) | gboost (544) | 0.560 / 564 |