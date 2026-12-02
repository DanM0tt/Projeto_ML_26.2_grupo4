# entregas/ – resultado de cada modelo

| Pasta | Conteúdo |
|---|---|
| `<modelo>/relatorio_<modelo>.html` | relatório completo do modelo: testes de hipótese, ajuste de hiperparâmetros, resultado no teste e estratégias de ponto de corte |
| `<modelo>/runs.yaml` | quais pastas de `runs/` são as oficiais desse modelo (testes de hipótese, busca e modelo final) |
| `mlp/analise_mlp/` | análise extra da rede neural: curva de aprendizado (`curva_aprendizado*.csv`, `.png`) e a mesma rede com 5 sementes (`mlp_sementes.csv`) |
| `explicabilidade/` | explicabilidade do modelo final (Regressão Logística) e da referência (Gradient Boosting): textos em `explicabilidade.md`, figuras e tabelas; arquivos com prefixo `ref_` são da referência |

Modelos: `logreg` (Regressão Logística), `svm`, `arvore` (Árvore de Decisão), `random_forest`, `gboost`
(Gradient Boosting) e `mlp` (Rede Neural).
