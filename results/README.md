# results/final/ – comparação entre os modelos e escolha

Gerado por `integrar.py` (ou `notebooks/04_integracao.ipynb`) a partir das entregas de todos os modelos.

| Arquivo | Conteúdo |
|---|---|
| `completo/` | cenário cadastro + histórico |
| `aplicacao/` | cenário só cadastro (clientes novos) |
| `<cenário>/leaderboard.md` e `.csv` | métricas de todos os modelos na validação e no teste |
| `<cenário>/teste_estatistico_roc_auc.md` | teste de Friedman e comparações de Wilcoxon com correção de Holm entre os seis modelos (o dummy aparece na tabela, mas fica fora dos testes) |
| `<cenário>/escolha_modelo.md` e `modelo_escolhido.txt` | aplicação da regra de escolha e a pasta de `runs/` do modelo escolhido |
| `<cenário>/boxplot_roc_auc.png`, `curvas_teste.png` | AUC nas 10 rodadas; curvas ROC e precisão-recall no teste |
| `hipoteses_todos.csv` | resultado dos testes de hipótese de todos os modelos |
| `thresholds_todos_modelos.csv`, `ponto_de_operacao.md` | estratégias de ponto de corte de todos os modelos |
| `checagem.md` | conferência de que todas as entregas seguiram o protocolo |
