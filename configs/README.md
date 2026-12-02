# configs/ – configuração dos experimentos

| Arquivo | Conteúdo |
|---|---|
| `base.yaml` | o que vale para todos os modelos: caminhos dos dados, cenário, colunas removidas, validação cruzada e ponto de corte |
| `<modelo>.yaml` | hiperparâmetros iniciais e espaço de busca do Optuna de cada modelo |
| `dummy.yaml` | modelo de referência que não aprende nada (AUC 0,5) |
| `extras/features_selecionadas.yaml` | as 11 colunas da seleção sequencial (`notebooks/03_selecao_features.ipynb`) |
| `extras/threshold_custo.yaml` | ponto de corte por custo (inadimplente aprovado = 5 × bom pagador negado) |
| `extras/exemplo_selecao_features.yaml` | exemplo de como rodar com uma lista própria de colunas |

Qualquer opção pode ser trocada na linha de comando, por exemplo:
`python executar.py --config configs/logreg.yaml --set balanceamento=smote`.
