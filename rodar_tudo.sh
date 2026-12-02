#!/usr/bin/env bash
# Reproduz o projeto INTEIRO do zero, sem abrir notebook nenhum (prova de reprodutibilidade).
# Para cada modelo roda a mesma bateria dos notebooks (testes de hipótese + tunagem + teste),
# depois a análise extra da MLP e a integração da Pessoa A (comparação + regra de escolha).
#
# Uso:  bash rodar_tudo.sh               (~20-40 min num notebook comum)
#       TRIALS=3 bash rodar_tudo.sh      (teste rápido)
# Antes, apague runs/ e entregas/ se quiser começar limpo.
set -euo pipefail
PY=${PY:-python}
MODELOS="logreg svm arvore random_forest gboost mlp"

for m in $MODELOS; do
  echo "== $m: testes de hipótese + tunagem"
  $PY - "$m" "${TRIALS:-}" <<'PY'
import sys, yaml
from pathlib import Path
from src import bateria
m, trials = sys.argv[1], (int(sys.argv[2]) if sys.argv[2] else None)
reg = bateria.rodar_hipoteses(m)
# balanceamento: o que o responsável escolheu (se já entregou), senão o do YAML do modelo
bal = reg.get("balanceamento_escolhido") or yaml.safe_load(Path(f"configs/{m}.yaml").read_text()).get("balanceamento", "nenhum")
bateria.rodar_tunagem(m, bal, n_trials=trials)
PY
done

echo "== mlp: curva de aprendizado e sementes"
TUNE=$($PY -c "import yaml;print(yaml.safe_load(open('entregas/mlp/runs.yaml'))['tunagem']['tunado']['tune'])")
$PY analise_mlp.py --configs $TUNE/config_tunada.yaml configs/gboost.yaml configs/random_forest.yaml configs/logreg.yaml \
  --saida entregas/mlp/analise_mlp
$PY -c "from src import bateria; bateria.registrar_extra('mlp','analise_mlp','entregas/mlp/analise_mlp')"

echo "== integração (Pessoa A)"
$PY integrar.py
echo "OK – resultados em results/final/ e entregas/"
