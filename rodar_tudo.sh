#!/usr/bin/env bash
# Reproduz o projeto INTEIRO do zero, sem abrir notebook nenhum (prova de reprodutibilidade).
# Para cada modelo roda a mesma bateria dos notebooks (testes de hipótese + tunagem + teste),
# depois a análise extra da MLP, a integração da Pessoa A (comparação + regra de escolha) e a explicabilidade
# do modelo escolhido. Não refaz os relatórios HTML de cada modelo (os textos vêm dos notebooks de modelo).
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
# balanceamento: a regra única do protocolo (fica "nenhum", a não ser que outra estratégia melhore a AUC com p < 0,05)
bal = bateria.sugerir_balanceamento(reg)
print(f"balanceamento pela regra: {bal}")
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

echo "== explicabilidade do modelo escolhido e da referência (mesmo fluxo do notebook 05)"
read ESCOLHIDO REFERENCIA < <($PY - <<'PY'
import yaml, pandas as pd
from pathlib import Path
esc = Path("results/final/completo/modelo_escolhido.txt").read_text().strip()
lb = pd.read_csv("results/final/completo/leaderboard.csv")
ref_modelo = lb[lb["modelo"] != "dummy"].sort_values("val_roc_auc", ascending=False)["modelo"].iloc[0]
ref = yaml.safe_load(open(f"entregas/{ref_modelo}/runs.yaml", encoding="utf-8"))["tunagem"]["tunado"]["run"]
print(esc, ref)
PY
)
$PY explicar.py --run "$ESCOLHIDO"
[ "$REFERENCIA" != "$ESCOLHIDO" ] && $PY explicar.py --run "$REFERENCIA"
$PY scripts/gerar_entrega_explicabilidade.py --escolhido "$ESCOLHIDO" --referencia "$REFERENCIA"
echo "OK – resultados em results/final/ e entregas/"
