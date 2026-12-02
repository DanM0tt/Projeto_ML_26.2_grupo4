"""[Pessoa D] Por que (não) usar rede neural? Duas análises que complementam a tabela de comparação.

1. CURVA DE APRENDIZADO: ROC-AUC de validação × quantidade de dados de treino (10% a 100% do dev),
   para cada modelo. Pergunta: a rede perde por falta de dados? Se a curva dela ainda sobe muito
   no fim e as outras já estabilizaram, "mais dados" seria um argumento a favor da rede.
   Também mostra a AUC de TREINO da rede (distância treino × validação = overfitting).
2. SENSIBILIDADE À SEMENTE: a mesma rede treinada com 5 sementes diferentes (pesos iniciais
   diferentes). Pergunta: o resultado da rede é estável ou depende da sorte da inicialização?

Uso (configs tunadas, geradas pelo tunar.py):
    python analise_mlp.py --configs runs/<tune_mlp>/config_tunada.yaml runs/<tune_gboost>/config_tunada.yaml \
                                    runs/<tune_logreg>/config_tunada.yaml --saida results/final/mlp
Sem tunar (só para testar):  python analise_mlp.py --configs configs/mlp.yaml configs/gboost.yaml configs/logreg.yaml
Usa só o DEV (o teste nunca é tocado).
"""
import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from executar import preparar_dados
from src.config import carregar_config
from src.models import criar_modelo

FRACOES = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


def curva_aprendizado(cfg, X, y, tipos):
    modelo = criar_modelo(cfg, tipos)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
    linhas = []
    for dobra, (tr, va) in enumerate(cv.split(X, y)):
        for f in FRACOES:
            idx = tr if f == 1.0 else train_test_split(tr, train_size=f, stratify=y.iloc[tr],
                                                      random_state=cfg["seed"])[0]
            m = clone(modelo).fit(X.iloc[idx], y.iloc[idx])
            linhas.append({"modelo": cfg["modelo"]["nome"], "fracao": f, "n_treino": len(idx), "dobra": dobra,
                           "auc_validacao": roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]),
                           "auc_treino": roc_auc_score(y.iloc[idx], m.predict_proba(X.iloc[idx])[:, 1])})
    return pd.DataFrame(linhas)


def sementes(cfg, X, y, tipos, n=5):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg["seed"])
    linhas = []
    for s in range(n):
        c = copy.deepcopy(cfg)
        c["modelo"]["params"] = {**(c["modelo"].get("params") or {}), "random_state": s}
        modelo = criar_modelo(c, tipos)
        aucs = [roc_auc_score(y.iloc[va], clone(modelo).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[va])[:, 1])
                for tr, va in cv.split(X, y)]
        linhas.append({"semente": s, "auc_media": np.mean(aucs), "auc_dp_entre_folds": np.std(aucs, ddof=1)})
    return pd.DataFrame(linhas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True, help="uma config por modelo (a da MLP primeiro)")
    ap.add_argument("--saida", default="results/mlp")
    a = ap.parse_args()
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)

    curvas, cfg_mlp = [], None
    for caminho in a.configs:
        cfg = carregar_config(caminho, ["run_id=null"])
        X, y, _, _, tipos = preparar_dados(cfg)
        print(f"curva de aprendizado: {cfg['modelo']['nome']}")
        curvas.append(curva_aprendizado(cfg, X, y, tipos))
        if cfg["modelo"]["nome"] == "mlp":
            cfg_mlp, X_mlp, y_mlp, tipos_mlp = cfg, X, y, tipos
    curvas = pd.concat(curvas)
    curvas.to_csv(saida / "curva_aprendizado.csv", index=False)
    resumo = (curvas.groupby(["modelo", "fracao", "n_treino"]).agg(
        auc_validacao=("auc_validacao", "mean"), dp=("auc_validacao", "std"),
        auc_treino=("auc_treino", "mean")).reset_index())
    resumo.round(4).to_csv(saida / "curva_aprendizado_resumo.csv", index=False)
    print(resumo.round(4).to_string(index=False))

    # gráfico: validação de todos + treino da MLP (tracejado)
    plt.figure(figsize=(7, 4.5))
    for nome, g in resumo.groupby("modelo"):
        n = g.groupby("fracao")["n_treino"].mean()
        plt.plot(n.values, g["auc_validacao"], marker="o", label=f"{nome} (validação)")
        plt.fill_between(n.values, g["auc_validacao"] - g["dp"], g["auc_validacao"] + g["dp"], alpha=0.15)
        if nome == "mlp":
            plt.plot(n.values, g["auc_treino"], "--", color="gray", label="mlp (treino)")
    plt.xlabel("nº de clientes no treino"); plt.ylabel("ROC-AUC")
    plt.title("Curva de aprendizado: a rede melhoraria com mais dados?")
    plt.legend(fontsize=8); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(saida / "curva_aprendizado.png", dpi=150); plt.close()

    if cfg_mlp is not None:
        print("sensibilidade à semente da MLP...")
        sem = sementes(cfg_mlp, X_mlp, y_mlp, tipos_mlp)
        sem.round(4).to_csv(saida / "mlp_sementes.csv", index=False)
        print(sem.round(4).to_string(index=False))
        print(f"amplitude entre sementes: {sem['auc_media'].max() - sem['auc_media'].min():.4f}")
    print(f"arquivos em {saida}/")
