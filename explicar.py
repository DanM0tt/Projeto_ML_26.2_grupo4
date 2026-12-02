"""[Etapa final] Explicabilidade de um modelo já treinado (run com --teste).

Métodos vistos na aula de Explicabilidade:
  - Permutation Feature Importance (global, agnóstico ao modelo)
  - PDP / ICE (efeito de uma feature na probabilidade prevista)
  - LIME (explicação local: "por que ESTE cliente foi negado?")
  - Coeficientes (só Regressão Logística – modelo intrinsecamente interpretável)

Uso:
    python explicar.py --run <run_id>
Saída: runs/<run_id>/explicabilidade/
"""
import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

from executar import preparar_dados


def importancia_permutacao(modelo, X, y, saida: Path, seed: int) -> pd.DataFrame:
    r = permutation_importance(modelo, X, y, scoring="roc_auc", n_repeats=10, random_state=seed, n_jobs=-1)
    imp = (pd.DataFrame({"feature": X.columns, "queda_auc_media": r.importances_mean,
                         "queda_auc_dp": r.importances_std})
           .sort_values("queda_auc_media", ascending=False))
    imp.to_csv(saida / "importancia_permutacao.csv", index=False)
    top = imp.head(15).iloc[::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(top["feature"], top["queda_auc_media"], xerr=top["queda_auc_dp"])
    plt.xlabel("Queda na ROC-AUC ao embaralhar a feature (teste)")
    plt.title("Permutation Feature Importance"); plt.tight_layout()
    plt.savefig(saida / "importancia_permutacao.png", dpi=150); plt.close()
    return imp


def pdp_ice(modelo, X, features, saida: Path):
    fig, ax = plt.subplots(1, len(features), figsize=(4 * len(features), 3.5))
    PartialDependenceDisplay.from_estimator(modelo, X, features, kind="both", subsample=200,
                                            random_state=0, ax=ax, ice_lines_kw={"alpha": 0.15})
    fig.suptitle("PDP (linha grossa) + ICE (linhas finas): efeito na prob. de inadimplência")
    plt.tight_layout(); plt.savefig(saida / "pdp_ice.png", dpi=150); plt.close()


def lime_casos(modelo, X_dev, X_te, prob_te, thr, saida: Path, seed: int):
    from lime.lime_tabular import LimeTabularExplainer

    cats = [c for c in X_dev.columns if not pd.api.types.is_numeric_dtype(X_dev[c])]
    niveis = {c: sorted(X_dev[c].astype(str).unique()) for c in cats}

    def codificar(df):  # LIME só trabalha com números: categoria -> índice
        out = df.copy()
        for c in cats:
            out[c] = df[c].astype(str).map({v: i for i, v in enumerate(niveis[c])}).fillna(0)
        return out.astype(float).values

    def prever(arr):    # índice -> categoria, e chama o pipeline original
        df = pd.DataFrame(arr, columns=X_dev.columns)
        for c in cats:
            df[c] = df[c].round().astype(int).clip(0, len(niveis[c]) - 1).map(dict(enumerate(niveis[c])))
        return modelo.predict_proba(df)

    idx_cat = [X_dev.columns.get_loc(c) for c in cats]
    exp = LimeTabularExplainer(codificar(X_dev), feature_names=list(X_dev.columns),
                               categorical_features=idx_cat, categorical_names={i: niveis[c] for i, c in zip(idx_cat, cats)},
                               class_names=["adimplente", "inadimplente"], discretize_continuous=True,
                               random_state=seed)
    casos = {"maior_risco": int(np.argmax(prob_te)), "menor_risco": int(np.argmin(prob_te)),
             "perto_do_threshold": int(np.argmin(np.abs(prob_te - thr)))}
    linhas = []
    for nome, i in casos.items():
        e = exp.explain_instance(codificar(X_te.iloc[[i]])[0], prever, num_features=8)
        fig = e.as_pyplot_figure(label=1)
        fig.suptitle(f"LIME – {nome} (cliente {X_te.index[i]}, prob={prob_te[i]:.2f})", fontsize=9)
        fig.tight_layout(); fig.savefig(saida / f"lime_{nome}.png", dpi=150); plt.close(fig)
        linhas += [{"caso": nome, "id_cliente": X_te.index[i], "prob": prob_te[i], "regra": r, "peso": w}
                   for r, w in e.as_list(label=1)]
    pd.DataFrame(linhas).to_csv(saida / "lime_casos.csv", index=False)


def coeficientes_logreg(modelo, saida: Path):
    nomes = modelo.named_steps["prep"].get_feature_names_out()
    coef = modelo.named_steps["clf"].coef_[0]
    df = pd.DataFrame({"feature": nomes, "coeficiente": coef, "odds_ratio": np.exp(coef)})
    df.reindex(df["coeficiente"].abs().sort_values(ascending=False).index).to_csv(
        saida / "coeficientes_logreg.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    run_dir = Path("runs") / a.run
    cfg = yaml.safe_load(open(run_dir / "config.yaml", encoding="utf-8"))
    modelo = joblib.load(run_dir / "modelo.joblib")
    preds = pd.read_csv(run_dir / "preds_teste.csv", dtype={"id_cliente": str})
    thr = float(pd.read_json(run_dir / "metricas_teste.json", typ="series")["threshold"])
    saida = run_dir / "explicabilidade"; saida.mkdir(exist_ok=True)

    X_dev, y_dev, X_te, y_te, tipos = preparar_dados(cfg)
    prob_te = modelo.predict_proba(X_te)[:, 1]

    imp = importancia_permutacao(modelo, X_te, y_te, saida, cfg["seed"])
    print(imp.head(10).to_string(index=False))
    top_num = [f for f in imp["feature"] if f in tipos["numericas"]][:3]
    pdp_ice(modelo, X_te, top_num, saida)
    lime_casos(modelo, X_dev, X_te, prob_te, thr, saida, cfg["seed"])
    if cfg["modelo"]["nome"] == "logreg":
        coeficientes_logreg(modelo, saida)
    print(f"gráficos e tabelas em {saida}/")
