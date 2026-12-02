"""[Pessoa A] Compara runs: tabela-resumo, teste estatístico e gráficos (sem re-treinar nada).

Uso:
    python comparar.py --runs ... --escolher          # + aplica a REGRA DE ESCOLHA do modelo final
    python comparar.py                                # tabela com TODAS as runs -> results/leaderboard.*
    python comparar.py --runs <id1> <id2> <id3> ...   # + teste estatístico e gráficos dessas runs
    python comparar.py --runs ... --metrica pr_auc --saida results/final

Teste estatístico (sobre as 10 rodadas da validação cruzada 5x2, mesmas divisões p/ todos):
  - Friedman: existe diferença entre os modelos? (>= 3 modelos)
  - Wilcoxon pareado entre cada par, com correção de Holm para múltiplas comparações
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from scipy.stats import friedmanchisquare, wilcoxon
from sklearn.metrics import precision_recall_curve, roc_curve

RUNS = Path("runs")


def ler_runs() -> pd.DataFrame:
    linhas = []
    for d in sorted(RUNS.iterdir()):
        f_val = d / "metricas_validacao.json"
        if not f_val.exists():
            continue
        cfg = yaml.safe_load(open(d / "config.yaml", encoding="utf-8"))
        val = json.load(open(f_val, encoding="utf-8"))
        linha = {"run_id": d.name, "modelo": cfg["modelo"]["nome"],
                 "cenario": cfg["features"]["cenario"], "balanceamento": cfg.get("balanceamento"),
                 "tag": cfg.get("tag", ""),
                 "val_roc_auc": val["roc_auc_media"], "val_roc_auc_dp": val["roc_auc_dp"],
                 "val_pr_auc": val["pr_auc_media"], "val_ks": val["ks_media"],
                 "val_f1": val["f1_media"], "val_log_loss": val.get("log_loss_media"),
                 "val_roc_auc_treino": val.get("roc_auc_treino_media"), "threshold": val["threshold_media"]}
        f_te = d / "metricas_teste.json"
        if f_te.exists():
            te = json.load(open(f_te, encoding="utf-8"))
            linha.update({f"teste_{k}": te[k] for k in
                          ["roc_auc", "roc_auc_ic95_inf", "roc_auc_ic95_sup", "pr_auc", "ks", "log_loss",
                           "f1", "precisao", "recall", "taxa_aprovacao", "tempo_inferencia_ms_por_1000"]
                          if k in te})
        linhas.append(linha)
    return pd.DataFrame(linhas).sort_values("val_roc_auc", ascending=False)


def holm(pvalores: list[float]) -> list[float]:
    ordem = sorted(range(len(pvalores)), key=lambda i: pvalores[i])
    ajust, maior = [0.0] * len(pvalores), 0.0
    for pos, i in enumerate(ordem):
        maior = max(maior, min(1.0, (len(pvalores) - pos) * pvalores[i]))
        ajust[i] = maior
    return ajust


def teste_estatistico(run_ids, metrica, saida: Path) -> str:
    folds = {r: pd.read_csv(RUNS / r / "cv_por_fold.csv").sort_values("rodada")[metrica].values
             for r in run_ids}
    txt = [f"# Teste estatístico – métrica: {metrica} (10 rodadas CV 5x2)\n"]
    txt.append("| run | média | dp |\n|---|---|---|")
    txt += [f"| {r} | {v.mean():.4f} | {v.std(ddof=1):.4f} |" for r, v in folds.items()]
    # o dummy (AUC 0,5 em todas as rodadas) fica na tabela, mas fora dos testes: incluí-lo tornaria o Friedman
    # significativo por construção e aumentaria o número de comparações na correção de Holm
    testados = [r for r in run_ids if yaml.safe_load(open(RUNS / r / "config.yaml", encoding="utf-8"))["modelo"]["nome"] != "dummy"]
    if len(testados) >= 3:
        est, p = friedmanchisquare(*(folds[r] for r in testados))
        txt.append(f"\n**Friedman** (sem o dummy, {len(testados)} modelos): estatística={est:.3f}, p={p:.2e} "
                   f"-> {'há' if p < 0.05 else 'NÃO há'} diferença significativa (α=0,05)\n")
    pares = list(combinations(testados, 2))
    ps = [wilcoxon(folds[a], folds[b]).pvalue for a, b in pares]
    txt.append("| A | B | média A − B | p Wilcoxon | p Holm | significativo? |\n|---|---|---|---|---|---|")
    for (a, b), p, ph in zip(pares, ps, holm(ps)):
        txt.append(f"| {a} | {b} | {folds[a].mean() - folds[b].mean():+.4f} | {p:.4f} | {ph:.4f} | "
                   f"{'sim' if ph < 0.05 else 'não'} |")
    txt.append("\nObs.: rodadas de CV não são totalmente independentes (folds compartilham dados de "
               "treino); trate o p-valor como indicativo e comente isso no relatório.")

    # boxplot das rodadas
    plt.figure(figsize=(8, 4))
    nomes = [r.split("_2026")[0] for r in folds]
    plt.boxplot(list(folds.values()), positions=range(1, len(nomes) + 1), widths=0.5)
    plt.xticks(range(1, len(nomes) + 1), nomes, fontsize=7, rotation=20, ha="right")
    plt.ylabel(metrica); plt.title(f"{metrica} nas 10 rodadas de validação"); plt.tight_layout()
    plt.savefig(saida / f"boxplot_{metrica}.png", dpi=150); plt.close()
    return "\n".join(txt)


# Regra de escolha do modelo final, definida ANTES de ver os resultados (ver README.md, seção Protocolo):
#  1. o candidato de referência é o de maior ROC-AUC média na validação;
#  2. "empatam" com ele os modelos cuja diferença NÃO é significativa (Wilcoxon pareado, Holm, α=0,05);
#  3. entre os empatados, vence o primeiro desta ordem (mais interpretável e simples primeiro):
PREFERENCIA = ["logreg", "arvore", "random_forest", "gboost", "svm", "mlp", "knn"]


def escolher_modelo(run_ids, saida: Path, metrica: str = "roc_auc") -> str:
    cands = [r for r in run_ids if yaml.safe_load(open(RUNS / r / "config.yaml"))["modelo"]["nome"] != "dummy"]
    folds = {r: pd.read_csv(RUNS / r / "cv_por_fold.csv").sort_values("rodada")[metrica].values for r in cands}
    nome = {r: yaml.safe_load(open(RUNS / r / "config.yaml"))["modelo"]["nome"] for r in cands}
    topo = max(cands, key=lambda r: folds[r].mean())
    outros = [r for r in cands if r != topo]
    ps = holm([wilcoxon(folds[topo], folds[r]).pvalue for r in outros])
    p_holm = dict(zip(outros, ps)); p_holm[topo] = 1.0
    empatados = [r for r in cands if p_holm[r] >= 0.05]
    escolhido = min(empatados, key=lambda r: PREFERENCIA.index(nome[r]) if nome[r] in PREFERENCIA else 99)
    linhas = ["# Escolha do modelo final (regra definida antes dos resultados)\n",
              f"Referência (maior {metrica} média): **{nome[topo]}**\n",
              f"| modelo | {metrica} média | diferença p/ referência | p Holm | empata com a referência? | ordem de preferência |",
              "|---|---|---|---|---|---|"]
    for r in sorted(cands, key=lambda r: -folds[r].mean()):
        linhas.append(f"| {nome[r]} | {folds[r].mean():.4f} | {folds[r].mean() - folds[topo].mean():+.4f} | "
                      f"{p_holm[r]:.4f} | {'sim' if p_holm[r] >= 0.05 else 'não'} | "
                      f"{PREFERENCIA.index(nome[r]) + 1 if nome[r] in PREFERENCIA else '-'} |")
    linhas.append(f"\n**Escolhido: {nome[escolhido]}** (`{escolhido}`)")
    (saida / "escolha_modelo.md").write_text("\n".join(linhas), encoding="utf-8")
    (saida / "modelo_escolhido.txt").write_text(escolhido, encoding="utf-8")
    print("\n".join(linhas))
    return escolhido


def curvas_teste(run_ids, saida: Path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for r in run_ids:
        f = RUNS / r / "preds_teste.csv"
        if not f.exists():
            continue
        p = pd.read_csv(f)
        fpr, tpr, _ = roc_curve(p["y"], p["prob"])
        pr, rc, _ = precision_recall_curve(p["y"], p["prob"])
        rotulo = r.split("_2026")[0]
        a1.plot(fpr, tpr, label=rotulo); a2.plot(rc, pr, label=rotulo)
    a1.plot([0, 1], [0, 1], "k--", lw=0.8)
    a1.set(xlabel="Falso positivo (bons negados)", ylabel="Verdadeiro positivo (maus detectados)",
           title="Curva ROC – teste")
    a2.set(xlabel="Recall", ylabel="Precisão", title="Curva Precisão-Recall – teste")
    a1.legend(fontsize=7); a2.legend(fontsize=7); plt.tight_layout()
    plt.savefig(saida / "curvas_teste.png", dpi=150); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--metrica", default="roc_auc")
    ap.add_argument("--saida", default="results")
    ap.add_argument("--escolher", action="store_true", help="aplica a regra de escolha do modelo final")
    a = ap.parse_args()
    saida = Path(a.saida); saida.mkdir(parents=True, exist_ok=True)

    tabela = ler_runs()
    if a.runs:  # com --runs, a tabela mostra só essas runs
        tabela = tabela[tabela["run_id"].isin(a.runs)]
    tabela.to_csv(saida / "leaderboard.csv", index=False)
    (saida / "leaderboard.md").write_text(tabela.round(4).to_markdown(index=False), encoding="utf-8")
    print(tabela.round(4).drop(columns=["run_id"]).to_string(index=False))

    if a.runs:
        relatorio = teste_estatistico(a.runs, a.metrica, saida)
        (saida / f"teste_estatistico_{a.metrica}.md").write_text(relatorio, encoding="utf-8")
        curvas_teste(a.runs, saida)
        print("\n" + relatorio)
        if a.escolher:
            escolher_modelo(a.runs, saida, a.metrica)
    print(f"\narquivos salvos em {saida}/")
