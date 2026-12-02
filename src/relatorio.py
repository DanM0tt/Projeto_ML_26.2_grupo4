"""Tabelas e gráficos PADRÃO dos relatórios de modelo (mesmo visual para todos).

Usado pelos notebooks de modelo e pelo gerar_relatorio_modelo.py. Não precisa editar.
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.stats import wilcoxon

# paleta e estilo únicos (cores categóricas em ordem fixa; texto sempre em cinza/preto)
AZUL, LARANJA, VERDE = "#2a78d6", "#eb6834", "#1baf7a"
TEXTO, TEXTO2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"
matplotlib.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO2, "xtick.color": TEXTO2, "ytick.color": TEXTO2,
    "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlecolor": TEXTO,
})

DESCRICAO = {
    "base": "config padrão, cadastro + histórico, sem balanceamento",
    "bal_class_weight": "pesos por classe (erro em inadimplente pesa mais)",
    "bal_smote": "SMOTE (inadimplentes sintéticos, só no treino)",
    "cen_aplicacao": "só dados de cadastro (cliente novo)",
    "selecao": "só as features selecionadas (SFS)",
    "macro": "+ Selic, IPCA e inadimplência PJ (Banco Central)",
    "sem_municipio": "sem a coluna município",
    "com_municipio": "com a coluna município de volta",
}
RUNS = Path("runs")


def registro(modelo: str) -> dict:
    return yaml.safe_load((Path("entregas") / modelo / "runs.yaml").read_text(encoding="utf-8"))


def _val(run):
    return json.loads((RUNS / run / "metricas_validacao.json").read_text(encoding="utf-8"))


def _te(run):
    return json.loads((RUNS / run / "metricas_teste.json").read_text(encoding="utf-8"))


def _folds(run):
    return pd.read_csv(RUNS / run / "cv_por_fold.csv").sort_values("rodada")


def _cfg(run):
    return yaml.safe_load((RUNS / run / "config.yaml").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------
def tabela_hipoteses(reg: dict) -> pd.DataFrame:
    """Cada teste comparado ao base, nas mesmas 10 rodadas (Wilcoxon pareado)."""
    hip = reg["hipoteses"]
    base = _folds(hip["base"])["roc_auc"].values
    linhas = []
    for nome, run in hip.items():
        v, f = _val(run), _folds(run)["roc_auc"].values
        try:
            p = 1.0 if nome == "base" or np.allclose(f, base) else wilcoxon(f, base).pvalue
        except ValueError:
            p = 1.0
        linhas.append({"teste": nome, "o que muda": DESCRICAO.get(nome, ""),
                       "AUC validação": f"{v['roc_auc_media']:.3f} ± {v['roc_auc_dp']:.3f}",
                       "Δ AUC vs base": 0.0 if nome == "base" else round(f.mean() - base.mean(), 4),
                       "p (Wilcoxon)": round(p, 3), "PR-AUC": round(v["pr_auc_media"], 3),
                       "F1": round(v["f1_media"], 3), "recall": round(v["recall_media"], 3),
                       "precisão": round(v["precisao_media"], 3), "log-loss": round(v["log_loss_media"], 3),
                       "AUC treino": round(v["roc_auc_treino_media"], 3)})
    return pd.DataFrame(linhas)


def fig_hipoteses(reg: dict):
    hip = reg["hipoteses"]
    nomes = list(hip)
    medias = [_folds(hip[n])["roc_auc"].mean() for n in nomes]
    dps = [_folds(hip[n])["roc_auc"].std() for n in nomes]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(nomes) + 1))
    y = np.arange(len(nomes))[::-1]
    ax.errorbar(medias, y, xerr=dps, fmt="o", color=AZUL, ecolor=GRADE, elinewidth=3, capsize=0, ms=7)
    ax.axvline(medias[0], color=TEXTO2, lw=1, ls="--")
    ax.set_yticks(y, nomes); ax.set_xlabel("ROC-AUC na validação (média ± desvio, 10 rodadas)")
    ax.set_title(f"{reg['modelo']}: efeito de cada teste (linha tracejada = base)")
    fig.tight_layout()
    return fig


def tabela_tunagem(reg: dict) -> pd.DataFrame:
    linhas = []
    for chave, info in reg.get("tunagem", {}).items():
        melhores = yaml.safe_load((Path(info["tune"]) / "melhores_params.yaml").read_text(encoding="utf-8"))
        trials = pd.read_csv(Path(info["tune"]) / "trials.csv")
        linhas.append({"cenário": "cadastro + histórico" if chave == "tunado" else "só cadastro",
                       "tentativas": len(trials), "melhor AUC (5 folds)": round(trials["value"].max(), 4),
                       "melhores hiperparâmetros": ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                                             for k, v in melhores.items())})
    return pd.DataFrame(linhas)


def tabela_limites(reg: dict) -> pd.DataFrame:
    """Para cada hiperparâmetro numérico, onde o valor escolhido caiu na faixa de busca.
    'no limite' = a faixa provavelmente estava curta (amplie no YAML e justifique)."""
    import math
    espaco = (yaml.safe_load(Path(f"configs/{reg['modelo']}.yaml").read_text(encoding="utf-8")).get("tuning") or {}).get("espaco") or {}
    linhas = []
    for chave, info in reg.get("tunagem", {}).items():
        melhores = yaml.safe_load((Path(info["tune"]) / "melhores_params.yaml").read_text(encoding="utf-8")) or {}
        for nome, spec in espaco.items():
            if spec[0] not in ("int", "float", "float_log") or nome not in melhores:
                continue
            lo, hi, v = float(spec[1]), float(spec[2]), float(melhores[nome])
            if spec[0] == "float_log":
                pos = (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo))
            else:
                pos = (v - lo) / (hi - lo) if hi > lo else 0.5
            limite = v in (lo, hi) or pos < 0.05 or pos > 0.95
            linhas.append({"cenário": "cadastro + histórico" if chave == "tunado" else "só cadastro",
                           "hiperparâmetro": nome, "faixa": f"{spec[1]} a {spec[2]} ({spec[0]})",
                           "escolhido": round(v, 6), "posição na faixa (0–1)": round(pos, 2),
                           "situação": "NO LIMITE: amplie a faixa" if limite else "ok"})
    return pd.DataFrame(linhas)


def fig_trials(reg: dict):
    info = reg["tunagem"]["tunado"]
    t = pd.read_csv(Path(info["tune"]) / "trials.csv")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.scatter(t["number"], t["value"], s=18, color=AZUL, label="tentativa")
    ax.plot(t["number"], t["value"].cummax(), color=LARANJA, lw=2, label="melhor até agora")
    ax.set_xlabel("tentativa do Optuna"); ax.set_ylabel("ROC-AUC (5 folds, dev)")
    ax.set_title(f"{reg['modelo']}: evolução da tunagem (cadastro + histórico)"); ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def tabela_overfitting(reg: dict) -> pd.DataFrame:
    linhas = []
    for nome, run in [("base", reg["hipoteses"]["base"]), ("tunado", reg.get("tunagem", {}).get("tunado", {}).get("run"))]:
        if not run:
            continue
        v = _val(run)
        linhas.append({"versão": nome, "AUC treino": round(v["roc_auc_treino_media"], 3),
                       "AUC validação": round(v["roc_auc_media"], 3),
                       "diferença (treino − validação)": round(v["roc_auc_treino_media"] - v["roc_auc_media"], 3)})
    return pd.DataFrame(linhas)


def tabela_final(reg: dict) -> pd.DataFrame:
    linhas = []
    for chave, rot in [("tunado", "cadastro + histórico"), ("tunado_aplicacao", "só cadastro")]:
        info = reg.get("tunagem", {}).get(chave)
        if not info:
            continue
        v, t = _val(info["run"]), _te(info["run"])
        linhas.append({"cenário": rot,
                       "AUC validação": f"{v['roc_auc_media']:.3f} ± {v['roc_auc_dp']:.3f}",
                       "AUC teste [IC 95%]": f"{t['roc_auc']:.3f} [{t['roc_auc_ic95_inf']:.3f}; {t['roc_auc_ic95_sup']:.3f}]",
                       "PR-AUC teste": round(t["pr_auc"], 3), "KS": round(t["ks"], 3),
                       "log-loss": round(t["log_loss"], 3), "threshold (máx. F1)": round(t["threshold"], 2),
                       "acurácia": round(t["acuracia"], 3), "precisão": round(t["precisao"], 3),
                       "recall": round(t["recall"], 3), "F1": round(t["f1"], 3),
                       "taxa de aprovação": round(t["taxa_aprovacao"], 3),
                       "treino (s)": round(t["tempo_treino_s"], 2),
                       "inferência (ms / 1000 clientes)": round(t["tempo_inferencia_ms_por_1000"], 1)})
    return pd.DataFrame(linhas)


def tabela_thresholds(reg: dict) -> pd.DataFrame:
    """As 4 estratégias de ponto de corte no modelo tunado (cenário completo)."""
    from src.validation import tabela_thresholds as _t
    run = reg["tunagem"]["tunado"]["run"]
    t = _t(pd.read_csv(RUNS / run / "oof.csv"), pd.read_csv(RUNS / run / "preds_teste.csv"), _cfg(run)["threshold"])
    return t.round(3)


def fig_matriz_confusao(reg: dict):
    t = _te(reg["tunagem"]["tunado"]["run"])
    m = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
    fig, ax = plt.subplots(figsize=(3.8, 3.3))
    ax.imshow(m, cmap="Blues", vmin=0, vmax=m.max() * 1.6); ax.grid(False)
    for (i, j), val in np.ndenumerate(m):
        ax.text(j, i, f"{val}\n({val / m.sum():.0%})", ha="center", va="center", color=TEXTO, fontsize=11)
    ax.set_xticks([0, 1], ["aprova (prev. 0)", "nega (prev. 1)"]); ax.set_yticks([0, 1], ["pagou (0)", "inadimpliu (1)"])
    ax.set_title(f"{reg['modelo']}: matriz de confusão (teste)")
    fig.tight_layout()
    return fig


def fig_roc_pr(reg: dict):
    from sklearn.metrics import precision_recall_curve, roc_curve
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3.4))
    for chave, cor, rot in [("tunado", AZUL, "cadastro + histórico"), ("tunado_aplicacao", LARANJA, "só cadastro")]:
        info = reg.get("tunagem", {}).get(chave)
        if not info:
            continue
        p = pd.read_csv(RUNS / info["run"] / "preds_teste.csv")
        fpr, tpr, _ = roc_curve(p["y"], p["prob"]); pr, rc, _ = precision_recall_curve(p["y"], p["prob"])
        a1.plot(fpr, tpr, color=cor, lw=2, label=rot); a2.plot(rc, pr, color=cor, lw=2, label=rot)
    a1.plot([0, 1], [0, 1], color=GRADE, ls="--")
    a1.set(xlabel="taxa de falso positivo", ylabel="taxa de verdadeiro positivo", title="Curva ROC (teste)")
    a2.set(xlabel="recall", ylabel="precisão", title="Curva precisão-recall (teste)")
    a1.legend(frameon=False, fontsize=8); fig.tight_layout()
    return fig


def resumo_json(reg: dict) -> dict:
    """Números-chave que a Pessoa A usa na integração (vai em entregas/<modelo>/resumo.json)."""
    out = {"modelo": reg["modelo"], "versao_dados": reg.get("versao_dados"),
           "balanceamento_escolhido": reg.get("balanceamento_escolhido"),
           "runs": {**reg.get("hipoteses", {}), **{k: v["run"] for k, v in reg.get("tunagem", {}).items()}}}
    if "tunagem" in reg:
        out["final"] = tabela_final(reg).to_dict(orient="records")
        out["melhores_hiperparametros"] = tabela_tunagem(reg).to_dict(orient="records")
    if "hipoteses" in reg:
        out["hipoteses"] = tabela_hipoteses(reg).to_dict(orient="records")
    if "tunagem" in reg:
        out["thresholds"] = tabela_thresholds(reg).to_dict(orient="records")
    out["extras"] = reg.get("extras", {})
    return out
