"""[Compartilhado – estável] Validação: inferência, definição de threshold e métricas.

Protocolo (igual para TODOS os modelos – é isso que torna a comparação justa):
  1. dev (80%) / teste (20%) fixos em data/splits.csv
  2. no dev: validação cruzada estratificada 5 folds x 2 repetições (10 rodadas)
       -> métricas por fold (usadas no teste estatístico)
       -> previsões out-of-fold (OOF) usadas para escolher o threshold
  3. teste: treina no dev inteiro e avalia UMA vez no teste
"""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold


# ----------------------------------------------------------------------------------------
# métricas
# ----------------------------------------------------------------------------------------
def ks(y, prob) -> float:
    """Estatística KS: separação máxima entre as curvas de bons e maus (padrão em crédito)."""
    fpr, tpr, _ = roc_curve(y, prob)
    return float(np.max(tpr - fpr))


def calcular_metricas(y, prob, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        # independentes de threshold (qualidade do ranking de risco)
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "ks": ks(y, prob),
        "log_loss": log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6), labels=[0, 1]),  # entropia cruzada (aula de LogReg)
        "brier": brier_score_loss(y, prob),          # erro quadrático da probabilidade (menor = melhor)
        # dependentes do threshold (decisão aprovar/negar)
        "threshold": threshold,
        "acuracia": accuracy_score(y, pred),
        "acuracia_balanceada": balanced_accuracy_score(y, pred),
        "precisao": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),    # % dos inadimplentes que pegamos
        "especificidade": tn / (tn + fp) if (tn + fp) else 0.0,  # % dos bons que aprovamos
        "f1": f1_score(y, pred, zero_division=0),
        "taxa_aprovacao": float((pred == 0).mean()),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


# ----------------------------------------------------------------------------------------
# threshold
# ----------------------------------------------------------------------------------------
ESTRATEGIAS_THRESHOLD = ["max_f1", "youden", "eer", "custo", "fixo"]


def escolher_threshold(y, prob, cfg_thr: dict) -> float:
    """Escolhe o ponto de corte usando SÓ previsões de validação (OOF), nunca o teste.

    max_f1 : maximiza o F1 (equilibra precisão e recall da classe inadimplente)
    youden : maximiza TPR − FPR (índice de Youden, Aula 2) = ponto do KS na curva ROC
    eer    : Equal Error Rate (Aula 2): ponto em que a taxa de falso positivo = taxa de falso negativo
    custo  : minimiza custo_fn·FN + custo_fp·FP
    fixo   : valor dado na config (0,5 por padrão)
    """
    estrategia = cfg_thr.get("estrategia", "max_f1")
    if estrategia == "fixo":
        return float(cfg_thr.get("valor", 0.5))
    if estrategia in ("youden", "eer"):
        fpr, tpr, thr = roc_curve(y, prob)
        thr = np.clip(thr, 0, 1)  # o 1º limiar do sklearn é "infinito"
        i = int(np.argmax(tpr - fpr)) if estrategia == "youden" else int(np.argmin(np.abs(fpr - (1 - tpr))))
        return float(thr[i])

    candidatos = np.linspace(0.05, 0.95, 91)
    if estrategia == "max_f1":
        valores = [f1_score(y, (prob >= t).astype(int), zero_division=0) for t in candidatos]
        return float(candidatos[int(np.argmax(valores))])
    if estrategia == "custo":
        # custo_fn: perder dinheiro emprestando a um inadimplente
        # custo_fp: lucro perdido negando um bom cliente
        c_fn, c_fp = cfg_thr.get("custo_fn", 5), cfg_thr.get("custo_fp", 1)
        custos = []
        for t in candidatos:
            pred = (prob >= t).astype(int)
            fn = ((pred == 0) & (y == 1)).sum()
            fp = ((pred == 1) & (y == 0)).sum()
            custos.append(c_fn * fn + c_fp * fp)
        return float(candidatos[int(np.argmin(custos))])
    raise ValueError("threshold.estrategia: " + " | ".join(ESTRATEGIAS_THRESHOLD))


# ----------------------------------------------------------------------------------------
# validação cruzada
# ----------------------------------------------------------------------------------------
def validacao_cruzada(modelo, X: pd.DataFrame, y: pd.Series, cfg: dict, log=print):
    v = cfg["validacao"]
    cv = RepeatedStratifiedKFold(n_splits=v["n_splits"], n_repeats=v["n_repeats"],
                                 random_state=cfg["seed"])
    linhas, auc_treino = [], {}
    for i, (tr, va) in enumerate(cv.split(X, y)):
        m = clone(modelo).fit(X.iloc[tr], y.iloc[tr])
        prob = m.predict_proba(X.iloc[va])[:, 1]
        auc_treino[i] = roc_auc_score(y.iloc[tr], m.predict_proba(X.iloc[tr])[:, 1])  # p/ ver overfitting
        linhas.append(pd.DataFrame({"rodada": i, "repeticao": i // v["n_splits"],
                                    "id_cliente": X.index[va], "y": y.iloc[va].values, "prob": prob}))
        log(f"  fold {i + 1:2d}: roc_auc={roc_auc_score(y.iloc[va], prob):.4f} (treino {auc_treino[i]:.4f})")
    oof = pd.concat(linhas, ignore_index=True)

    # threshold escolhido nas previsões OOF de todas as repetições
    thr = escolher_threshold(oof["y"].values, oof["prob"].values, cfg["threshold"])

    por_fold = pd.DataFrame([{"rodada": r, **calcular_metricas(g["y"].values, g["prob"].values, thr),
                              "roc_auc_treino": auc_treino[r]}
                             for r, g in oof.groupby("rodada")])
    resumo = {f"{k}_media": float(por_fold[k].mean()) for k in por_fold.columns if k != "rodada"}
    resumo.update({f"{k}_dp": float(por_fold[k].std()) for k in ["roc_auc", "pr_auc", "ks", "f1"]})
    return oof, por_fold, resumo, thr


def avaliar_teste(modelo, X_dev, y_dev, X_te, y_te, thr: float):
    inicio = time.perf_counter()
    final = clone(modelo).fit(X_dev, y_dev)
    tempo_treino = time.perf_counter() - inicio

    inicio = time.perf_counter()
    prob = final.predict_proba(X_te)[:, 1]
    tempo_inferencia = time.perf_counter() - inicio

    met = calcular_metricas(y_te.values, prob, thr)
    for nome, ic in ic_bootstrap(y_te.values, prob).items():
        met[f"{nome}_ic95_inf"], met[f"{nome}_ic95_sup"] = ic
    met["tempo_treino_s"] = tempo_treino
    met["tempo_inferencia_ms_por_1000"] = 1000 * tempo_inferencia / len(X_te) * 1000
    preds = pd.DataFrame({"id_cliente": X_te.index, "y": y_te.values, "prob": prob,
                          "pred": (prob >= thr).astype(int)})
    return final, met, preds


def ic_bootstrap(y, prob, n: int = 1000, seed: int = 42) -> dict:
    """Intervalo de confiança de 95% por bootstrap: reamostra o teste n vezes (com reposição).

    Com 600 clientes no teste, a AUC varia alguns centésimos só por acaso; o intervalo mostra
    se a diferença entre dois modelos no teste é maior que esse ruído.
    """
    rng = np.random.default_rng(seed)
    y, prob = np.asarray(y), np.asarray(prob)
    aucs, praucs = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        aucs.append(roc_auc_score(y[i], prob[i]))
        praucs.append(average_precision_score(y[i], prob[i]))
    return {"roc_auc": tuple(np.percentile(aucs, [2.5, 97.5])),
            "pr_auc": tuple(np.percentile(praucs, [2.5, 97.5]))}


def tabela_thresholds(oof: pd.DataFrame, preds_teste: pd.DataFrame | None, cfg_thr: dict) -> pd.DataFrame:
    """Compara as estratégias de ponto de corte NUM modelo (todo modelo reporta isto).

    O corte de cada estratégia é escolhido nas previsões de validação (OOF). As métricas são mostradas
    na VALIDAÇÃO (é o que se usa para comparar modelos) e no TESTE (só para conferência).
    custo_por_1000 = (custo_fn·FN + custo_fp·FP) por 1.000 clientes, com a razão de custo da config.
    """
    c_fn, c_fp = cfg_thr.get("custo_fn", 5), cfg_thr.get("custo_fp", 1)
    linhas = []
    for est in ["max_f1", "youden", "eer", "custo"]:
        thr = escolher_threshold(oof["y"].values, oof["prob"].values, {**cfg_thr, "estrategia": est})
        bases = [("validação", oof)] + ([("teste", preds_teste)] if preds_teste is not None else [])
        for onde, df in bases:
            m = calcular_metricas(df["y"].values, df["prob"].values, thr)
            linhas.append({"estrategia": est, "conjunto": onde, **{k: m[k] for k in
                           ["threshold", "taxa_aprovacao", "recall", "precisao", "especificidade", "f1", "acuracia"]},
                           "custo_por_1000": 1000 * (c_fn * m["fn"] + c_fp * m["fp"]) / len(df)})
    return pd.DataFrame(linhas)
