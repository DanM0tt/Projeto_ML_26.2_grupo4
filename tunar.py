"""Tunagem de hiperparâmetros com Optuna (Optimizer do TrailKeeper).

O espaço de busca fica na própria config do modelo, em `tuning.espaco`, no formato:
    nome_param: [int, min, max]
    nome_param: [float, min, max]
    nome_param: [float_log, min, max]      # busca em escala log (ex.: C, learning_rate)
    nome_param: [categorical, a, b, c]

Objetivo: maximizar a ROC-AUC média em validação cruzada estratificada (5 folds) no DEV.
O teste NUNCA é usado aqui.

Uso:
    python tunar.py --config configs/logreg.yaml
    python tunar.py --config configs/gboost.yaml --set features.cenario=aplicacao tuning.n_trials=20
Saída: runs/tune_<...>/  (trials.csv, melhores_params.yaml, config_tunada.yaml)
Depois: python executar.py --config runs/tune_<...>/config_tunada.yaml --teste
"""
import argparse
import copy

import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score

from executar import preparar_dados
from src.config import carregar_config
from src.models import criar_modelo
from src.tracking import Run


def sugerir(trial, nome, espaco):
    tipo, *args = espaco
    if tipo == "int":
        return trial.suggest_int(nome, int(args[0]), int(args[1]))
    if tipo == "float":
        return trial.suggest_float(nome, float(args[0]), float(args[1]))
    if tipo == "float_log":
        return trial.suggest_float(nome, float(args[0]), float(args[1]), log=True)
    if tipo == "categorical":
        return trial.suggest_categorical(nome, args)
    raise ValueError(f"tipo de espaço desconhecido: {tipo}")


def main(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["tag"] = "tune"
    run = Run(cfg)
    X_dev, y_dev, _, _, tipos = preparar_dados(cfg)
    cv = StratifiedKFold(n_splits=cfg["validacao"]["n_splits"], shuffle=True, random_state=cfg["seed"])
    espaco = cfg["tuning"]["espaco"]

    def objetivo(trial):
        c = copy.deepcopy(cfg)
        c["modelo"]["params"] = {**(c["modelo"].get("params") or {}),
                                 **{k: sugerir(trial, k, v) for k, v in espaco.items()}}
        modelo = criar_modelo(c, tipos)
        return cross_val_score(modelo, X_dev, y_dev, cv=cv, scoring="roc_auc", n_jobs=-1).mean()

    estudo = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=cfg["seed"]))
    estudo.optimize(objetivo, n_trials=cfg["tuning"]["n_trials"], show_progress_bar=False)

    run.salvar_csv("trials.csv", estudo.trials_dataframe())
    run.salvar_yaml("melhores_params.yaml", estudo.best_params)
    final = copy.deepcopy(cfg)
    final.pop("run_id", None)
    final["tag"] = "tunado"
    final["modelo"]["params"] = {**(final["modelo"].get("params") or {}), **estudo.best_params}
    run.salvar_yaml("config_tunada.yaml", final)
    run.log(f"melhor roc_auc CV={estudo.best_value:.4f} params={estudo.best_params}")
    run.log(f"próximo passo: python executar.py --config {run.dir}/config_tunada.yaml --teste")
    return str(run.dir)


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True, help="um ou mais yaml (aplicados em ordem)")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    main(carregar_config(a.config, a.set))
