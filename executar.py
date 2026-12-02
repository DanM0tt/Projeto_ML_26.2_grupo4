"""Executa UM experimento: treino + validação cruzada (e, com --teste, avaliação final no teste).

Uso:
    python executar.py --config configs/logreg.yaml
    python executar.py --config configs/logreg.yaml --set balanceamento=smote
    python executar.py --config configs/random_forest.yaml --set features.cenario=aplicacao --teste
    python executar.py --config runs/<tune_id>/config_tunada.yaml --teste

Fluxo (workflow TrailKeeper):
  Data loader -> Pre-processing -> Modeling -> Validation (threshold + métricas) -> [Test] -> Artifacts
"""
import argparse

import joblib

from src.config import carregar_config
from src.data_loader import carregar_brutos
from src.models import criar_modelo
from src.pre_processing import montar_features
from src.tracking import Run
from src.validation import avaliar_teste, validacao_cruzada


def preparar_dados(cfg):
    clientes, pedidos, splits = carregar_brutos(cfg)                 # 1. data loader
    X, y, tipos = montar_features(cfg, clientes, pedidos)            # 2. pre-processing
    s = splits.set_index("id_cliente").loc[X.index, "split"]
    dev, te = s == "dev", s == "teste"
    return X[dev], y[dev], X[te], y[te], tipos


def main(cfg, teste: bool = False) -> dict:
    run = Run(cfg)
    run.log(f"RUN {run.id}")
    X_dev, y_dev, X_te, y_te, tipos = preparar_dados(cfg)
    run.log(f"dev={X_dev.shape} teste={X_te.shape} | taxa inadimplência dev={y_dev.mean():.3f}")
    run.salvar_yaml("features.yaml", tipos)

    modelo = criar_modelo(cfg, tipos)                                # 3. modeling
    run.log(f"modelo: {modelo.steps[-1][1]}")

    run.log("validação cruzada...")                                  # 4. validation
    oof, por_fold, resumo, thr = validacao_cruzada(modelo, X_dev, y_dev, cfg, log=run.log)
    run.salvar_csv("oof.csv", oof)
    run.salvar_csv("cv_por_fold.csv", por_fold)
    run.salvar_json("metricas_validacao.json", resumo)
    run.log(f"VALIDAÇÃO roc_auc={resumo['roc_auc_media']:.4f}±{resumo['roc_auc_dp']:.4f} "
            f"f1={resumo['f1_media']:.4f} threshold={thr:.2f}")

    if teste:                                                        # 5. test (uma vez só!)
        final, met, preds = avaliar_teste(modelo, X_dev, y_dev, X_te, y_te, thr)
        run.salvar_json("metricas_teste.json", met)
        run.salvar_csv("preds_teste.csv", preds)
        joblib.dump(final, run.dir / "modelo.joblib")
        run.log(f"TESTE roc_auc={met['roc_auc']:.4f} f1={met['f1']:.4f} "
                f"recall={met['recall']:.4f} precisao={met['precisao']:.4f}")
    resumo["run_id"] = run.id
    return resumo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", required=True, help="um ou mais yaml (aplicados em ordem)")
    ap.add_argument("--set", nargs="*", default=[], help="overrides chave.sub=valor")
    ap.add_argument("--teste", action="store_true", help="avalia também no conjunto de teste")
    a = ap.parse_args()
    r = main(carregar_config(a.config, a.set), teste=a.teste)
    print(f"run_id: {r['run_id']}")
