"""[Compartilhado – estável] Tracking & Artifacts (padrão TrailKeeper).

Cada execução gera uma pasta runs/<run_id>/ com TUDO que é preciso para reproduzir e
recalcular métricas sem treinar de novo:
    config.yaml        configuração exata usada
    log.txt            o que aconteceu
    cv_por_fold.csv    métricas de cada fold (teste estatístico usa isto)
    oof.csv            previsões de validação (out-of-fold)
    metricas_validacao.json
    metricas_teste.json, preds_teste.csv, modelo.joblib   (só com --teste)
"""
import json
from datetime import datetime
from pathlib import Path

import yaml


def gerar_run_id(cfg: dict) -> str:
    partes = [cfg["modelo"]["nome"], cfg["features"]["cenario"], cfg.get("balanceamento", "nenhum")]
    if cfg.get("tag"):
        partes.append(str(cfg["tag"]))
    return "_".join(partes) + "_" + datetime.now().strftime("%Y%m%d_%H%M%S")


class Run:
    def __init__(self, cfg: dict, base: str = "runs"):
        self.id = cfg.get("run_id") or gerar_run_id(cfg)
        cfg["run_id"] = self.id
        self.dir = Path(base) / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.salvar_yaml("config.yaml", cfg)
        self._log = open(self.dir / "log.txt", "a", encoding="utf-8")

    def log(self, msg: str):
        linha = f"[{datetime.now():%H:%M:%S}] {msg}"
        print(linha)
        self._log.write(linha + "\n")
        self._log.flush()

    def salvar_json(self, nome: str, dados: dict):
        with open(self.dir / nome, "w", encoding="utf-8") as f:
            json.dump(dados, f, indent=2, ensure_ascii=False)

    def salvar_yaml(self, nome: str, dados: dict):
        with open(self.dir / nome, "w", encoding="utf-8") as f:
            yaml.safe_dump(dados, f, allow_unicode=True, sort_keys=False)

    def salvar_csv(self, nome: str, df):
        df.to_csv(self.dir / nome, index=False)
