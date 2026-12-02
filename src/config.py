"""Leitura de configs YAML (padrão TrailKeeper: o experimento é descrito por config).

Cada experimento = configs/base.yaml  +  configs/<modelo>.yaml [+ outros yaml]  +  overrides.
Exemplos:
    python executar.py --config configs/logreg.yaml configs/extras/features_selecionadas.yaml
    python executar.py --config configs/logreg.yaml --set balanceamento=smote features.cenario=aplicacao
"""
import copy
import yaml


def _merge(base: dict, extra: dict) -> dict:
    """Junta dois dicionários de forma recursiva (extra sobrescreve base)."""
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _parse_valor(texto: str):
    """Converte '0.5' -> 0.5, 'true' -> True, '[a,b]' -> lista etc. usando o próprio YAML."""
    return yaml.safe_load(texto)


def aplicar_overrides(cfg: dict, overrides: list[str]) -> dict:
    """Aplica overrides no formato chave.subchave=valor."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        chave, valor = item.split("=", 1)
        atual = cfg
        partes = chave.split(".")
        for p in partes[:-1]:
            atual = atual.setdefault(p, {})
        atual[partes[-1]] = _parse_valor(valor)
    return cfg


def carregar_config(caminhos: str | list[str], overrides: list[str] | None = None,
                    caminho_base: str = "configs/base.yaml") -> dict:
    """base.yaml + um ou mais YAMLs (aplicados em ordem) + overrides.

    Ex.: carregar_config(["configs/logreg.yaml", "configs/extras/selecao.yaml"])
    """
    if isinstance(caminhos, str):
        caminhos = [caminhos]
    with open(caminho_base, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for caminho in caminhos:
        with open(caminho, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f))
    return aplicar_overrides(cfg, overrides)
