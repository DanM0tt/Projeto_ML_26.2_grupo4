"""Bateria PADRÃO de experimentos – a mesma para todos os modelos (usada pelos notebooks de modelo).

Cada teste muda UM fator em relação ao "base" (config padrão do modelo, cenário completo,
sem balanceamento) e é avaliado só na VALIDAÇÃO (CV 5x2 no dev). O teste final (20%) só é
usado nos modelos tunados.

    base              config padrão do modelo
    bal_class_weight  pesos por classe (não existe para a MLP)
    bal_smote         SMOTE (só no treino de cada fold)
    cen_aplicacao     só dados de cadastro (cliente novo)
    selecao           só as features selecionadas pela Pessoa A (SFS)
    macro             + indicadores do Banco Central (Selic, IPCA, inadimplência PJ)
    sem_municipio     sem a coluna município (teste de discriminação geográfica)
                      (vira "com_municipio" se a Pessoa A tiver tirado o município do base)
    tunado            Optuna + treino final + TESTE, cenário completo
    tunado_aplicacao  Optuna + treino final + TESTE, só cadastro

Tudo fica registrado em entregas/<modelo>/runs.yaml (é o que a Pessoa A recebe).
"""
import contextlib
import io
from pathlib import Path

import optuna
import yaml

import executar
import tunar
from src.config import carregar_config

optuna.logging.set_verbosity(optuna.logging.WARNING)

HIPOTESES = {
    "base": [],
    "bal_class_weight": ["balanceamento=class_weight"],
    "bal_smote": ["balanceamento=smote"],
    "cen_aplicacao": ["features.cenario=aplicacao"],
    "selecao": "SELECAO",
    "macro": ["features.macro=true"],
    "sem_municipio": ["features.remover=[municipio]"],
}
SEM_CLASS_WEIGHT = {"mlp", "knn"}


def _caminho_selecao() -> str:
    p = Path("configs/extras/features_selecionadas.yaml")
    return str(p if p.exists() else Path("configs/extras/exemplo_selecao_features.yaml"))


def _registro(modelo: str) -> tuple[Path, dict]:
    pasta = Path("entregas") / modelo
    pasta.mkdir(parents=True, exist_ok=True)
    arq = pasta / "runs.yaml"
    reg = yaml.safe_load(arq.read_text(encoding="utf-8")) if arq.exists() else {}
    return arq, reg or {}


def _salvar(arq: Path, reg: dict):
    arq.write_text(yaml.safe_dump(reg, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _checar_yaml_modelo(modelo: str):
    """Garante que o YAML do modelo não mexe em dados: features e cenário são decididos só pela Pessoa A."""
    cfg = yaml.safe_load(Path(f"configs/{modelo}.yaml").read_text(encoding="utf-8")) or {}
    proibidas = [k for k in ("features", "dados", "validacao", "threshold", "seed", "versao_dados") if k in cfg]
    if proibidas:
        raise ValueError(f"configs/{modelo}.yaml não pode definir {proibidas}: isso é igual para todos os modelos "
                         "e só a Pessoa A altera (configs/base.yaml).")


def _rodar(configs, overrides, teste=False, silencioso=True) -> str:
    cfg = carregar_config(configs, overrides)
    with contextlib.redirect_stdout(io.StringIO()) if silencioso else contextlib.nullcontext():
        return executar.main(cfg, teste=teste)["run_id"]


def limpar_modelo(modelo: str):
    """Apaga SÓ as execuções e a entrega deste modelo, para refazer a bateria do zero. Não toca nas dos colegas."""
    import shutil
    n = 0
    for d in Path("runs").glob(f"{modelo}_*"):
        if d.is_dir():
            shutil.rmtree(d); n += 1
    if (Path("entregas") / modelo).exists():
        shutil.rmtree(Path("entregas") / modelo)
    print(f"{n} execuções de '{modelo}' apagadas, e entregas/{modelo}/ limpa.")


limpar_ensaio = limpar_modelo  # nome antigo


def carregar_registro(modelo: str) -> dict:
    """Lê o registro salvo (entregas/<modelo>/runs.yaml) sem rodar nada de novo."""
    arq, reg = _registro(modelo)
    if not reg.get("hipoteses"):
        raise RuntimeError(f"Ainda não há testes de hipótese salvos para '{modelo}': rode a seção 3 com REFAZER_HIPOTESES = True.")
    return reg


def sugerir_balanceamento(reg: dict) -> str:
    """Regra única para todos: fica 'nenhum', a não ser que outra estratégia melhore a ROC-AUC de
    validação com significância (Wilcoxon p < 0,05). Assim ninguém escolhe por gosto."""
    from src.relatorio import tabela_hipoteses
    t = tabela_hipoteses(reg)
    cand = t[t["teste"].str.startswith("bal_") & (t["Δ AUC vs base"] > 0) & (t["p (Wilcoxon)"] < 0.05)]
    if cand.empty:
        return "nenhum"
    return cand.sort_values("Δ AUC vs base", ascending=False)["teste"].iloc[0].removeprefix("bal_")


def rodar_hipoteses(modelo: str, so: list[str] | None = None) -> dict:
    """Roda os testes de hipótese (validação apenas). `so` = lista de testes, se quiser rodar parte."""
    _checar_yaml_modelo(modelo)
    arq, reg = _registro(modelo)
    reg.setdefault("modelo", modelo)
    reg["versao_dados"] = carregar_config(f"configs/{modelo}.yaml").get("versao_dados", "?")
    reg.setdefault("hipoteses", {})
    hipoteses = dict(HIPOTESES)
    if "municipio" in (carregar_config(f"configs/{modelo}.yaml")["features"].get("remover") or []):
        hipoteses.pop("sem_municipio")              # a Pessoa A tirou o município do base:
        hipoteses["com_municipio"] = ["features.remover=[]"]   # então o teste é colocá-lo de volta
    for nome, ov in hipoteses.items():
        if so and nome not in so:
            continue
        if nome == "bal_class_weight" and modelo in SEM_CLASS_WEIGHT:
            continue
        configs = [f"configs/{modelo}.yaml"]
        if ov == "SELECAO":
            configs.append(_caminho_selecao())
            ov = []
        fixos = [f"tag={nome}"] + ([] if nome.startswith("bal_") else ["balanceamento=nenhum"])
        run_id = _rodar(configs, ov + fixos)
        reg["hipoteses"][nome] = run_id
        print(f"{nome:18s} -> {run_id}")
        _salvar(arq, reg)
    return reg


def rodar_tunagem(modelo: str, balanceamento: str, n_trials: int | None = None) -> dict:
    """Optuna nos 2 cenários com o balanceamento escolhido + treino final + avaliação no TESTE."""
    _checar_yaml_modelo(modelo)
    arq, reg = _registro(modelo)
    reg["balanceamento_escolhido"] = balanceamento
    reg["balanceamento_sugerido_pela_regra"] = sugerir_balanceamento(reg) if reg.get("hipoteses") else None
    reg.setdefault("tunagem", {})
    for cen, chave in [("aplicacao_comportamental", "tunado"), ("aplicacao", "tunado_aplicacao")]:
        ov = [f"features.cenario={cen}", f"balanceamento={balanceamento}"]
        if n_trials:
            ov.append(f"tuning.n_trials={n_trials}")
        cfg = carregar_config(f"configs/{modelo}.yaml", ov)
        print(f"tunando {modelo} | {cen} ({cfg['tuning']['n_trials']} tentativas)...")
        with contextlib.redirect_stdout(io.StringIO()):
            pasta_tune = tunar.main(cfg)
        run_id = _rodar([f"{pasta_tune}/config_tunada.yaml"], ["run_id=null", f"tag={chave}"], teste=True)
        reg["tunagem"][chave] = {"tune": pasta_tune, "run": run_id}
        print(f"{chave:18s} -> {run_id}")
        _salvar(arq, reg)
    return reg


def registrar_extra(modelo: str, chave: str, valor):
    """Guarda qualquer resultado extra no registro (ex.: pasta da análise da MLP)."""
    arq, reg = _registro(modelo)
    reg.setdefault("extras", {})[chave] = valor
    _salvar(arq, reg)
