"""[Pessoa A] Integração: junta as entregas de todos os modelos e escolhe o modelo final.

Lê entregas/<modelo>/runs.yaml de cada modelo entregue e gera em results/final/:
  completo/   comparação dos modelos tunados (cadastro + histórico): leaderboard, Friedman,
              Wilcoxon-Holm, boxplot, curvas ROC/PR e a REGRA DE ESCOLHA (escolha_modelo.md)
  aplicacao/  a mesma comparação só com dados de cadastro (modelo para cliente novo)
  hipoteses_todos.csv   todos os testes de hipótese de todos os modelos numa tabela só
  thresholds_todos_modelos.csv      máx. F1 × Youden × EER × custo em TODOS os modelos (validação e teste)
  ponto_de_operacao.md              em cada estratégia de corte, qual modelo vai melhor na validação
                                    (checa se o modelo escolhido pela AUC também é bom no ponto de operação)
  checagem.md           o que falta / o que está inconsistente nas entregas

Uso: python integrar.py
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from src import relatorio as R

SAIDA = Path("results/final")


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    regs, avisos = {}, []
    for arq in sorted(Path("entregas").glob("*/runs.yaml")):
        reg = yaml.safe_load(arq.read_text(encoding="utf-8"))
        regs[reg["modelo"]] = reg
    if not regs:
        sys.exit("nenhuma entrega encontrada em entregas/*/runs.yaml")

    versoes = {m: r.get("versao_dados") for m, r in regs.items()}
    if len(set(versoes.values())) > 1:
        avisos.append(f"modelos com versões de dados diferentes: {versoes}")
    for m, r in regs.items():
        if "tunagem" not in r:
            avisos.append(f"{m}: sem tunagem/teste")
        if not (Path("entregas") / m / f"relatorio_{m}.html").exists():
            avisos.append(f"{m}: relatório do modelo não gerado")
        for run in R.resumo_json(r)["runs"].values():
            if not (Path("runs") / run).exists():
                avisos.append(f"{m}: run {run} não está na pasta runs/ (foi apagada?)")

    # todos os modelos finais têm que ter usado exatamente as mesmas features (decididas pela Pessoa A)
    for chave in ["tunado", "tunado_aplicacao"]:
        conjuntos = {}
        for m, r in regs.items():
            run = r.get("tunagem", {}).get(chave, {}).get("run")
            if run and (Path("runs") / run / "features.yaml").exists():
                f = yaml.safe_load((Path("runs") / run / "features.yaml").read_text(encoding="utf-8"))
                conjuntos[m] = tuple(sorted(f["numericas"] + f["categoricas"]))
        if len(set(conjuntos.values())) > 1:
            avisos.append(f"{chave}: os modelos NÃO usaram as mesmas features: "
                          + "; ".join(f"{m}={len(c)} colunas" for m, c in conjuntos.items()))

    hip = pd.concat([R.tabela_hipoteses(r).assign(modelo=m) for m, r in regs.items() if "hipoteses" in r])
    hip.to_csv(SAIDA / "hipoteses_todos.csv", index=False)

    dummy = Path("runs/.dummy_run")
    if not dummy.exists() or not (Path("runs") / dummy.read_text().strip()).exists():
        import executar
        from src.config import carregar_config
        dummy.write_text(executar.main(carregar_config("configs/dummy.yaml"), teste=True)["run_id"])
    d = dummy.read_text().strip()

    finais = {m: r["tunagem"]["tunado"]["run"] for m, r in regs.items() if "tunagem" in r}
    aplic = {m: r["tunagem"]["tunado_aplicacao"]["run"] for m, r in regs.items() if "tunagem" in r}
    subprocess.run([sys.executable, "comparar.py", "--runs", d, *finais.values(), "--saida", str(SAIDA / "completo"),
                    "--escolher"], check=True)
    subprocess.run([sys.executable, "comparar.py", "--runs", d, *aplic.values(), "--saida", str(SAIDA / "aplicacao"),
                    "--escolher"], check=True)

    escolhido = (SAIDA / "completo" / "modelo_escolhido.txt").read_text().strip()
    thr = pd.concat([R.tabela_thresholds(r).assign(modelo=m) for m, r in regs.items() if "tunagem" in r],
                    ignore_index=True)
    thr.to_csv(SAIDA / "thresholds_todos_modelos.csv", index=False)
    val = thr[thr["conjunto"] == "validação"]
    linhas = ["# Ponto de operação: o modelo escolhido pela AUC também vai bem com o corte otimizado?\n",
              "Na validação (o teste não é usado para decidir). Cada modelo com o seu próprio corte otimizado.\n",
              "| estratégia | melhor F1 | melhor custo por 1.000 | modelo escolhido: F1 / custo |", "|---|---|---|---|"]
    nome_esc = next(m for m, r in regs.items() if r.get("tunagem", {}).get("tunado", {}).get("run") == escolhido)
    for est, g in val.groupby("estrategia", sort=False):
        bf, bc = g.loc[g["f1"].idxmax()], g.loc[g["custo_por_1000"].idxmin()]
        e = g[g["modelo"] == nome_esc].iloc[0]
        linhas.append(f"| {est} | {bf['modelo']} ({bf['f1']:.3f}) | {bc['modelo']} ({bc['custo_por_1000']:.0f}) | "
                      f"{e['f1']:.3f} / {e['custo_por_1000']:.0f} |")
    (SAIDA / "ponto_de_operacao.md").write_text("\n".join(linhas), encoding="utf-8")
    print("\n" + "\n".join(linhas))

    (SAIDA / "checagem.md").write_text("# Checagem das entregas\n\n" + ("\n".join(f"- {a}" for a in avisos) or "- tudo ok")
                                       + "\n", encoding="utf-8")
    print("\nchecagem:", *(avisos or ["tudo ok"]), sep="\n- ")


if __name__ == "__main__":
    main()
