"""Gera o RELATÓRIO PADRÃO de um modelo (mesma estrutura e visual para todos).

Números, tabelas e gráficos vêm direto das runs registradas em entregas/<modelo>/runs.yaml
(ninguém digita número à mão). Os textos vêm das células do notebook do modelo que começam
com o marcador <!-- texto:CHAVE -->.

Uso:
    python gerar_relatorio_modelo.py --modelo logreg
Saída (pasta entregas/<modelo>/):
    relatorio_<modelo>.html   abrir no navegador
    relatorio_<modelo>.pdf    gerado automaticamente se houver Chrome/Chromium/Edge; senão,
                              abra o .html e use Imprimir > Salvar como PDF
    resumo.json               números-chave para a Pessoa A
    figuras/*.png, tabelas/*.csv   para reaproveitar no relatório final
"""
import argparse
import base64
import html
import io
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

import markdown
import matplotlib.pyplot as plt
import yaml

from src import relatorio as R

PLACEHOLDER = "✍️"
NOMES = {"logreg": "Regressão Logística", "svm": "SVM (kernel RBF)", "arvore": "Árvore de Decisão",
         "random_forest": "Random Forest", "gboost": "Gradient Boosting", "mlp": "Rede Neural (MLP)"}

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#0b0b0b;max-width:820px;margin:32px auto;
     padding:0 24px;line-height:1.5;font-size:13px}
h1{font-size:22px;margin:0 0 4px} h2{font-size:16px;border-bottom:2px solid #2a78d6;padding-bottom:4px;margin-top:28px}
h3{font-size:13px;margin:16px 0 4px;color:#52514e}
.meta{color:#52514e;font-size:12px;margin-bottom:16px}
table{border-collapse:collapse;width:100%;font-size:11px;margin:8px 0}
th{background:#f1f0ec;text-align:left;padding:4px 6px;border-bottom:1px solid #d6d5cf}
td{padding:4px 6px;border-bottom:1px solid #ecebe6;vertical-align:top}
img{max-width:100%;display:block;margin:8px auto}
.texto{background:#fafaf8;border-left:3px solid #2a78d6;padding:6px 12px;margin:8px 0}
.pendente{background:#fff4e5;border-left:3px solid #eb6834;padding:6px 12px;color:#8a3b12}
.leg{color:#52514e;font-size:11px;text-align:center;margin-top:-4px}
@media print{h2{page-break-after:avoid} img,table{page-break-inside:avoid}}
"""


def textos_do_notebook(caminho: Path) -> dict:
    nb = json.loads(caminho.read_text(encoding="utf-8"))
    out = {}
    for c in nb["cells"]:
        if c["cell_type"] != "markdown":
            continue
        src = "".join(c["source"])
        m = re.match(r"\s*<!--\s*texto:(\w+)\s*-->\s*\n?", src)
        if m:
            out[m.group(1)] = src[m.end():].strip()
    return out


class Doc:
    def __init__(self, pasta: Path):
        self.partes, self.pasta, self.pendentes = [], pasta, []
        (pasta / "figuras").mkdir(parents=True, exist_ok=True)
        (pasta / "tabelas").mkdir(parents=True, exist_ok=True)

    def h(self, nivel, t):
        self.partes.append(f"<h{nivel}>{html.escape(t)}</h{nivel}>")

    def texto(self, textos, chave, titulo=None):
        t = textos.get(chave, "")
        if titulo:
            self.h(3, titulo)
        if not t or PLACEHOLDER in t:
            self.pendentes.append(chave)
            self.partes.append(f"<div class='pendente'>Texto pendente: preencha a célula &lt;!-- texto:{chave} --&gt; no notebook.</div>")
        else:
            self.partes.append(f"<div class='texto'>{markdown.markdown(t, extensions=['tables'])}</div>")

    def tabela(self, df, nome, legenda=""):
        df.to_csv(self.pasta / "tabelas" / f"{nome}.csv", index=False)
        self.partes.append(df.to_html(index=False, border=0, escape=True))
        if legenda:
            self.partes.append(f"<div class='leg'>{html.escape(legenda)}</div>")

    def figura(self, fig, nome, legenda="", largura="100%"):
        fig.savefig(self.pasta / "figuras" / f"{nome}.png", bbox_inches="tight")
        buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight"); plt.close(fig)
        self.partes.append(f"<img style='max-width:{largura}' src='data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}'>")
        if legenda:
            self.partes.append(f"<div class='leg'>{html.escape(legenda)}</div>")

    def imagem(self, caminho: Path, nome, legenda=""):
        shutil.copy(caminho, self.pasta / "figuras" / f"{nome}.png")
        self.partes.append(f"<img src='data:image/png;base64,{base64.b64encode(caminho.read_bytes()).decode()}'>")
        if legenda:
            self.partes.append(f"<div class='leg'>{html.escape(legenda)}</div>")


def gerar(modelo: str, notebook: Path):
    reg = R.registro(modelo)
    textos = textos_do_notebook(notebook)
    pasta = Path("entregas") / modelo
    d = Doc(pasta)
    cfg_modelo = yaml.safe_load(Path(f"configs/{modelo}.yaml").read_text(encoding="utf-8"))

    d.partes.append(f"<h1>Relatório do modelo: {NOMES.get(modelo, modelo)}</h1>")
    d.partes.append(f"<div class='meta'>Projeto Praso – Previsão de Inadimplência · CIN0144 · "
                    f"versão dos dados: <b>{reg.get('versao_dados')}</b> · gerado em {date.today():%d/%m/%Y}</div>")
    d.texto(textos, "identificacao")

    d.h(2, "1. O modelo e por que usá-lo neste problema")
    d.texto(textos, "modelo")

    d.h(2, "2. Configuração e espaço de busca")
    params = cfg_modelo["modelo"].get("params") or {}
    espaco = cfg_modelo.get("tuning", {}).get("espaco", {})
    import pandas as pd
    d.tabela(pd.DataFrame([{"hiperparâmetro": k, "valor padrão (base)": params.get(k, "-"),
                            "espaço de busca (Optuna)": " ".join(map(str, espaco.get(k, ["-"])))}
                           for k in dict.fromkeys(list(params) + list(espaco))]), "configuracao")
    d.texto(textos, "espaco", "Justificativa do espaço de busca")

    d.h(2, "3. Testes de hipótese (validação cruzada 5×2 no dev)")
    if reg.get("hipoteses"):
        d.tabela(R.tabela_hipoteses(reg), "hipoteses",
                 "Cada linha muda um fator em relação ao base; p = Wilcoxon pareado nas 10 rodadas contra o base.")
        d.figura(R.fig_hipoteses(reg), "hipoteses")
    d.texto(textos, "balanceamento", "Desbalanceamento: qual estratégia e por quê")
    d.texto(textos, "cenarios", "Cenários: só cadastro × cadastro + histórico")
    d.texto(textos, "selecao", "Seleção de features")
    d.texto(textos, "externos", "Dados externos e teste com município")

    d.h(2, "4. Tunagem de hiperparâmetros (Optuna)")
    if reg.get("tunagem"):
        d.tabela(R.tabela_tunagem(reg), "tunagem")
        lim = R.tabela_limites(reg)
        if not lim.empty:
            d.tabela(lim, "limites", "Onde cada hiperparâmetro numérico escolhido caiu na faixa de busca "
                                     "(posição 0 = mínimo, 1 = máximo; escala log quando float_log).")
        d.figura(R.fig_trials(reg), "trials")
    d.texto(textos, "tunagem", "Análise da tunagem")

    d.h(2, "5. Overfitting (treino × validação)")
    if reg.get("hipoteses"):
        d.tabela(R.tabela_overfitting(reg), "overfitting")
    d.texto(textos, "overfitting")

    d.h(2, "6. Resultado final (modelo tunado)")
    if reg.get("tunagem"):
        d.tabela(R.tabela_final(reg), "final",
                 "Threshold escolhido na validação (máx. F1); teste usado uma única vez; IC 95% por bootstrap.")
        d.figura(R.fig_roc_pr(reg), "roc_pr")
        d.figura(R.fig_matriz_confusao(reg), "matriz_confusao", largura="45%")
    d.texto(textos, "resultado", "Interpretação dos resultados")
    if reg.get("tunagem"):
        d.h(3, "Pontos de corte: as 4 estratégias")
        d.tabela(R.tabela_thresholds(reg), "thresholds",
                 "Corte escolhido nas previsões de validação (OOF); métricas na validação e no teste. "
                 "custo_por_1000 = (5·FN + 1·FP) por 1.000 clientes.")
    d.texto(textos, "thresholds", "Análise dos pontos de corte")

    if "analise_mlp" in reg.get("extras", {}):
        d.h(2, "7. Análise extra da rede neural")
        pasta_mlp = Path(reg["extras"]["analise_mlp"])
        if (pasta_mlp / "curva_aprendizado.png").exists():
            d.imagem(pasta_mlp / "curva_aprendizado.png", "curva_aprendizado")
        if (pasta_mlp / "mlp_sementes.csv").exists():
            d.tabela(pd.read_csv(pasta_mlp / "mlp_sementes.csv"), "sementes", "Mesma MLP com 5 inicializações diferentes.")
        d.texto(textos, "extra", "Curva de aprendizado, sementes e veredito")

    n = 8 if "analise_mlp" in reg.get("extras", {}) else 7
    d.h(2, f"{n}. Limitações do modelo")
    d.texto(textos, "limitacoes")
    d.h(2, f"{n + 1}. Conclusão do responsável")
    d.texto(textos, "conclusao")

    arq_html = pasta / f"relatorio_{modelo}.html"
    arq_html.write_text(f"<!DOCTYPE html><html lang='pt-BR'><head><meta charset='utf-8'><title>Relatório {modelo}</title>"
                        f"<style>{CSS}</style></head><body>{''.join(d.partes)}</body></html>", encoding="utf-8")
    (pasta / "resumo.json").write_text(json.dumps(R.resumo_json(reg), indent=2, ensure_ascii=False, default=str),
                                       encoding="utf-8")
    print(f"HTML: {arq_html}")
    pdf = imprimir_pdf(arq_html)
    print(f"PDF:  {pdf}" if pdf else "PDF: abra o HTML no navegador e use Imprimir > Salvar como PDF")
    if d.pendentes:
        print(f"ATENÇÃO – textos pendentes: {', '.join(d.pendentes)}")


def imprimir_pdf(arq_html: Path):
    candidatos = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                  "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                  "/Applications/Chromium.app/Contents/MacOS/Chromium",
                  "google-chrome", "chromium", "chromium-browser", "msedge",
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
    for c in candidatos:
        exe = c if Path(c).exists() else shutil.which(c)
        if not exe:
            continue
        pdf = arq_html.with_suffix(".pdf")
        try:  # noqa: SIM105
            subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                            f"--print-to-pdf={pdf.resolve()}", arq_html.resolve().as_uri()],
                           check=True, capture_output=True, timeout=120)
            return pdf
        except Exception:
            continue
    try:  # sem navegador (ex.: Google Colab): tenta o weasyprint
        import weasyprint
        pdf = arq_html.with_suffix(".pdf")
        weasyprint.HTML(filename=str(arq_html)).write_pdf(str(pdf))
        return pdf
    except Exception:
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--notebook", default=None)
    a = ap.parse_args()
    gerar(a.modelo, Path(a.notebook or f"notebooks/modelos/{a.modelo}.ipynb"))
