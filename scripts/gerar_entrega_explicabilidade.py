"""Monta entregas/explicabilidade/ a partir do notebook 05 (textos) e das saídas do explicar.py (figuras e tabelas).

Uso: python scripts/gerar_entrega_explicabilidade.py --escolhido <run_id> --referencia <run_id>
Saída: entregas/explicabilidade/explicabilidade.md (textos + figuras, para a Pessoa A usar no relatório),
       figuras/ e tabelas/ (do modelo escolhido; as da referência com o prefixo ref_).
"""
import argparse
import json
import re
import shutil
from pathlib import Path

ORDEM = [("importancia", "Importância global (Permutation Feature Importance)", "importancia_permutacao.png"),
         ("pdp", "Efeito das principais features (PDP / ICE)", "pdp_ice.png"),
         ("coeficientes", "Coeficientes (odds ratios)", None),
         ("lime", "Explicações locais (LIME)", "lime_perto_do_threshold.png"),
         ("limitacoes", "Limitações das explicações", None),
         ("conclusao", "Conclusão", None)]


def textos(nb_path: Path) -> dict:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    out = {}
    for c in nb["cells"]:
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        m = re.match(r"\s*<!--\s*texto:(\w+)\s*-->\s*\n?", src)
        if c["cell_type"] == "markdown" and m:
            out[m.group(1)] = src[m.end():].strip()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--escolhido", required=True)
    ap.add_argument("--referencia", required=True)
    ap.add_argument("--notebook", default="notebooks/05_explicabilidade.ipynb")
    a = ap.parse_args()
    saida = Path("entregas/explicabilidade")
    (saida / "figuras").mkdir(parents=True, exist_ok=True)
    (saida / "tabelas").mkdir(parents=True, exist_ok=True)
    for prefixo, run in [("", a.escolhido), ("ref_", a.referencia)]:
        for f in (Path("runs") / run / "explicabilidade").glob("*"):
            destino = saida / ("figuras" if f.suffix == ".png" else "tabelas") / f"{prefixo}{f.name}"
            shutil.copy(f, destino)
    t = textos(Path(a.notebook))
    pendentes = [k for k, v in t.items() if "✍️" in v]
    linhas = [f"# Explicabilidade do modelo final", "",
              f"{t.get('identificacao', '')}", f"Modelo escolhido: `{a.escolhido}` · referência (maior AUC): `{a.referencia}`", ""]
    for chave, titulo, fig in ORDEM:
        linhas += [f"## {titulo}", "", t.get(chave, "(sem texto)"), ""]
        if fig and (saida / "figuras" / fig).exists():
            linhas += [f"![{titulo}](figuras/{fig})", ""]
    (saida / "explicabilidade.md").write_text("\n".join(linhas), encoding="utf-8")
    print("entrega em", saida)
    print("ATENÇÃO, textos pendentes: " + ", ".join(pendentes) if pendentes else "todos os textos preenchidos")
