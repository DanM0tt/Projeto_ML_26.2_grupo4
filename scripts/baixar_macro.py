"""Baixa os indicadores macro do Banco Central (API pública do SGS) -> data/external/macro_mensal.csv

Uso: python scripts/baixar_macro.py      (precisa de internet; não precisa de cadastro)
Séries: 4189 (Selic acumulada no mês, anualizada), 433 (IPCA mensal), 21083 (inadimplência PJ).
"""
import json
import urllib.request

import numpy as np
import pandas as pd

URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{}/dados?formato=json&dataInicial=01/01/2021&dataFinal=31/12/2026"


def serie(codigo: int, nome: str) -> pd.Series:
    with urllib.request.urlopen(URL.format(codigo), timeout=30) as r:
        d = pd.DataFrame(json.load(r))
    d["mes"] = pd.to_datetime(d["data"], format="%d/%m/%Y").dt.strftime("%Y-%m")
    return d.set_index("mes")["valor"].astype(float).rename(nome)


if __name__ == "__main__":
    df = pd.concat([serie(4189, "selic_aa"), serie(433, "ipca_mensal"),
                    serie(21083, "inadimplencia_pj_brasil")], axis=1).sort_index()
    df["ipca_12m"] = ((1 + df["ipca_mensal"] / 100).rolling(12).apply(np.prod, raw=True) - 1) * 100
    df = df.drop(columns="ipca_mensal").round(2).loc["2022-01":]
    df.reset_index().to_csv("data/external/macro_mensal.csv", index=False)
    print(df.tail())
