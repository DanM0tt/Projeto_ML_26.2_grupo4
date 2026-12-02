"""Utilidades comuns: converter faixas '(a, b]' em números ordenados. (compartilhado – avise antes de mudar)"""
import re

import numpy as np
import pandas as pd

_INTERVALO = re.compile(r"\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]")


def limite_inferior(txt) -> float:
    """'(1500, 2000]' -> 1500.0 ; NaN -> NaN"""
    if pd.isna(txt):
        return np.nan
    m = _INTERVALO.match(str(txt))
    return float(m.group(1)) if m else np.nan


def faixa_para_ordinal(serie: pd.Series) -> pd.Series:
    """Converte faixas '(a, b]' em posição ordenada 1..k. Ausente vira 0.

    Por que 0 para ausente? Nas colunas de iFood/Google Maps o vazio significa
    'cliente não tem perfil na plataforma' (ausência estrutural, não aleatória),
    então '0' (= nenhuma presença) tem significado e mantém a ordem.
    """
    inf = serie.map(limite_inferior)
    ordem = {v: i + 1 for i, v in enumerate(sorted(inf.dropna().unique()))}
    return inf.map(ordem).fillna(0).astype(int)


