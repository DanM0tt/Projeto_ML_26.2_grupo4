"""[Pessoa A] Features COMPORTAMENTAIS (histórico de pedidos) – só ~22% dos clientes têm.

Só a Pessoa A edita este arquivo. Regra: devolver 1 linha por id em `ids` (reindex),
clientes sem histórico preenchidos com 0 + a flag `tem_historico`.
"""
import pandas as pd

from src.utils_faixas import faixa_para_ordinal

def features_comportamentais(ped: pd.DataFrame, ids: pd.Index) -> pd.DataFrame:
    p = ped.copy()
    p["atraso_ord"] = faixa_para_ordinal(p["atraso"]) - 1      # 0 = pagou em dia, 1 = (0,2] ...
    p["valor_ord"] = faixa_para_ordinal(p["valor"])            # 1 = (0,500] ...
    p["atrasou"] = (p["atraso_ord"] >= 1).astype(int)
    p["atraso_grave"] = (p["atraso_ord"] >= 3).astype(int)     # > 4 dias: na EDA a inadimplência salta de 17% para 36%

    g = p.groupby("id_cliente").agg(
        hist_n_pedidos=("id_pedido", "size"),
        hist_atraso_max=("atraso_ord", "max"),
        hist_atraso_medio=("atraso_ord", "mean"),
        hist_frac_atrasados=("atrasou", "mean"),
        hist_frac_atraso_grave=("atraso_grave", "mean"),
        hist_valor_medio=("valor_ord", "mean"),
        hist_valor_max=("valor_ord", "max"),
    )
    g = g.reindex(ids)
    g["tem_historico"] = g["hist_n_pedidos"].notna().astype(int)
    return g.fillna(0)  # sem histórico -> 0 (a flag tem_historico diferencia do "0 real")


