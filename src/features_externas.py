"""[Pessoa A] Features de DADOS EXTERNOS (enriquecimento). Liga/desliga em configs/base.yaml.

Única fonte externa testada: indicadores macroeconômicos do Banco Central (SGS), por mês:
  selic_aa                 série 4189  Selic acumulada no mês, anualizada (% a.a.)
  ipca_12m                 série 433   IPCA mensal, acumulado em 12 meses (%)
  inadimplencia_pj_brasil  série 21083 % da carteira PJ com atraso > 90 dias (Brasil)
Arquivo: data/external/macro_mensal.csv (gerado por scripts/baixar_macro.py).

Por que só macro? É a única fonte que (1) dá para cruzar com estes dados, (2) não cria
discriminação entre clientes (é igual para todos no mesmo mês) e (3) é pública.
As outras fontes consideradas e o motivo de não usá-las estão no relatório final (docs/relatorio_final.pdf).

Chave de ligação: o mês do 1º pedido do cliente (só existe para quem tem histórico, ~22%).
Para não usar informação do futuro, cada indicador entra com a defasagem de publicação:
  Selic: mesmo mês (decisão do Copom é pública na hora) · IPCA: mês anterior · inadimplência: 2 meses antes.
Clientes sem histórico ficam vazios (o pipeline imputa) e a flag tem_historico os diferencia.
"""
import pandas as pd

DEFASAGEM = {"selic_aa": 0, "ipca_12m": 1, "inadimplencia_pj_brasil": 2}


def features_macro(pedidos: pd.DataFrame, ids: pd.Index, caminho: str) -> pd.DataFrame:
    macro = pd.read_csv(caminho).set_index("mes").sort_index()
    for col, lag in DEFASAGEM.items():
        macro[col] = macro[col].shift(lag)
    primeiro_mes = (pd.to_datetime(pedidos["data_entrega"]).groupby(pedidos["id_cliente"]).min()
                    .dt.strftime("%Y-%m"))
    out = macro.reindex(primeiro_mes.values)
    out.index = primeiro_mes.index
    return out.add_prefix("macro_").reindex(ids)
