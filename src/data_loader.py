"""[Compartilhado – estável] Data Loader: só LÊ os dados brutos. Não transforma nada.

Bases (Desafio 1 Praso – Inadimplência):
  - clientes.csv : 1 linha por cliente (dados de APLICAÇÃO/cadastro) + alvo `inadimplente`
  - pedidos.csv  : 1 linha por pedido (dados COMPORTAMENTAIS: valor, atraso, data)
  - splits.csv   : divisão fixa dev/teste por id_cliente (NÃO alterar – garante comparação justa)
"""
import pandas as pd


def carregar_brutos(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = cfg["dados"]
    clientes = pd.read_csv(d["clientes"], dtype={"id_cliente": str})
    pedidos = pd.read_csv(d["pedidos"], dtype={"id_cliente": str, "id_pedido": str})
    splits = pd.read_csv(d["splits"], dtype={"id_cliente": str})
    return clientes, pedidos, splits
