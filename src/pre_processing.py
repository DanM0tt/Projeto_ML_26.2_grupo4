"""Monta a matriz de features (junta as duas trilhas de dados). Arquivo pequeno e estável.

INTERFACE (contrato com o resto do time – não mudar a assinatura):
    montar_features(cfg, clientes, pedidos) -> X, y, tipos
      X     : DataFrame indexado por id_cliente, uma coluna por feature (ainda NÃO escalado/one-hot)
      y     : Series 0/1 (inadimplente), mesmo índice de X
      tipos : {"numericas": [...], "categoricas": [...]}

Quem mexe em quê (para não dar conflito no git):
    src/features_aplicacao.py, src/features_comportamentais.py,
    src/features_externas.py, configs/extras/  -> só a Pessoa A (tratamento dos dados)

Escala, imputação final e one-hot ficam no Pipeline do modelo (src/models.py), para serem
ajustados SÓ no treino de cada fold (evita vazamento de informação da validação/teste).
"""
import pandas as pd

from src.features_aplicacao import features_aplicacao
from src.features_comportamentais import features_comportamentais
from src.features_externas import features_macro
from src.utils_faixas import faixa_para_ordinal, limite_inferior  # noqa: F401 (reexporta p/ notebooks)

def montar_features(cfg: dict, clientes: pd.DataFrame, pedidos: pd.DataFrame):
    X = features_aplicacao(clientes)

    if cfg["features"]["cenario"] == "aplicacao_comportamental":
        X = X.join(features_comportamentais(pedidos, X.index))
    elif cfg["features"]["cenario"] != "aplicacao":
        raise ValueError("features.cenario deve ser 'aplicacao' ou 'aplicacao_comportamental'")

    # enriquecimento externo (opcional): indicadores macro no mês do 1º pedido
    if cfg["features"].get("macro"):
        if cfg["features"]["cenario"] != "aplicacao_comportamental":
            raise ValueError("features.macro exige cenario aplicacao_comportamental (usa a data dos pedidos)")
        X = X.join(features_macro(pedidos, X.index, cfg["dados"]["macro"]))

    # remoção de colunas (opcional): ex. testar o modelo sem município
    remover = cfg["features"].get("remover") or []
    X = X.drop(columns=[c for c in remover if c in X.columns])

    # seleção de features (opcional): lista explícita na config
    selecao = cfg["features"].get("colunas")
    if selecao:
        X = X[selecao]

    categoricas = [col for col in X.columns if not pd.api.types.is_numeric_dtype(X[col])]
    numericas = [col for col in X.columns if col not in categoricas]
    X[numericas] = X[numericas].astype(float)  # tudo numérico como float (evita problemas no PDP)
    y = clientes.set_index("id_cliente").loc[X.index, "inadimplente"].astype(int)
    return X, y, {"numericas": numericas, "categoricas": categoricas}

