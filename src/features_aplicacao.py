"""[Pessoa A] Features de APLICAÇÃO (cadastro, Serasa, iFood, Google Maps) – os 3.000 clientes.

Só a Pessoa A edita este arquivo. Pode adicionar, remover ou transformar colunas à vontade:
o resto do pipeline se adapta sozinho (numéricas/categóricas são detectadas pelo tipo).
Regra: 1 linha por cliente, índice = id_cliente; categóricas como texto, numéricas como número.
"""
import pandas as pd

from src.utils_faixas import faixa_para_ordinal

def features_aplicacao(cli: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=cli["id_cliente"])
    c = cli.set_index("id_cliente")

    # categóricas (one-hot no pipeline; categorias raras serão agrupadas lá)
    X["segmento_cliente"] = c["segmento_cliente"]
    X["natureza_juridica"] = c["natureza_juridica"].str.split(" - ").str[0]  # só o código
    X["fonte_cliente"] = c["fonte_cliente"]
    X["municipio"] = c["municipio"]
    X["cnae_divisao"] = c["cnae_codigo"].str[:2]  # 153 códigos -> divisão CNAE (2 dígitos)

    # faixas ordenadas
    X["capital_social_ord"] = faixa_para_ordinal(c["capital_social"])
    X["idade_cnpj_ord"] = faixa_para_ordinal(c["idade_cnpj"])

    # Serasa (contagens)
    X["serasa_negativacoes"] = c["serasa_contagem_negativacoes"].astype(float)
    X["serasa_protestos"] = c["serasa_contagem_protestos"].astype(float)
    X["serasa_socio_negativado"] = c["serasa_socio_tem_negativacao"].astype(int)
    credores = c["serasa_credores"].fillna("")
    X["serasa_n_tipos_credores"] = credores.map(lambda s: 0 if s == "" else len(s.split(", ")))
    X["serasa_credor_financeiro"] = credores.str.contains("Banc|Financeiro", regex=True).astype(int)

    # presença digital (iFood / Google Maps)
    # perfil no iFood = tem contagem de avaliações OU faixa de preço (a faixa aparece em 363 clientes, a contagem em 186)
    X["tem_ifood"] = (c["ifood_contagem_avaliacoes"].notna() | c["ifood_faixa_preco"].notna()).astype(int)
    X["ifood_avaliacoes_ord"] = faixa_para_ordinal(c["ifood_contagem_avaliacoes"])
    X["ifood_preco_ord"] = c["ifood_faixa_preco"].fillna("").str.len()  # '$$$' -> 3, vazio -> 0
    X["tem_google_maps"] = c["google_maps_contagem_avaliacoes"].notna().astype(int)
    X["gmaps_avaliacoes_ord"] = faixa_para_ordinal(c["google_maps_contagem_avaliacoes"])
    # removidas (EDA, notebooks/01_eda.ipynb): uf (constante = CE), google_maps_tem_website (idêntica a
    # tem_google_maps), google_maps_avaliacao (98,9% vazia). municipio sai no configs/base.yaml (features.remover).
    # Contagens do Serasa ficam cruas: log1p foi testado e não mudou a AUC de nenhum modelo.
    return X


