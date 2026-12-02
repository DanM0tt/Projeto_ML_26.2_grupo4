# Dados

Os dados da Praso foram fornecidos para uso na disciplina e **não estão neste repositório**.

Para reproduzir o projeto, coloque os dois arquivos em `data/raw/`:

| Arquivo | Conteúdo |
|---|---|
| `data/raw/clientes.csv` | cadastro: 3.000 clientes × 19 colunas, incluindo o alvo `inadimplente` |
| `data/raw/pedidos.csv` | histórico: 1.977 pedidos (`id_pedido`, `id_cliente`, `valor`, `atraso`, `data_entrega`) |

Se você tiver os PDFs originais da Praso, `scripts/pdf_para_csv.py` gera esses dois CSVs.

Depois, crie a divisão fixa entre desenvolvimento e teste:

```bash
python scripts/criar_splits.py
```

`data/external/macro_mensal.csv` (Selic, IPCA e inadimplência de pessoas jurídicas, do Banco Central) é público e já está
incluído; `scripts/baixar_macro.py` o recria.
