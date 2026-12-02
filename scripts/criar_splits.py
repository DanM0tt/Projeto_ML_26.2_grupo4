"""Cria data/splits.csv: divisão fixa entre desenvolvimento (80%) e teste (20%), estratificada pelo alvo.

Reproduz exatamente a divisão usada no projeto (semente 42, na ordem de linhas de data/raw/clientes.csv).

Uso:
  python scripts/criar_splits.py
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[1]


def main():
    clientes = pd.read_csv(RAIZ / "data/raw/clientes.csv", dtype={"id_cliente": str})
    _, teste = train_test_split(clientes["id_cliente"], test_size=0.2,
                                stratify=clientes["inadimplente"], random_state=42)
    splits = pd.DataFrame({"id_cliente": clientes["id_cliente"]})
    splits["split"] = splits["id_cliente"].isin(set(teste)).map({True: "teste", False: "dev"})
    splits = splits.sort_values("id_cliente")
    splits.to_csv(RAIZ / "data/splits.csv", index=False)
    print(splits["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
