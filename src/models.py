"""Fábrica de modelos (Modeling structure + training algorithm).

Cada modelo vira um Pipeline:  pré-processamento  ->  (balanceamento)  ->  classificador
Tudo dentro do pipeline é ajustado só nos dados de treino de cada fold.

Para adicionar um modelo: crie uma entrada em _CLASSIFICADORES e um configs/<nome>.yaml.
(Princípio Open/Closed do TrailKeeper: estende sem mexer no resto do código.)
"""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# nome na config -> (classe, aceita class_weight?)
_CLASSIFICADORES = {
    "dummy": (DummyClassifier, False),                      # baseline trivial (sempre a classe majoritária / prior)
    "logreg": (LogisticRegression, True),                   # Pessoa B
    "arvore": (DecisionTreeClassifier, True),               # Pessoa C (baseline das árvores)
    "svm": (SVC, True),                                     # Pessoa B
    "random_forest": (RandomForestClassifier, True),        # Pessoa C
    "gboost": (HistGradientBoostingClassifier, True),       # Pessoa C
    "mlp": (MLPClassifier, False),                          # Pessoa D (rede neural, Aulas 7–9)
    # extra opcional (visto na disciplina)
    "knn": (KNeighborsClassifier, False),
}

_PADRAO = {  # parâmetros fixos que não são tunados
    "logreg": {"max_iter": 2000},
    "svm": {"probability": True},           # precisamos de probabilidade p/ AUC e threshold
    "random_forest": {"n_jobs": -1},
    "mlp": {"max_iter": 500, "early_stopping": True, "n_iter_no_change": 20},  # para quando a validação interna (10%) não melhora
}


def criar_preprocessador(tipos: dict) -> ColumnTransformer:
    numerico = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("escalar", StandardScaler()),  # necessário p/ LogReg, SVM, KNN, MLP; inofensivo p/ árvores
    ])
    categorico = Pipeline([
        ("imputar", SimpleImputer(strategy="constant", fill_value="ausente")),
        # categorias com < 20 clientes viram "infrequent" (evita colunas quase vazias)
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numerico, tipos["numericas"]),
        ("cat", categorico, tipos["categoricas"]),
    ])


def criar_modelo(cfg: dict, tipos: dict) -> Pipeline:
    nome = cfg["modelo"]["nome"]
    if nome not in _CLASSIFICADORES:
        raise ValueError(f"Modelo '{nome}' não existe. Opções: {list(_CLASSIFICADORES)}")
    classe, aceita_peso = _CLASSIFICADORES[nome]

    params = {**_PADRAO.get(nome, {}), **(cfg["modelo"].get("params") or {})}
    if isinstance(params.get("hidden_layer_sizes"), str):  # "64-32" -> (64, 32) (o Optuna só sorteia texto)
        params["hidden_layer_sizes"] = tuple(int(n) for n in params["hidden_layer_sizes"].split("-"))
    if "random_state" in classe().get_params():
        params.setdefault("random_state", cfg["seed"])

    balanceamento = cfg.get("balanceamento", "nenhum")
    if balanceamento == "class_weight":
        if not aceita_peso:
            raise ValueError(f"{nome} não aceita class_weight; use smote ou undersampling")
        params["class_weight"] = "balanced"

    passos = [("prep", criar_preprocessador(tipos))]
    if balanceamento == "smote":
        passos.append(("balancear", SMOTE(random_state=cfg["seed"])))
    elif balanceamento == "undersampling":
        passos.append(("balancear", RandomUnderSampler(random_state=cfg["seed"])))
    elif balanceamento not in ("nenhum", "class_weight"):
        raise ValueError("balanceamento: nenhum | class_weight | smote | undersampling")

    passos.append(("clf", classe(**params)))
    return Pipeline(passos)
