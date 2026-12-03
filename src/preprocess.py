"""Pré-processamento único, usado no treino, na avaliação e no dashboard."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CATEGORICAS, NUMERICAS, categorias_ordenadas


def preprocessador() -> ColumnTransformer:
    num = Pipeline([("imputar", SimpleImputer(strategy="median")), ("escalar", StandardScaler())])
    cat = Pipeline([("imputar", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(categories=categorias_ordenadas(),
                                             handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERICAS), ("cat", cat, CATEGORICAS)],
                             verbose_feature_names_out=False)


def nome_original(feature: str) -> str:
    """Mapeia a coluna one-hot ('finalidade_carro novo') de volta à variável original."""
    for c in sorted(CATEGORICAS, key=len, reverse=True):
        if feature.startswith(c + "_"):
            return c
    return feature
