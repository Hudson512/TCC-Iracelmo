"""Pipeline de pré-processamento (scikit-learn).

Tudo o que "aprende" com os dados (categorias raras, médias, desvios-padrão)
está dentro do Pipeline, por isso só é ajustado com os dados de treino
e é aplicado igual na inferência.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.config import ENGINEERED_FIRST_SEM, FEATURE_SETS

MIN_CATEGORY_FREQ = 10  # categorias com menos de 10 estudantes no treino -> "infrequent"


class FirstSemesterIndicators(BaseEstimator, TransformerMixin):
    """Acrescenta indicadores académicos do 1.º semestre (RF05).

    - taxa de aprovação = aprovadas / inscritas (0 quando não há inscrições);
    - sem nota: nota = 0 significa 'sem nota' (nenhuma unidade aprovada), não 'nota zero';
    - sem avaliações: não fez nenhuma avaliação no 1.º semestre.
    Não aprende nada com os dados (não há risco de leakage).
    """

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        enr = X["Curricular units 1st sem (enrolled)"]
        appr = X["Curricular units 1st sem (approved)"]
        X[ENGINEERED_FIRST_SEM[0]] = np.where(enr > 0, appr / enr.where(enr > 0, 1), 0.0)
        X[ENGINEERED_FIRST_SEM[1]] = (X["Curricular units 1st sem (grade)"] == 0).astype(int)
        X[ENGINEERED_FIRST_SEM[2]] = (X["Curricular units 1st sem (evaluations)"] == 0).astype(int)
        return X

    def get_feature_names_out(self, input_features=None):
        base = self.feature_names_in_ if input_features is None else input_features
        return np.asarray(list(base) + ENGINEERED_FIRST_SEM, dtype=object)


def build_preprocessor(feature_set: str = "B", scale: bool = True) -> Pipeline:
    """Constrói o pré-processamento para um conjunto de atributos.

    scale=True normaliza as numéricas (necessário p.ex. para Regressão Logística;
    indiferente para árvores).
    """
    fs = FEATURE_SETS[feature_set]
    numeric = list(fs["numeric"]) + (ENGINEERED_FIRST_SEM if fs["first_sem"] else [])

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))

    columns = ColumnTransformer(
        transformers=[
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                         min_frequency=MIN_CATEGORY_FREQ,
                                         sparse_output=False)),
            ]), fs["categorical"]),
            ("bin", SimpleImputer(strategy="most_frequent"), fs["binary"]),
            ("num", Pipeline(num_steps), numeric),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    steps = []
    if fs["first_sem"]:
        steps.append(("indicators", FirstSemesterIndicators()))
    steps.append(("columns", columns))
    return Pipeline(steps)
