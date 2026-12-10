"""Definição dos atributos por cenário de previsão e das formulações do target.

Cenário escolhido (2026-12-08): B — previsão no fim do 1.º semestre.
Só entram atributos conhecidos nesse momento. Ver docs/data-preparation.md.
"""
from __future__ import annotations

import pandas as pd

from src.data.load import TARGET

# --- Atributos de admissão/matrícula (cenário A) ---------------------------
# Códigos sem ordem natural -> one-hot encoding
CATEGORICAL = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]
# Variáveis 0/1: já estão prontas a usar
BINARY_ADMISSION = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Gender",
]
NUMERIC_ADMISSION = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]
# Situação financeira: data de medição não documentada -> possível leakage.
# Treinamos o cenário B com e sem estas variáveis.
FINANCIAL = ["Debtor", "Tuition fees up to date", "Scholarship holder"]

# --- 1.º semestre (entra no cenário B) --------------------------------------
FIRST_SEM = [
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
]
# Indicadores calculados no pipeline (src/features/preprocessing.py)
ENGINEERED_FIRST_SEM = ["1st sem approval rate", "1st sem no grade", "1st sem no evaluations"]

# --- Excluídos ----------------------------------------------------------------
SECOND_SEM = [
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
]
EXCLUDED = {
    **{c: "2.º semestre: não disponível no momento da previsão (leakage)" for c in SECOND_SEM},
    "International": "redundante com Nacionality (correlação de Spearman = 1,0)",
}

SENSITIVE = ["Gender", "Age at enrollment", "Marital status", "Nacionality",
             "Displaced", "Educational special needs",
             "Mother's qualification", "Father's qualification",
             "Mother's occupation", "Father's occupation", "Debtor", "Scholarship holder"]

FEATURE_SETS = {
    # Cenário B completo
    "B": {"categorical": CATEGORICAL, "binary": BINARY_ADMISSION + FINANCIAL,
          "numeric": NUMERIC_ADMISSION + FIRST_SEM, "first_sem": True},
    # Cenário B sem as variáveis financeiras de data incerta
    "B_sem_financeiras": {"categorical": CATEGORICAL, "binary": BINARY_ADMISSION,
                          "numeric": NUMERIC_ADMISSION + FIRST_SEM, "first_sem": True},
    # Cenário B sem atributos demográficos (Fase 5, análise de equidade)
    "B_sem_demograficos": {"categorical": ["Application mode", "Course", "Previous qualification"],
                           "binary": ["Daytime/evening attendance", "Displaced"] + FINANCIAL,
                           "numeric": [c for c in NUMERIC_ADMISSION if c != "Age at enrollment"] + FIRST_SEM,
                           "first_sem": True},
    # Cenário A (só admissão), apenas para comparação
    "A": {"categorical": CATEGORICAL, "binary": BINARY_ADMISSION + FINANCIAL,
          "numeric": NUMERIC_ADMISSION, "first_sem": False},
}


DEMOGRAPHIC = ["Gender", "Age at enrollment", "Marital status", "Nacionality",
               "Educational special needs", "Mother's qualification", "Father's qualification",
               "Mother's occupation", "Father's occupation"]


def input_columns(feature_set: str) -> list[str]:
    """Colunas brutas que o modelo recebe (o contrato de entrada)."""
    fs = FEATURE_SETS[feature_set]
    return fs["categorical"] + fs["binary"] + fs["numeric"]


# --- Target -------------------------------------------------------------------
TARGETS = ("binary", "multiclass")


def make_target(y: pd.Series, kind: str = "binary") -> pd.Series:
    """binary: 1 = Dropout, 0 = Enrolled ou Graduate (não abandonou até ao fim da duração normal).
    multiclass: mantém as 3 classes originais."""
    if kind == "binary":
        return (y == "Dropout").astype(int).rename("dropout")
    if kind == "multiclass":
        return y.rename(TARGET)
    raise ValueError(f"target desconhecido: {kind}")
