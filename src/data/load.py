"""Carregamento e validação do dataset UCI 697.

Fonte: Realinho et al. (2021), UCI Machine Learning Repository,
DOI 10.24432/C5MC89, licença CC BY 4.0.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET = "Target"
CLASSES = ("Dropout", "Enrolled", "Graduate")
EXPECTED_ROWS = 4424
EXPECTED_FEATURES = 36

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "data.csv"


class DataValidationError(ValueError):
    """Erro levantado quando o ficheiro não corresponde ao esperado."""


def load_raw(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Lê o CSV original (separador ';', UTF-8 com BOM) e limpa os nomes das colunas.

    O nome 'Daytime/evening attendance' vem com um TAB no fim no ficheiro original;
    o strip() remove-o.
    """
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


def validate(df: pd.DataFrame, strict_shape: bool = True) -> pd.DataFrame:
    """Verificações de integridade (RNF08). Devolve o próprio DataFrame se estiver tudo bem."""
    problems = []
    if TARGET not in df.columns:
        problems.append(f"coluna '{TARGET}' em falta")
    else:
        unknown = set(df[TARGET].unique()) - set(CLASSES)
        if unknown:
            problems.append(f"classes desconhecidas no target: {sorted(unknown)}")
    if strict_shape and df.shape != (EXPECTED_ROWS, EXPECTED_FEATURES + 1):
        problems.append(f"dimensões {df.shape}, esperado {(EXPECTED_ROWS, EXPECTED_FEATURES + 1)}")
    if df.isna().any().any():
        problems.append("existem valores em falta")
    if df.duplicated().any():
        problems.append("existem linhas duplicadas")
    for s in ("1st", "2nd"):
        a, e = f"Curricular units {s} sem (approved)", f"Curricular units {s} sem (enrolled)"
        g = f"Curricular units {s} sem (grade)"
        if a in df and e in df and (df[a] > df[e]).any():
            problems.append(f"{s} sem: aprovadas > inscritas")
        if g in df and ((df[g] < 0) | (df[g] > 20)).any():
            problems.append(f"{s} sem: notas fora de 0-20")
    if problems:
        raise DataValidationError("; ".join(problems))
    return df


def load_dataset(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Carrega e valida."""
    return validate(load_raw(path))
