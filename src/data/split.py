"""Divisão treino/teste.

Não há coluna de ano/coorte no dataset, por isso não é possível um split temporal.
Usamos um split aleatório estratificado pelas 3 classes originais, para que as
proporções de Dropout/Enrolled/Graduate sejam iguais em treino e teste e para que
o mesmo split sirva às formulações binária e multiclasse.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.load import TARGET

TEST_SIZE = 0.20
RANDOM_STATE = 42
SPLIT_FILE = Path(__file__).resolve().parents[2] / "data" / "splits" / "split_indices.csv"


def make_split(df: pd.DataFrame, test_size: float = TEST_SIZE,
               random_state: int = RANDOM_STATE) -> pd.Series:
    """Devolve uma Series com 'train'/'test' indexada pelo índice original do CSV."""
    train_idx, test_idx = train_test_split(df.index, test_size=test_size,
                                           stratify=df[TARGET], random_state=random_state)
    s = pd.Series("train", index=df.index, name="split")
    s.loc[test_idx] = "test"
    return s


def save_split(split: pd.Series, path: Path = SPLIT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    split.rename_axis("row").to_csv(path)


def load_split(path: Path = SPLIT_FILE) -> pd.Series:
    return pd.read_csv(path, index_col="row")["split"]


def train_test(df: pd.DataFrame, split: pd.Series):
    """Devolve (train_df, test_df)."""
    return df.loc[split == "train"], df.loc[split == "test"]
