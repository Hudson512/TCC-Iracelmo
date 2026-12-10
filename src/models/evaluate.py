"""Fase 4 — calibração, escolha do limiar e avaliação final.

Tudo o que é escolha (calibração, limiar) usa só o TREINO, através de
previsões fora-do-fold. O teste é usado uma única vez, em evaluate_on_test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (brier_score_loss, confusion_matrix, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.features.config import input_columns
from src.models.train import RANDOM_STATE, ModelSpec, binary_metrics, build_pipeline

CALIBRATION_METHODS = ("none", "sigmoid", "isotonic")


def make_model(spec: ModelSpec, feature_set: str, params: dict, calibration: str = "none"):
    """Pipeline final com hiperparâmetros fixos e, opcionalmente, calibração.

    A calibração (CalibratedClassifierCV) ajusta uma correcção das probabilidades
    com validação cruzada interna, por isso também só usa os dados de treino."""
    pipe = build_pipeline(spec, feature_set).set_params(**params)
    if calibration == "none":
        return pipe
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    return CalibratedClassifierCV(pipe, method=calibration, cv=cv)


def oof_proba(model, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Probabilidades fora-do-fold no treino (5-fold estratificado)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
    return cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]


def threshold_for_recall(y_true, proba, target_recall: float = 0.80) -> float:
    """Maior limiar que ainda garante recall >= target_recall.

    Usar o MAIOR limiar possível minimiza os falsos alarmes para essa meta de recall."""
    p, r, t = precision_recall_curve(y_true, proba)
    ok = np.where(r[:-1] >= target_recall)[0]
    if len(ok) == 0:
        raise ValueError("nenhum limiar atinge o recall pedido")
    return float(t[ok].max())


def confusion(y_true, proba, threshold) -> pd.DataFrame:
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return pd.DataFrame([[tp, fn], [fp, tn]],
                        index=["Real: abandonou", "Real: não abandonou"],
                        columns=["Previsto: risco", "Previsto: sem risco"])


def bootstrap_ci(y_true, proba, threshold, n_boot: int = 1000, seed: int = RANDOM_STATE,
                 alpha: float = 0.05) -> pd.DataFrame:
    """Intervalos de confiança de 95 % por bootstrap (reamostragem do teste)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        rows.append(binary_metrics(y_true[idx], proba[idx], threshold))
    b = pd.DataFrame(rows)
    point = pd.Series(binary_metrics(y_true, proba, threshold))
    return pd.DataFrame({"valor": point, "ic95_inf": b.quantile(alpha / 2),
                         "ic95_sup": b.quantile(1 - alpha / 2)})


def risk_bins(y_true, proba, edges=(0, .2, .4, .6, .8, 1.0001)) -> pd.DataFrame:
    """Quantos estudantes caem em cada faixa de probabilidade e quantos abandonaram de facto."""
    cat = pd.cut(proba, bins=list(edges), right=False,
                 labels=[f"{int(a*100)}–{min(int(b*100),100)} %" for a, b in zip(edges[:-1], edges[1:])])
    d = pd.DataFrame({"faixa": cat, "y": np.asarray(y_true)})
    g = d.groupby("faixa", observed=False)["y"].agg(["count", "sum"])
    g.columns = ["n_estudantes", "n_abandonaram"]
    g["% abandonaram"] = (g.n_abandonaram / g.n_estudantes.replace(0, np.nan) * 100).round(1)
    g["% dos estudantes"] = (g.n_estudantes / len(d) * 100).round(1)
    return g
