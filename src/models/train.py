"""Fase 3 — treino e comparação de modelos com validação cruzada aninhada.

Protocolo (igual para todos os modelos):
- só o conjunto de TREINO (data/splits/split_indices.csv); o teste não é tocado;
- ciclo externo: 5-fold estratificado -> estimativa do desempenho;
- ciclo interno: GridSearchCV 3-fold dentro de cada fold externo -> escolha de hiperparâmetros;
- o pré-processamento faz parte do Pipeline, por isso é reajustado em cada fold.
Assim a estimativa de desempenho não é inflacionada pela escolha dos hiperparâmetros.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.features.config import input_columns
from src.features.preprocessing import build_preprocessor

RANDOM_STATE = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3
TARGET_RECALL = 0.80  # usado para "precision quando o recall de Dropout é 80 %"


@dataclass
class ModelSpec:
    name: str
    label_pt: str
    estimator: object
    param_grid: dict = field(default_factory=dict)
    scale: bool = True        # normalizar numéricas (só importa para modelos lineares)
    interpretable: bool = False


def model_specs() -> list[ModelSpec]:
    rs = RANDOM_STATE
    return [
        ModelSpec("dummy", "Baseline (Dummy)", DummyClassifier(strategy="prior")),
        ModelSpec("logreg", "Regressão Logística",
                  LogisticRegression(class_weight="balanced", max_iter=5000),
                  {"clf__C": [0.01, 0.1, 1.0, 10.0]}, interpretable=True),
        ModelSpec("tree", "Árvore de Decisão",
                  DecisionTreeClassifier(class_weight="balanced", random_state=rs),
                  {"clf__max_depth": [3, 4, 5, 6, 8], "clf__min_samples_leaf": [10, 30]},
                  scale=False, interpretable=True),
        ModelSpec("rf", "Random Forest",
                  RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                         random_state=rs, n_jobs=-1),
                  {"clf__max_depth": [None, 10], "clf__min_samples_leaf": [1, 5]}, scale=False),
        ModelSpec("hgb", "HistGradientBoosting",
                  HistGradientBoostingClassifier(class_weight="balanced", max_iter=200,
                                                 random_state=rs),
                  {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, None]}, scale=False),
    ]


def build_pipeline(spec: ModelSpec, feature_set: str) -> Pipeline:
    return Pipeline([("pre", build_preprocessor(feature_set, scale=spec.scale)),
                     ("clf", clone(spec.estimator))])


def precision_at_recall(y_true, proba, target=TARGET_RECALL) -> float:
    """Melhor precision possível mantendo recall >= target (escolhendo o limiar)."""
    p, r, _ = precision_recall_curve(y_true, proba)
    ok = r >= target
    return float(p[ok].max()) if ok.any() else 0.0


def binary_metrics(y_true, proba, threshold=0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "recall_dropout": recall_score(y_true, pred, zero_division=0),
        "precision_dropout": precision_score(y_true, pred, zero_division=0),
        "f1_dropout": f1_score(y_true, pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "brier": brier_score_loss(y_true, proba),
        f"precision_at_recall{int(TARGET_RECALL*100)}": precision_at_recall(y_true, proba),
    }


def multiclass_metrics(y_true, pred, classes) -> dict:
    out = {"f1_macro": f1_score(y_true, pred, average="macro"),
           "f1_weighted": f1_score(y_true, pred, average="weighted"),
           "balanced_accuracy": balanced_accuracy_score(y_true, pred)}
    for c, v in zip(classes, f1_score(y_true, pred, average=None, labels=classes)):
        out[f"f1_{c}"] = v
    out["recall_Dropout"] = recall_score(y_true, pred, labels=["Dropout"], average="macro", zero_division=0)
    return out


def nested_cv(spec: ModelSpec, feature_set: str, X: pd.DataFrame, y: pd.Series,
              task: str = "binary") -> dict:
    """Corre a validação cruzada aninhada para um modelo/conjunto.

    Devolve métricas por fold, hiperparâmetros escolhidos em cada fold e as
    previsões fora-do-fold (out-of-fold) para gráficos.
    """
    X = X[input_columns(feature_set)]
    outer = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    inner = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = "average_precision" if task == "binary" else "f1_macro"
    classes = sorted(y.unique())
    folds, params = [], []
    oof = pd.Series(np.nan, index=X.index, dtype=float if task == "binary" else object)
    t0 = time.time()
    for k, (tr, va) in enumerate(outer.split(X, y)):
        pipe = build_pipeline(spec, feature_set)
        if spec.param_grid:
            est = GridSearchCV(pipe, spec.param_grid, scoring=scoring, cv=inner, n_jobs=-1)
            est.fit(X.iloc[tr], y.iloc[tr])
            params.append(est.best_params_)
        else:
            est = pipe.fit(X.iloc[tr], y.iloc[tr])
            params.append({})
        if task == "binary":
            proba = est.predict_proba(X.iloc[va])[:, 1]
            oof.iloc[va] = proba
            m = binary_metrics(y.iloc[va], proba)
        else:
            pred = est.predict(X.iloc[va])
            oof.iloc[va] = pred
            m = multiclass_metrics(y.iloc[va], pred, classes)
        folds.append({"fold": k, **m})
    return {"model": spec.name, "label": spec.label_pt, "feature_set": feature_set, "task": task,
            "folds": pd.DataFrame(folds), "params": params, "oof": oof,
            "seconds": round(time.time() - t0, 1)}


def summarize(results: list[dict]) -> pd.DataFrame:
    """Tabela com média e desvio-padrão de cada métrica (uma linha por modelo/conjunto)."""
    rows = []
    for r in results:
        f = r["folds"].drop(columns="fold")
        row = {"task": r["task"], "feature_set": r["feature_set"], "model": r["model"],
               "label": r["label"], "seconds": r["seconds"]}
        for c in f.columns:
            row[f"{c}_mean"] = round(f[c].mean(), 4)
            row[f"{c}_std"] = round(f[c].std(), 4)
        row["params_por_fold"] = "; ".join(str(p) for p in r["params"])
        rows.append(row)
    return pd.DataFrame(rows)


def fit_final(spec: ModelSpec, feature_set: str, X: pd.DataFrame, y: pd.Series,
              task: str = "binary"):
    """Ajusta o modelo escolhido em TODO o treino (hiperparâmetros por GridSearch 5-fold).
    Este é o modelo candidato que segue para a avaliação final (Fase 4)."""
    X = X[input_columns(feature_set)]
    pipe = build_pipeline(spec, feature_set)
    if not spec.param_grid:
        return pipe.fit(X, y), {}
    cv = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(pipe, spec.param_grid, cv=cv, n_jobs=-1,
                      scoring="average_precision" if task == "binary" else "f1_macro")
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_
