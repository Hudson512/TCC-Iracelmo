"""Fase 5 — explicabilidade e equidade.

LinearExplainer: contribuição exacta de cada atributo original para a previsão
de uma Regressão Logística (dentro ou fora de CalibratedClassifierCV).
contribuição_j = coef_j * (x_j - média_treino_j), em log-odds, somada sobre as
colunas one-hot de cada atributo original. É o valor SHAP de um modelo linear
com atributos independentes, calculado sem a biblioteca shap.
As contribuições explicam o score do modelo antes da calibração; como a
calibração sigmoid é monótona, a direcção (aumenta/diminui o risco) mantém-se.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss

from src.features.config import ENGINEERED_FIRST_SEM, FIRST_SEM

# Os atributos do 1.º semestre são muito correlacionados entre si (aprovadas, nota,
# "sem nota", taxa de aprovação...). Explicados um a um, os pesos compensam-se e
# podem aparecer com sinais contraditórios. Por isso são somados num só factor.
FIRST_SEM_FACTOR = "Desempenho no 1.º semestre"
DEFAULT_GROUPS = {c: FIRST_SEM_FACTOR for c in FIRST_SEM + ENGINEERED_FIRST_SEM}


def _pipelines(model):
    if isinstance(model, CalibratedClassifierCV):
        return [cc.estimator for cc in model.calibrated_classifiers_]
    return [model]


def _original_name(name: str, raw_cols: list[str]) -> str:
    kind, rest = name.split("__", 1)
    if kind != "cat":
        return rest
    matches = [c for c in raw_cols if rest.startswith(c + "_")]
    return max(matches, key=len) if matches else rest


class LinearExplainer:
    def __init__(self, model, X_background: pd.DataFrame, groups: dict | None = None):
        self.model = model
        gmap = DEFAULT_GROUPS if groups is None else groups
        self.raw_cols = list(X_background.columns)
        self.parts = []
        for pipe in _pipelines(model):
            pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
            names = pre.get_feature_names_out()
            self.parts.append({
                "pre": pre, "coef": clf.coef_[0],
                "mean": pre.transform(X_background).mean(axis=0),
                "groups": [gmap.get(o, o) for o in
                           (_original_name(n, self.raw_cols + ENGINEERED_FIRST_SEM) for n in names)],
            })

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """Uma linha por estudante, uma coluna por atributo original (log-odds)."""
        out = []
        for part in self.parts:
            c = (part["pre"].transform(X) - part["mean"]) * part["coef"]
            out.append(pd.DataFrame(c, index=X.index, columns=part["groups"]).T.groupby(level=0).sum().T)
        return sum(out) / len(out)

    def explain(self, row: pd.DataFrame, top: int = 5) -> dict:
        """Explicação de um estudante: risco e principais factores (para a aplicação)."""
        if len(row) != 1:
            raise ValueError("passar exactamente um estudante")
        c = self.contributions(row).iloc[0].sort_values()
        risk = float(self.model.predict_proba(row)[0, 1])
        def valor(k):
            if k == FIRST_SEM_FACTOR and "Curricular units 1st sem (approved)" in row:
                r = row.iloc[0]
                return (f"{int(r['Curricular units 1st sem (approved)'])} aprovadas de "
                        f"{int(r['Curricular units 1st sem (enrolled)'])} inscritas; "
                        f"nota média {float(r['Curricular units 1st sem (grade)']):.1f}")
            return row[k].iloc[0].item() if k in row else None
        fmt = lambda s: [{"atributo": k, "contribuicao": round(float(v), 3), "valor": valor(k)}
                         for k, v in s.items()]
        return {"risco": round(risk, 4),
                "aumentam_risco": fmt(c[c > 0].sort_values(ascending=False).head(top)),
                "diminuem_risco": fmt(c[c < 0].head(top))}


def group_metrics(y, proba, threshold, groups: pd.Series, min_n: int = 30, min_pos: int = 10,
                  n_boot: int = 500, seed: int = 42) -> pd.DataFrame:
    """Métricas por subgrupo, com IC 95 % (bootstrap) para o recall.
    Grupos com menos de min_n estudantes ou min_pos Dropouts não são reportados."""
    y, proba = np.asarray(y), np.asarray(proba)
    pred = proba >= threshold
    rng = np.random.default_rng(seed)
    rows = []
    for g in pd.unique(groups):
        m = np.asarray(groups == g)
        yy, pp, pr = y[m], proba[m], pred[m]
        row = {"grupo": g, "n": int(m.sum()), "n_dropout": int(yy.sum())}
        if row["n"] < min_n or row["n_dropout"] < min_pos or (len(yy) - yy.sum()) < min_pos:
            row["nota"] = "amostra insuficiente: não reportado"
            rows.append(row); continue
        pos = np.where(yy == 1)[0]
        boots = [pr[rng.choice(pos, len(pos))].mean() for _ in range(n_boot)]
        row.update({
            "% dropout real": round(yy.mean() * 100, 1),
            "% risco médio previsto": round(pp.mean() * 100, 1),
            "% sinalizados": round(pr.mean() * 100, 1),
            "recall": round(pr[yy == 1].mean(), 3),
            "recall_ic95": f"{np.quantile(boots, .025):.2f}–{np.quantile(boots, .975):.2f}",
            "taxa_falsos_alarmes": round(pr[yy == 0].mean(), 3),
            "precision": round(yy[pr].mean(), 3) if pr.any() else np.nan,
            "brier": round(brier_score_loss(yy, pp), 3),
            "nota": "",
        })
        rows.append(row)
    return pd.DataFrame(rows)


def grouped_permutation_importance(model, X: pd.DataFrame, y, groups: dict[str, list[str]],
                                   scorer, n_repeats: int = 10, seed: int = 42) -> pd.DataFrame:
    """Importância por permutação, baralhando em conjunto as colunas de cada grupo.

    Para atributos correlacionados (ex.: os do 1.º semestre), baralhar só um
    subestima a importância, porque os outros continuam a ter a mesma informação."""
    rng = np.random.default_rng(seed)
    base = scorer(y, model.predict_proba(X)[:, 1])
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].values[perm]
            drops.append(base - scorer(y, model.predict_proba(Xp)[:, 1]))
        rows.append({"factor": name, "queda_media": np.mean(drops), "queda_std": np.std(drops)})
    return pd.DataFrame(rows).sort_values("queda_media", ascending=False).reset_index(drop=True)
