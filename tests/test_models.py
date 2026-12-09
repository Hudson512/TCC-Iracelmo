import numpy as np
import pandas as pd
import pytest

from src.data.load import DEFAULT_PATH, TARGET, load_dataset
from src.data.split import make_split
from src.features.config import make_target
from src.models.train import binary_metrics, model_specs, nested_cv, precision_at_recall

needs_data = pytest.mark.skipif(not DEFAULT_PATH.exists(), reason="data/raw/data.csv em falta")


def test_precision_at_recall_perfeito():
    y = np.array([0, 0, 1, 1]); p = np.array([0.1, 0.2, 0.8, 0.9])
    assert precision_at_recall(y, p, 0.8) == 1.0


def test_metricas_dummy_constante():
    y = np.array([0, 0, 0, 1]); p = np.full(4, 0.25)
    m = binary_metrics(y, p)
    assert m["recall_dropout"] == 0 and m["roc_auc"] == 0.5


def test_modelos_definidos():
    names = [s.name for s in model_specs()]
    assert names == ["dummy", "logreg", "tree", "rf", "hgb"]


@needs_data
def test_nested_cv_logreg_rapido():
    df = load_dataset()
    tr = df[make_split(df) == "train"].sample(600, random_state=0)
    spec = next(s for s in model_specs() if s.name == "logreg")
    spec.param_grid = {"clf__C": [1.0]}
    r = nested_cv(spec, "B", tr, make_target(tr[TARGET], "binary"))
    assert len(r["folds"]) == 5
    assert r["oof"].notna().all()
    assert r["folds"]["pr_auc"].mean() > 0.5  # melhor do que o acaso (~0,32)
