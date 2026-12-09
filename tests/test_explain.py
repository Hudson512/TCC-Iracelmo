import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.data.load import DEFAULT_PATH, TARGET, load_dataset
from src.data.split import make_split
from src.features.config import FIRST_SEM, input_columns, make_target
from src.models.evaluate import make_model
from src.models.explain import (FIRST_SEM_FACTOR, LinearExplainer, group_metrics,
                                grouped_permutation_importance)
from src.models.train import model_specs

needs_data = pytest.mark.skipif(not DEFAULT_PATH.exists(), reason="data/raw/data.csv em falta")


@pytest.fixture(scope="module")
def fitted():
    df = load_dataset(); s = make_split(df)
    tr, te = df[s == "train"], df[s == "test"]
    spec = next(m for m in model_specs() if m.name == "logreg")
    cols = input_columns("B")
    model = make_model(spec, "B", {"clf__C": 1.0}, "none").fit(tr[cols], make_target(tr[TARGET]))
    return model, tr[cols], te[cols], make_target(te[TARGET])


@needs_data
def test_contribuicoes_somam_ao_logit(fitted):
    """Propriedade exacta do modelo linear: soma das contribuições = logit(x) - logit médio."""
    model, Xtr, Xte, _ = fitted
    ex = LinearExplainer(model, Xtr)
    c = ex.contributions(Xte.head(20)).sum(axis=1).values
    dec = model.decision_function(Xte.head(20))
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    base = pre.transform(Xtr).mean(axis=0) @ clf.coef_[0] + clf.intercept_[0]
    assert np.allclose(c, dec - base)


@needs_data
def test_explicacao_tem_formato_esperado(fitted):
    model, Xtr, Xte, _ = fitted
    e = LinearExplainer(model, Xtr).explain(Xte.iloc[[0]], top=3)
    assert 0 <= e["risco"] <= 1
    assert len(e["aumentam_risco"]) <= 3 and len(e["diminuem_risco"]) <= 3
    nomes = [d["atributo"] for d in e["aumentam_risco"] + e["diminuem_risco"]]
    assert not set(nomes) & set(FIRST_SEM)  # agrupados num só factor


@needs_data
def test_permutacao_1o_semestre_e_o_mais_importante(fitted):
    model, _, Xte, yte = fitted
    groups = {FIRST_SEM_FACTOR: FIRST_SEM, "GDP": ["GDP"]}
    imp = grouped_permutation_importance(model, Xte, yte, groups, average_precision_score, n_repeats=3)
    assert imp.iloc[0]["factor"] == FIRST_SEM_FACTOR


def test_grupo_pequeno_nao_reportado():
    y = np.array([1, 0] * 10); p = np.full(20, 0.5)
    g = pd.Series(["a"] * 20)
    out = group_metrics(y, p, 0.4, g)
    assert out.loc[0, "nota"].startswith("amostra insuficiente")
