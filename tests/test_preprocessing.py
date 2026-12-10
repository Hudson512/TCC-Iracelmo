import numpy as np
import pandas as pd
import pytest

from src.data.load import DEFAULT_PATH, DataValidationError, load_dataset, validate
from src.data.split import make_split
from src.features.config import FEATURE_SETS, SECOND_SEM, input_columns, make_target
from src.features.preprocessing import FirstSemesterIndicators, build_preprocessor

needs_data = pytest.mark.skipif(not DEFAULT_PATH.exists(), reason="data/raw/data.csv em falta")


@pytest.fixture(scope="module")
def df():
    return load_dataset()


@needs_data
def test_dataset_valido(df):
    assert df.shape == (4424, 37)


def test_validacao_detecta_classe_desconhecida():
    bad = pd.DataFrame({"Target": ["Dropout", "Talvez"]})
    with pytest.raises(DataValidationError):
        validate(bad, strict_shape=False)


@pytest.mark.parametrize("fs", list(FEATURE_SETS))
def test_sem_atributos_do_2o_semestre(fs):
    assert not set(input_columns(fs)) & set(SECOND_SEM)
    assert "International" not in input_columns(fs)


def test_b_sem_financeiras_exclui_financeiras():
    cols = input_columns("B_sem_financeiras")
    assert not {"Debtor", "Tuition fees up to date", "Scholarship holder"} & set(cols)


def test_indicadores_1o_semestre():
    X = pd.DataFrame({
        "Curricular units 1st sem (enrolled)": [6, 0],
        "Curricular units 1st sem (approved)": [3, 0],
        "Curricular units 1st sem (grade)": [12.0, 0.0],
        "Curricular units 1st sem (evaluations)": [8, 0],
    })
    out = FirstSemesterIndicators().transform(X)
    assert out["1st sem approval rate"].tolist() == [0.5, 0.0]
    assert out["1st sem no grade"].tolist() == [0, 1]
    assert out["1st sem no evaluations"].tolist() == [0, 1]


def test_target_binario():
    y = pd.Series(["Dropout", "Enrolled", "Graduate"])
    assert make_target(y, "binary").tolist() == [1, 0, 0]
    assert make_target(y, "multiclass").tolist() == y.tolist()


@needs_data
def test_split_estratificado_e_disjunto(df):
    s = make_split(df)
    tr, te = df[s == "train"], df[s == "test"]
    assert len(te) == pytest.approx(0.2 * len(df), abs=1)
    assert not set(tr.index) & set(te.index)
    p_tr = tr["Target"].value_counts(normalize=True)
    p_te = te["Target"].value_counts(normalize=True)
    assert (p_tr - p_te).abs().max() < 0.01


@needs_data
@pytest.mark.parametrize("fs", list(FEATURE_SETS))
def test_preprocessador_ajusta_so_no_treino(df, fs):
    s = make_split(df)
    tr, te = df[s == "train"], df[s == "test"]
    pre = build_preprocessor(fs).fit(tr[input_columns(fs)])
    Xt = pre.transform(te[input_columns(fs)])
    assert not np.isnan(Xt).any()
    # média ~0 no treino (scaler ajustado no treino), não necessariamente no teste
    Xtr = pre.transform(tr[input_columns(fs)])
    names = pre.get_feature_names_out()
    num_idx = [i for i, n in enumerate(names) if n.startswith("num__")]
    assert np.allclose(Xtr[:, num_idx].mean(axis=0), 0, atol=1e-8)


@needs_data
def test_categoria_nunca_vista_nao_falha(df):
    s = make_split(df)
    tr = df[s == "train"]
    pre = build_preprocessor("B").fit(tr[input_columns("B")])
    novo = tr[input_columns("B")].head(1).copy()
    novo["Course"] = 999999
    assert pre.transform(novo).shape[0] == 1
