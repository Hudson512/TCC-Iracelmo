import json

import numpy as np
import pytest

from src.data.load import DEFAULT_PATH, TARGET, load_dataset
from src.data.split import load_split, train_test
from src.inference.predict import ART, Predictor, main
from src.inference.schemas import InferenceInputError

needs = pytest.mark.skipif(not (ART / "model.joblib").exists(), reason="correr python -m src.models.export")


@pytest.fixture(scope="module")
def pred():
    return Predictor()


@pytest.fixture(scope="module")
def sample(pred):
    df = load_dataset(); _, te = train_test(df, load_split())
    rows = te[pred.schema["ordem"]].head(5).to_dict(orient="records")
    for i, r in enumerate(rows):
        r["id"] = f"E{i}"
    return rows, te.head(5)


@needs
def test_saida_tem_contrato(pred, sample):
    out = pred.predict(sample[0])
    assert set(out) == {"versao_modelo", "limiar", "aviso", "avisos_validacao", "resultados"}
    r = out["resultados"][0]
    assert r["id"] == "E0" and 0 <= r["risco"] <= 1
    assert r["sinalizado"] == (r["risco"] >= out["limiar"])
    assert "factores_aumentam_risco" in r and "factores_diminuem_risco" in r


@needs
def test_igual_ao_pipeline(pred, sample):
    out = pred.predict(sample[0], explain=False)
    direct = pred.model.predict_proba(sample[1][pred.schema["ordem"]])[:, 1]
    assert np.allclose([r["risco"] for r in out["resultados"]], direct.round(4))


@needs
def test_campo_em_falta(pred, sample):
    r = dict(sample[0][0]); del r["Admission grade"]
    with pytest.raises(InferenceInputError, match="Admission grade"):
        pred.predict([r])


@needs
@pytest.mark.parametrize("campo,valor,msg", [
    ("Debtor", 2, "0 ou 1"),
    ("Curricular units 1st sem (grade)", 25, "fora do intervalo"),
    ("Admission grade", "abc", "numérico"),
    ("Curricular units 1st sem (enrolled)", 2.5, "inteiro"),
])
def test_valores_invalidos(pred, sample, campo, valor, msg):
    r = dict(sample[0][0]); r[campo] = valor
    with pytest.raises(InferenceInputError, match=msg):
        pred.predict([r])


@needs
def test_aprovadas_maior_que_inscritas(pred, sample):
    r = dict(sample[0][0]); r["Curricular units 1st sem (enrolled)"] = 2; r["Curricular units 1st sem (approved)"] = 5
    with pytest.raises(InferenceInputError, match="aprovadas"):
        pred.predict([r])


@needs
def test_campos_desconhecidos(pred, sample):
    r = dict(sample[0][0]); r["Gender"] = 1
    out = pred.predict([r])
    assert any("Gender" in w for w in out["avisos_validacao"])
    with pytest.raises(InferenceInputError):
        pred.predict([r], strict=True)


@needs
def test_categoria_nova_avisa_mas_preve(pred, sample):
    r = dict(sample[0][0]); r["Course"] = 1234
    out = pred.predict([r])
    assert out["resultados"][0]["risco"] >= 0 and out["avisos_validacao"]


@needs
def test_varios_erros_reportados_juntos(pred, sample):
    r = dict(sample[0][0]); r["Debtor"] = 5; del r["GDP"]
    with pytest.raises(InferenceInputError) as e:
        pred.predict([r])
    assert len(e.value.errors) == 2


@needs
def test_cli_csv(tmp_path, pred, sample):
    import pandas as pd
    f = tmp_path / "in.csv"; pd.DataFrame(sample[0]).to_csv(f, sep=";", index=False)
    out = tmp_path / "out.json"
    assert main([str(f), "-o", str(out)]) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["resultados"]) == 5


@needs
def test_metadata_coerente():
    meta = json.loads((ART / "model_metadata.json").read_text(encoding="utf-8"))
    schema = json.loads((ART / "feature_schema.json").read_text(encoding="utf-8"))
    assert meta["atributos_entrada"] == schema["ordem"]
    assert "Gender" not in schema["ordem"]
    assert not any("2nd sem" in c for c in schema["ordem"])


TEMPLATE = ART.parent / "templates" / "lista_estudantes_template.xlsx"


@needs
@pytest.mark.skipif(not TEMPLATE.exists(), reason="template em falta")
def test_template_excel_e_aceite(pred, tmp_path):
    import openpyxl
    from src.inference.predict import read_table
    out = pred.predict(read_table(TEMPLATE))
    assert out["resultados"][0]["id"] == "EXEMPLO-apagar"
    # apagar a linha de exemplo e preencher a linha 3 deixa uma linha vazia no meio
    wb = openpyxl.load_workbook(TEMPLATE); ws = wb["Estudantes"]
    for c in range(1, ws.max_column + 1):
        ws.cell(3, c, ws.cell(2, c).value); ws.cell(2, c).value = None
    ws.cell(3, 1, "A1")
    f = tmp_path / "t.xlsx"; wb.save(f)
    out = pred.predict(read_table(f))
    assert [r["id"] for r in out["resultados"]] == ["A1"]
