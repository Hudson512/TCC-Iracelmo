"""Testes da API de inferência (api/main.py)."""
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402

client = TestClient(app)

ESTUDANTE = {
    "id": "reg-0001",
    "Application mode": 1, "Course": 9130, "Previous qualification": 1,
    "Daytime/evening attendance": 1, "Displaced": 1, "Debtor": 0,
    "Tuition fees up to date": 1, "Scholarship holder": 0, "Application order": 1,
    "Previous qualification (grade)": 137.0, "Admission grade": 136.3,
    "Unemployment rate": 10.8, "Inflation rate": 1.4, "GDP": 1.74,
    "Curricular units 1st sem (credited)": 0, "Curricular units 1st sem (enrolled)": 5,
    "Curricular units 1st sem (evaluations)": 8, "Curricular units 1st sem (approved)": 4,
    "Curricular units 1st sem (grade)": 12.5, "Curricular units 1st sem (without evaluations)": 1,
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["versao_modelo"] == "1.0.0"


def test_schema_tem_20_campos():
    r = client.get("/schema")
    assert r.status_code == 200 and len(r.json()["ordem"]) == 20


def test_model_metadata():
    r = client.get("/model")
    assert r.status_code == 200 and r.json()["limiar_sinalizacao"] == pytest.approx(0.3112, abs=1e-4)


def test_predict_devolve_contrato():
    r = client.post("/predict", json={"estudantes": [ESTUDANTE]})
    assert r.status_code == 200
    body = r.json()
    res = body["resultados"][0]
    assert res["id"] == "reg-0001"
    assert 0 <= res["risco"] <= 1
    assert res["sinalizado"] == (res["risco"] >= body["limiar"])
    assert len(res["factores_aumentam_risco"]) <= 3 and len(res["factores_diminuem_risco"]) <= 3
    assert body["aviso"]


def test_predict_entrada_invalida_422_com_todos_os_erros():
    mau = {**ESTUDANTE, "Debtor": 2, "Curricular units 1st sem (approved)": 9}
    r = client.post("/predict", json={"estudantes": [mau]})
    assert r.status_code == 422
    erros = r.json()["detail"]["erros"]
    assert any("Debtor" in e for e in erros) and any("aprovadas" in e for e in erros)


def test_predict_lista_vazia():
    assert client.post("/predict", json={"estudantes": []}).status_code == 422


def test_cors_frontend_local():
    r = client.options("/predict", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"
