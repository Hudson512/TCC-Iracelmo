"""API de inferência do modelo de risco de abandono (Etapa 4 do frontend).

Expõe o `Predictor` (src/inference/predict.py) por HTTP para a aplicação web:

    GET  /health   estado do serviço e versão do modelo
    GET  /model    metadados do modelo (artifacts/model_metadata.json)
    GET  /schema   os 20 campos de entrada (artifacts/feature_schema.json)
    POST /predict  {"estudantes": [ {...20 campos..., "id": "reg-0001"} ]}

Executar localmente:   uvicorn api.main:app --reload --port 8000
Executar com Docker:   docker compose up --build   (ver README / docs/api.md)
"""
from __future__ import annotations

import json
import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.inference.predict import ART, Predictor
from src.inference.schemas import InferenceInputError

MAX_STUDENTS = int(os.getenv("MAX_STUDENTS", "5000"))
# Origens autorizadas (frontend). Separadas por vírgulas. Por omissão, o Next.js em desenvolvimento.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]

app = FastAPI(
    title="Risco de abandono académico — API de inferência",
    version="1.0.0",
    description="Previsão indicativa do risco de abandono no fim do 1.º semestre. Não constitui uma decisão.",
)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

predictor = Predictor()  # carregado uma vez, no arranque
metadata = json.loads((ART / "model_metadata.json").read_text(encoding="utf-8"))


class PredictRequest(BaseModel):
    estudantes: list[dict[str, Any]] = Field(..., description="Um objecto por estudante, com os 20 campos e um 'id' opcional (sem dados pessoais).")
    strict: bool = Field(False, description="Rejeitar campos desconhecidos em vez de os ignorar.")


@app.get("/health")
def health() -> dict:
    return {"estado": "ok", "versao_modelo": predictor.version, "limiar": round(predictor.threshold, 4)}


@app.get("/model")
def model() -> dict:
    return metadata


@app.get("/schema")
def schema() -> dict:
    return predictor.schema


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    if not req.estudantes:
        raise HTTPException(status_code=422, detail={"erros": ["a lista de estudantes está vazia"]})
    if len(req.estudantes) > MAX_STUDENTS:
        raise HTTPException(status_code=413, detail={"erros": [f"no máximo {MAX_STUDENTS} estudantes por pedido"]})
    try:
        return predictor.predict(req.estudantes, strict=req.strict)
    except InferenceInputError as e:
        raise HTTPException(status_code=422, detail={"erros": e.errors}) from e
