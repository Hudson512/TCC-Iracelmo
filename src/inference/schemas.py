"""Contrato de entrada do modelo e validação (RF02/RF03, RNF08).

O esquema é gravado em artifacts/feature_schema.json por src/models/export.py
e lido daqui na inferência.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

ID_FIELD = "id"

DESCRIPTIONS = {
    "Application mode": "Modo de candidatura (código da ficha UCI)",
    "Course": "Curso (código da ficha UCI)",
    "Previous qualification": "Habilitação anterior (código da ficha UCI)",
    "Daytime/evening attendance": "Regime: 1 = diurno, 0 = pós-laboral",
    "Displaced": "Deslocado da residência: 1 = sim, 0 = não",
    "Debtor": "Devedor: 1 = sim, 0 = não",
    "Tuition fees up to date": "Propinas em dia: 1 = sim, 0 = não",
    "Scholarship holder": "Bolseiro: 1 = sim, 0 = não",
    "Application order": "Ordem de preferência da candidatura (1 = 1.ª opção, 2 = 2.ª opção ... ; no treino quase sempre entre 1 e 6)",
    "Previous qualification (grade)": "Nota da habilitação anterior (0-200)",
    "Admission grade": "Nota de admissão (0-200)",
    "Unemployment rate": "Taxa de desemprego no ano de entrada (%)",
    "Inflation rate": "Taxa de inflação no ano de entrada (%)",
    "GDP": "Variação do PIB no ano de entrada (%)",
    "Curricular units 1st sem (credited)": "Unidades curriculares creditadas no 1.º semestre",
    "Curricular units 1st sem (enrolled)": "Unidades curriculares inscritas no 1.º semestre",
    "Curricular units 1st sem (evaluations)": "Avaliações realizadas no 1.º semestre",
    "Curricular units 1st sem (approved)": "Unidades curriculares aprovadas no 1.º semestre",
    "Curricular units 1st sem (grade)": "Nota média das unidades aprovadas no 1.º semestre (0-20; 0 = sem aprovações)",
    "Curricular units 1st sem (without evaluations)": "Unidades sem avaliação no 1.º semestre",
}

# Limites de validade (escala documentada, não apenas o observado no treino)
BOUNDS = {
    "Application order": (0, 9),
    "Previous qualification (grade)": (0, 200),
    "Admission grade": (0, 200),
    "Unemployment rate": (0, 100),
    "Inflation rate": (-50, 100),
    "GDP": (-50, 50),
    "Curricular units 1st sem (credited)": (0, 60),
    "Curricular units 1st sem (enrolled)": (0, 60),
    "Curricular units 1st sem (evaluations)": (0, 120),
    "Curricular units 1st sem (approved)": (0, 60),
    "Curricular units 1st sem (grade)": (0, 20),
    "Curricular units 1st sem (without evaluations)": (0, 60),
}
INTEGER_NUMERIC = {c for c in BOUNDS if c.startswith("Curricular") and "grade" not in c} | {"Application order"}


class InferenceInputError(ValueError):
    """Entrada inválida. `errors` tem uma lista de mensagens, uma por problema."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("Entrada inválida:\n- " + "\n- ".join(errors))


def build_schema(feature_set: dict, X_train: pd.DataFrame) -> dict:
    """Esquema gravado com o modelo. Categorias conhecidas = as vistas no treino."""
    fields = {}
    for c in feature_set["categorical"]:
        fields[c] = {"tipo": "categorico", "dtype": "int", "obrigatorio": True,
                     "categorias_conhecidas": sorted(int(v) for v in X_train[c].unique()),
                     "descricao": DESCRIPTIONS.get(c, "")}
    for c in feature_set["binary"]:
        fields[c] = {"tipo": "binario", "dtype": "int", "valores": [0, 1], "obrigatorio": True,
                     "descricao": DESCRIPTIONS.get(c, "")}
    for c in feature_set["numeric"]:
        lo, hi = BOUNDS[c]
        fields[c] = {"tipo": "numerico", "dtype": "int" if c in INTEGER_NUMERIC else "float",
                     "min": lo, "max": hi, "obrigatorio": True,
                     "intervalo_no_treino": [float(X_train[c].min()), float(X_train[c].max())],
                     "descricao": DESCRIPTIONS.get(c, "")}
    return {"versao_esquema": "1.0", "campo_identificador_opcional": ID_FIELD,
            "ordem": list(fields), "campos": fields,
            "regras": ["Curricular units 1st sem (approved) <= Curricular units 1st sem (enrolled)"]}


def load_schema(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and not (isinstance(v, float) and math.isnan(v))


def validate_records(records: list[dict], schema: dict, strict: bool = False):
    """Valida e converte. Devolve (DataFrame na ordem do esquema, ids, avisos).
    Levanta InferenceInputError com todos os problemas encontrados."""
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list) or not records:
        raise InferenceInputError(["a entrada deve ser uma lista não vazia de estudantes"])
    fields, order = schema["campos"], schema["ordem"]
    errors, warnings, rows, ids = [], [], [], []
    for i, rec in enumerate(records):
        who = f"estudante {i}" + (f" (id={rec.get(ID_FIELD)})" if isinstance(rec, dict) and ID_FIELD in rec else "")
        if not isinstance(rec, dict):
            errors.append(f"{who}: deve ser um objecto com campos"); continue
        unknown = sorted(set(rec) - set(order) - {ID_FIELD})
        if unknown:
            (errors if strict else warnings).append(f"{who}: campos desconhecidos {'rejeitados' if strict else 'ignorados'}: {unknown}")
        row = {}
        for c in order:
            spec = fields[c]
            if c not in rec or rec[c] is None or (isinstance(rec[c], str) and not rec[c].strip()):
                errors.append(f"{who}: campo obrigatório em falta: '{c}'"); continue
            v = rec[c]
            if isinstance(v, str):
                try:
                    v = float(v.replace(",", "."))
                except ValueError:
                    errors.append(f"{who}: '{c}' deve ser numérico, recebido {rec[c]!r}"); continue
            if not _is_number(v):
                errors.append(f"{who}: '{c}' deve ser numérico, recebido {rec[c]!r}"); continue
            if spec["dtype"] == "int":
                if float(v) != int(v):
                    errors.append(f"{who}: '{c}' deve ser inteiro, recebido {rec[c]!r}"); continue
                v = int(v)
            else:
                v = float(v)
            if spec["tipo"] == "binario" and v not in (0, 1):
                errors.append(f"{who}: '{c}' deve ser 0 ou 1, recebido {v}"); continue
            if spec["tipo"] == "numerico" and not (spec["min"] <= v <= spec["max"]):
                errors.append(f"{who}: '{c}' fora do intervalo [{spec['min']}, {spec['max']}]: {v}"); continue
            if spec["tipo"] == "categorico" and v not in spec["categorias_conhecidas"]:
                warnings.append(f"{who}: '{c}' = {v} não aparece nos dados de treino; tratado como categoria rara")
            row[c] = v
        a, e = "Curricular units 1st sem (approved)", "Curricular units 1st sem (enrolled)"
        if a in row and e in row and row[a] > row[e]:
            errors.append(f"{who}: unidades aprovadas ({row[a]}) maiores do que inscritas ({row[e]})")
        rows.append(row); ids.append(rec.get(ID_FIELD))
    if errors:
        raise InferenceInputError(errors)
    return pd.DataFrame(rows, columns=order), ids, warnings
