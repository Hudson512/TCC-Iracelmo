"""Fase 6 — inferência.

Uso em Python:
    from src.inference.predict import Predictor
    p = Predictor()                      # carrega artifacts/
    p.predict([{...campos...}])          # lista de resultados

Uso na linha de comandos:
    python -m src.inference.predict estudantes.csv --output resultados.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.inference.schemas import InferenceInputError, load_schema, validate_records

ART = Path(__file__).resolve().parents[2] / "artifacts"


class Predictor:
    def __init__(self, artifacts_dir: str | Path = ART, top_factors: int = 3):
        artifacts_dir = Path(artifacts_dir)
        bundle = joblib.load(artifacts_dir / "model.joblib")
        self.model = bundle["model"]
        self.explainer = bundle["explainer"]
        self.threshold = float(bundle["threshold"])
        self.version = bundle["version"]
        self.disclaimer = bundle["disclaimer"]
        self.schema = load_schema(artifacts_dir / "feature_schema.json")
        self.top = top_factors
        if bundle["columns"] != self.schema["ordem"]:
            raise RuntimeError("model.joblib e feature_schema.json não correspondem")

    def predict(self, records, strict: bool = False, explain: bool = True) -> dict:
        """Valida, prevê e explica. Levanta InferenceInputError se a entrada for inválida.

        Devolve {"versao_modelo", "limiar", "aviso", "avisos_validacao", "resultados": [...]}."""
        if isinstance(records, pd.DataFrame):
            records = records.to_dict(orient="records")
        X, ids, warnings = validate_records(records, self.schema, strict=strict)
        proba = self.model.predict_proba(X)[:, 1]
        results = []
        for i, p in enumerate(proba):
            r = {"id": ids[i], "risco": round(float(p), 4), "risco_percentagem": round(float(p) * 100, 1),
                 "sinalizado": bool(p >= self.threshold)}
            if explain:
                e = self.explainer.explain(X.iloc[[i]], top=self.top)
                r["factores_aumentam_risco"] = e["aumentam_risco"]
                r["factores_diminuem_risco"] = e["diminuem_risco"]
            results.append(r)
        return {"versao_modelo": self.version, "limiar": round(self.threshold, 4),
                "aviso": self.disclaimer, "avisos_validacao": warnings, "resultados": results}


def read_table(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all")  # linhas totalmente vazias (ex.: linha de exemplo apagada)
    df = df.astype(object).where(df.notna(), None)
    return df.to_dict(orient="records")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Prever o risco de abandono a partir de um CSV/Excel.")
    ap.add_argument("input"); ap.add_argument("--output", "-o")
    ap.add_argument("--strict", action="store_true", help="rejeitar campos desconhecidos")
    a = ap.parse_args(argv)
    try:
        out = Predictor().predict(read_table(a.input), strict=a.strict)
    except InferenceInputError as e:
        print(str(e), file=sys.stderr)
        return 2
    text = json.dumps(out, indent=2, ensure_ascii=False, default=str)
    if a.output:
        Path(a.output).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
