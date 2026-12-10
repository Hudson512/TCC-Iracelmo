"""Fase 6 — treina e exporta o modelo final.

Uso: python -m src.models.export
Gera artifacts/model.joblib, artifacts/feature_schema.json e artifacts/model_metadata.json.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data.load import DEFAULT_PATH, TARGET, load_dataset
from src.data.split import load_split, train_test
from src.features.config import EXCLUDED, FEATURE_SETS, input_columns, make_target
from src.inference.schemas import build_schema
from src.models.evaluate import bootstrap_ci, confusion, make_model, oof_proba, threshold_for_recall
from src.models.explain import LinearExplainer
from src.models.train import model_specs

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
MODEL_VERSION = "1.0.0"
FEATURE_SET = "B_sem_demograficos"
CALIBRATION = "sigmoid"
PARAMS = {"clf__C": 1.0}
TARGET_RECALL = 0.80
DISCLAIMER = ("Previsão indicativa baseada em dados históricos de outra instituição. "
              "Deve ser interpretada por um responsável académico e não constitui uma decisão.")


def main(data_path: Path = DEFAULT_PATH) -> dict:
    ART.mkdir(exist_ok=True)
    df = load_dataset(data_path)
    train, test = train_test(df, load_split())
    y_tr, y_te = make_target(train[TARGET]), make_target(test[TARGET])
    cols = input_columns(FEATURE_SET)
    spec = next(s for s in model_specs() if s.name == "logreg")

    model = make_model(spec, FEATURE_SET, PARAMS, CALIBRATION)
    threshold = threshold_for_recall(y_tr, oof_proba(model, train[cols], y_tr), TARGET_RECALL)
    model.fit(train[cols], y_tr)
    explainer = LinearExplainer(model, train[cols])

    p_te = model.predict_proba(test[cols])[:, 1]
    ci = bootstrap_ci(y_te, p_te, threshold)
    cm = confusion(y_te, p_te, threshold)

    schema = build_schema(FEATURE_SETS[FEATURE_SET], train[cols])
    joblib.dump({"model": model, "explainer": explainer, "threshold": threshold,
                 "columns": cols, "version": MODEL_VERSION, "disclaimer": DISCLAIMER},
                ART / "model.joblib", compress=3)
    (ART / "feature_schema.json").write_text(json.dumps(schema, indent=2, ensure_ascii=False), encoding="utf-8")

    removed = {c: EXCLUDED.get(c, "atributo demográfico retirado por decisão de equidade (Fase 5)")
               for c in df.columns if c not in cols and c != TARGET}
    meta = {
        "versao_modelo": MODEL_VERSION,
        "data_treino": str(date.today()),
        "dataset": {"nome": "Predict Students' Dropout and Academic Success", "fonte": "UCI Machine Learning Repository",
                    "doi": "10.24432/C5MC89", "licenca": "CC BY 4.0",
                    "sha256_csv": hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
                    "n_treino": int(len(train)), "n_teste": int(len(test))},
        "target": {"tipo": "binário", "positivo": "1 = Dropout",
                   "negativo": "0 = Enrolled ou Graduate (não abandonou até ao fim da duração normal do curso)"},
        "cenario": "B: previsão no fim do 1.º semestre",
        "atributos_entrada": cols,
        "atributos_removidos": removed,
        "preprocessamento": ["indicadores do 1.º semestre (taxa de aprovação, sem nota, sem avaliações)",
                             "one-hot nas categóricas, categorias com < 10 estudantes no treino agrupadas",
                             "imputação (mediana / mais frequente)", "normalização das numéricas"],
        "modelo": "LogisticRegression(class_weight='balanced', C=1.0) + CalibratedClassifierCV(sigmoid, 5 folds)",
        "limiar_sinalizacao": round(threshold, 4),
        "regra_limiar": "maior limiar com recall de Dropout >= 80 % nas previsões fora-do-fold do treino",
        "metricas_teste": {k: {"valor": round(float(r.valor), 4), "ic95": [round(float(r.ic95_inf), 4), round(float(r.ic95_sup), 4)]}
                           for k, r in ci.iterrows()},
        "matriz_confusao_teste": {"TP": int(cm.iloc[0, 0]), "FN": int(cm.iloc[0, 1]),
                                  "FP": int(cm.iloc[1, 0]), "TN": int(cm.iloc[1, 1])},
        "versoes": {"python_sklearn": sklearn.__version__, "pandas": pd.__version__,
                    "numpy": np.__version__, "joblib": joblib.__version__},
        "limitacoes": [
            "Dados de uma única instituição portuguesa (2008-2019); reavaliar e recalibrar com dados da INSUTEC antes de uso real.",
            "Momento de registo de propinas/devedor/bolseiro não documentado: possível leakage.",
            "Sem validação temporal; a taxa de desemprego funciona como proxy do ano de entrada.",
            "Recall menor para mulheres, estudantes mais novos e bolseiros (ver docs/limitations-and-responsible-use.md).",
            "Factores explicativos são associações, não causas.",
        ],
        "aviso": DISCLAIMER,
    }
    (ART / "model_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


if __name__ == "__main__":
    m = main()
    print(json.dumps({k: m[k] for k in ("versao_modelo", "limiar_sinalizacao", "metricas_teste")}, indent=2, ensure_ascii=False))
