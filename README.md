# TCC — Previsão do risco de abandono académico (componente de ML)

Protótipo académico (INSUTEC, Eng. Informática e Sistemas de Informação) para apoiar responsáveis académicos na identificação de estudantes em risco de abandono. As previsões são **indicativas** e não substituem a decisão humana.

## Dataset

*Predict Students' Dropout and Academic Success* — Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). UCI Machine Learning Repository. DOI: [10.24432/C5MC89](https://doi.org/10.24432/C5MC89). Licença **CC BY 4.0**.

Os dados não são versionados. Para reproduzir:

1. Descarregar o ZIP em https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
2. Extrair `data.csv` para `data/raw/data.csv`
3. SHA-256 da versão usada: `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`

## Cenário de previsão

**Cenário B — após o 1.º semestre** (decidido em 2026-12-08): só atributos de admissão/matrícula e do 1.º semestre. Os atributos do 2.º semestre ficam excluídos (data leakage).

## Estrutura

```text
notebooks/01_eda.ipynb              # Fase 1: análise exploratória
notebooks/02_data_preparation.ipynb # Fase 2: preparação dos dados
notebooks/03_model_training.ipynb   # Fase 3: treino e comparação de modelos
notebooks/04_model_evaluation.ipynb # Fase 4: avaliação final no teste
notebooks/05_explainability_fairness.ipynb # Fase 5: explicabilidade e equidade
src/models/export.py                # Fase 6: treina e exporta o modelo final
src/inference/                      # validação da entrada e previsão (Predictor)
artifacts/                          # model.joblib, feature_schema.json, model_metadata.json
templates/lista_estudantes_template.xlsx # modelo do ficheiro Excel com a lista de estudantes
src/models/                         # validação cruzada aninhada e métricas
src/data/                           # carregamento, validação e split treino/teste
src/features/                       # atributos por cenário e pipeline de pré-processamento
tests/                              # testes (pytest)
data/splits/split_indices.csv       # divisão treino/teste fixa (índices das linhas)
docs/data-audit.md                  # conclusões da EDA
docs/data-preparation.md            # Fase 2 explicada
docs/fase3-explicacao.md            # plano da Fase 3 explicado
docs/model-selection.md             # resultados da Fase 3 e modelo candidato
docs/fase4-explicacao.md            # plano da Fase 4 explicado
docs/model-evaluation.md            # resultados da Fase 4
reports/final_metrics.json          # métricas finais no teste
docs/fase5-explicacao.md            # plano da Fase 5 explicado
docs/limitations-and-responsible-use.md # Fase 5: factores, equidade, limitações e uso responsável
docs/fase6-explicacao.md            # plano da Fase 6 explicado
docs/integration-contract.md        # contrato de integração com a aplicação web
api/main.py                         # API FastAPI de inferência (ver docs/api.md)
Dockerfile, docker-compose.yml      # imagem Docker da API
reports/model-comparison.csv        # tabela de comparação de modelos
reports/                            # tabelas e gráficos gerados pelos notebooks
```

## Como executar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb 02_data_preparation.ipynb 03_model_training.ipynb 04_model_evaluation.ipynb 05_explainability_fairness.ipynb

# Exportar o modelo final e prever a partir de um CSV
python -m src.models.export
python -m src.inference.predict estudantes.csv --output resultados.json
```

## Estado

- [x] Fase 1 — Auditoria e EDA
- [x] Fase 2 — Preparação dos dados (cenário B; target binário + 3 classes complementar)
- [x] Fase 3 — Baselines e modelos (candidato: Regressão Logística, cenário B com financeiras)
- [x] Fase 4 — Avaliação (teste: recall 0,78, precision 0,74, PR-AUC 0,86, calibrado)
- [x] Fase 5 — Explicabilidade e uso responsável
- [x] Fase 6 — Exportação e inferência (modelo v1.0.0, sem atributos demográficos)

## API de inferência (Docker)

```bash
docker compose up --build   # http://localhost:8000/docs
```

Detalhes em `docs/api.md`.
