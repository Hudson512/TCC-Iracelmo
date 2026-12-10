# Imagem da API de inferência do modelo de risco de abandono.
# Construir:  docker build -t risco-abandono-api .
# Executar:   docker run -p 8000:8000 risco-abandono-api
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Só o necessário para servir o modelo: código de inferência, artefactos e a API.
# (o model.joblib usa classes de src/features e src/models, por isso copia-se src/ inteiro)
COPY src/ src/
COPY artifacts/ artifacts/
COPY api/ api/

# Utilizador sem privilégios
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
