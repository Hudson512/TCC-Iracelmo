# API de inferência (Docker)

Serviço HTTP que expõe o modelo v1.0.0 à aplicação web (`academic-risk-analytics`). Usa o mesmo `Predictor` e as mesmas regras de validação descritas em `docs/integration-contract.md`.

## Arrancar

Requisito: Docker Desktop (Windows/macOS) ou Docker Engine (Linux).

```bash
docker compose up --build
```

- API: http://localhost:8000
- Documentação interactiva (Swagger): http://localhost:8000/docs
- Parar: `Ctrl+C` ou `docker compose down`

Sem Docker, para desenvolvimento: `pip install -r requirements-api.txt` e `uvicorn api.main:app --reload --port 8000`.

## Endpoints

| Método | Caminho | O que faz |
|---|---|---|
| GET | `/health` | Estado do serviço, versão do modelo e limiar |
| GET | `/model` | `artifacts/model_metadata.json` (métricas, limitações, aviso) |
| GET | `/schema` | `artifacts/feature_schema.json` (os 20 campos) |
| POST | `/predict` | Previsão para uma lista de estudantes |

### POST /predict

Pedido:

```json
{ "estudantes": [ { "id": "reg-0001", "Application mode": 1, "Course": 9119, "...": "os 20 campos" } ] }
```

- `id` é opcional e é devolvido tal como veio. **Não enviar nomes nem matrículas reais**: a aplicação envia um código interno (`reg-0001`) e guarda a correspondência.
- Máximo de estudantes por pedido: `MAX_STUDENTS` (5000 por omissão).

Resposta `200`: igual à secção 3 de `docs/integration-contract.md` (`versao_modelo`, `limiar`, `aviso`, `avisos_validacao`, `resultados`).

Resposta `422` (entrada inválida): `{"detail": {"erros": ["estudante 0 (id=reg-0001): 'Debtor' deve ser 0 ou 1, recebido 2", "..."]}}`. Um único registo inválido rejeita o pedido inteiro, por isso a aplicação valida antes e só envia os registos válidos.

## Configuração (variáveis de ambiente)

| Variável | Por omissão | Para quê |
|---|---|---|
| `CORS_ORIGINS` | `http://localhost:3000` | Origens do frontend autorizadas, separadas por vírgulas |
| `MAX_STUDENTS` | `5000` | Limite de estudantes por pedido |

## Notas

- A imagem usa Python 3.13 e **scikit-learn 1.9.1**, a versão do treino. Não actualizar sem voltar a exportar o modelo (`python -m src.models.export`).
- A imagem só leva `src/`, `artifacts/` e `api/`: os dados de treino não vão para dentro do contentor.
- Corre com um utilizador sem privilégios e tem `HEALTHCHECK` em `/health`.
