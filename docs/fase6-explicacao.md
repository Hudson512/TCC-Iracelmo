# Fase 6 — Exportação e inferência (explicação para iniciantes)

**Modelo final:** Regressão Logística calibrada (sigmoid), cenário B **sem atributos demográficos** (com variáveis financeiras), limiar 0,311. Decisões do Hudson de 2026-12-09.

---

## 1. O que é "exportar" e "inferência"?

Até agora o modelo só existia dentro dos notebooks. A aplicação web precisa de o usar sem voltar a treinar nada.

- **Exportar:** gravar o modelo treinado num ficheiro (`artifacts/model.joblib`) que a aplicação pode carregar.
- **Inferência:** usar esse ficheiro para calcular o risco de um estudante novo.

**Importante:** exportamos o **pipeline completo** (indicadores do 1.º semestre, one-hot, normalização, modelo e calibração), e não só o modelo. Assim a aplicação envia os dados "em bruto" e o pré-processamento é aplicado exactamente como no treino.

## 2. Os ficheiros exportados

| Ficheiro | Para quê |
|---|---|
| `artifacts/model.joblib` | O pipeline treinado, o limiar e o explicador dos factores |
| `artifacts/feature_schema.json` | O **contrato de entrada**: que campos a aplicação tem de enviar, de que tipo e com que valores permitidos |
| `artifacts/model_metadata.json` | A "ficha técnica": versão, data, dataset, target, atributos, métricas no teste, versões das bibliotecas e limitações |

O modelo exportado é o que foi treinado só com os dados de **treino** e avaliado no teste. Não o voltamos a treinar com todos os dados, para que as métricas da ficha técnica correspondam exactamente ao ficheiro entregue.

## 3. A função de previsão

`predict(estudantes)` recebe um ou mais estudantes (lista de dicionários, tabela ou CSV) e:

1. **Valida** os dados: campos obrigatórios, tipos, valores possíveis (ex.: notas entre 0 e 20, aprovadas ≤ inscritas). Se algo estiver errado, devolve um **erro claro em português** a dizer qual o estudante e qual o campo. Não devolve uma previsão errada em silêncio.
2. **Calcula** o risco com o pipeline.
3. **Devolve**, para cada estudante:
   - `risco` (ex.: 0,72) e `risco_percentagem` (72,0);
   - `sinalizado`: verdadeiro se o risco ≥ 31,1 %, o limiar escolhido para apanhar cerca de 80 % dos abandonos;
   - os **principais factores** que aumentam e diminuem o risco;
   - um **aviso** fixo: a previsão é indicativa e deve ser interpretada por um responsável académico (RF14).

**Não inventamos níveis "baixo/médio/alto".** A aplicação recebe a percentagem e a sinalização. Se forem precisos níveis, a tabela de faixas da Fase 4 serve de base para a decisão com a orientadora.

## 4. Campos desconhecidos

Se a aplicação enviar campos que o modelo não usa (por exemplo, o número de estudante ou o género), são **ignorados** e é devolvido um aviso. Um campo `id` é devolvido tal como veio, para a aplicação saber a que estudante pertence cada resultado. Com `strict=True`, campos desconhecidos passam a dar erro.

## 5. O que vais receber

- `src/models/export.py`: treina e exporta o modelo final com um só comando.
- `src/inference/schemas.py` e `src/inference/predict.py`: validação e previsão.
- `tests/test_inference.py`: testes do contrato de entrada e saída.
- `docs/integration-contract.md`: o documento para quem fizer a aplicação web, com exemplos de pedido e resposta.
