# Contrato de integração — modelo de risco de abandono (v1.0.0)

Para quem desenvolve a aplicação web. Este documento descreve como carregar o modelo, que dados enviar, o que recebe de volta e como são reportados os erros.

**Ficheiros:** `artifacts/model.joblib`, `artifacts/feature_schema.json`, `artifacts/model_metadata.json`.
**Código:** `src/inference/predict.py` (classe `Predictor`) e `src/inference/schemas.py`.
**Requisitos:** Python 3.11+ e as versões de `requirements.txt`. O `scikit-learn` tem de ser a **mesma versão** usada no treino (1.9.1). Um ficheiro joblib não é garantido entre versões diferentes.

---

## 1. Utilização

```python
from src.inference.predict import Predictor

predictor = Predictor()                 # carrega artifacts/ uma vez, no arranque da aplicação
resposta = predictor.predict([estudante1, estudante2])
```

Na linha de comandos, a partir de CSV ou Excel (uma linha por estudante, colunas com os nomes da secção 2):

```bash
python -m src.inference.predict estudantes.csv --output resultados.json
```

**Template Excel:** `templates/lista_estudantes_template.xlsx` tem as colunas na ordem certa, validação de dados, uma linha de exemplo e instruções. Linhas totalmente vazias são ignoradas.

O código de saída é 0 se correr bem e 2 se a entrada for inválida (os erros são escritos no *stderr*).

Para refazer os artefactos a partir dos dados: `python -m src.models.export`.

## 2. Entrada: campos obrigatórios (20)

Cada estudante é um objecto com estes campos. Os nomes são os do dataset UCI e têm de ser escritos exactamente assim. Os códigos das categorias seguem a ficha do UCI.

| Campo | Tipo | Valores aceites | Descrição |
|---|---|---|---|
| `Application mode` | categorico | código inteiro (18 conhecidos no treino) | Modo de candidatura (código da ficha UCI) |
| `Course` | categorico | código inteiro (17 conhecidos no treino) | Curso (código da ficha UCI) |
| `Previous qualification` | categorico | código inteiro (17 conhecidos no treino) | Habilitação anterior (código da ficha UCI) |
| `Daytime/evening attendance` | binario | 0 ou 1 | Regime: 1 = diurno, 0 = pós-laboral |
| `Displaced` | binario | 0 ou 1 | Deslocado da residência: 1 = sim, 0 = não |
| `Debtor` | binario | 0 ou 1 | Devedor: 1 = sim, 0 = não |
| `Tuition fees up to date` | binario | 0 ou 1 | Propinas em dia: 1 = sim, 0 = não |
| `Scholarship holder` | binario | 0 ou 1 | Bolseiro: 1 = sim, 0 = não |
| `Application order` | numerico | int, 0 a 9 | Ordem de preferência da candidatura (1 = 1.ª opção, 2 = 2.ª opção ... ; no treino quase sempre entre 1 e 6) |
| `Previous qualification (grade)` | numerico | float, 0 a 200 | Nota da habilitação anterior (0-200) |
| `Admission grade` | numerico | float, 0 a 200 | Nota de admissão (0-200) |
| `Unemployment rate` | numerico | float, 0 a 100 | Taxa de desemprego no ano de entrada (%) |
| `Inflation rate` | numerico | float, -50 a 100 | Taxa de inflação no ano de entrada (%) |
| `GDP` | numerico | float, -50 a 50 | Variação do PIB no ano de entrada (%) |
| `Curricular units 1st sem (credited)` | numerico | int, 0 a 60 | Unidades curriculares creditadas no 1.º semestre |
| `Curricular units 1st sem (enrolled)` | numerico | int, 0 a 60 | Unidades curriculares inscritas no 1.º semestre |
| `Curricular units 1st sem (evaluations)` | numerico | int, 0 a 120 | Avaliações realizadas no 1.º semestre |
| `Curricular units 1st sem (approved)` | numerico | int, 0 a 60 | Unidades curriculares aprovadas no 1.º semestre |
| `Curricular units 1st sem (grade)` | numerico | float, 0 a 20 | Nota média das unidades aprovadas no 1.º semestre (0-20; 0 = sem aprovações) |
| `Curricular units 1st sem (without evaluations)` | numerico | int, 0 a 60 | Unidades sem avaliação no 1.º semestre |

**Regras adicionais:**
- `Curricular units 1st sem (approved)` ≤ `Curricular units 1st sem (enrolled)`.
- Números podem vir como texto (`"12,5"` ou `"12.5"`); são convertidos.
- Campo opcional `id`: é devolvido tal como veio. Use-o para associar cada resultado ao estudante. **Não envie nomes nem dados pessoais** (RNF02).
- Campos que o modelo não usa são **ignorados com aviso**. Com `strict=True` (ou `--strict`) passam a dar erro.
- Um código de categoria que não apareceu no treino (ex.: curso novo) **não dá erro**: é tratado como categoria rara e gera um aviso.

**Não enviar:** atributos do 2.º semestre, género, idade, estado civil, nacionalidade e dados dos pais. Não são usados (decisões das Fases 2 e 5).

## 3. Saída

```json
{
  "versao_modelo": "1.0.0",
  "limiar": 0.3112,
  "aviso": "Previsão indicativa baseada em dados históricos de outra instituição. Deve ser interpretada por um responsável académico e não constitui uma decisão.",
  "avisos_validacao": [],
  "resultados": [ { ...um por estudante, pela mesma ordem da entrada... } ]
}
```

Cada resultado:

| Campo | Significado |
|---|---|
| `id` | O `id` enviado (ou `null`) |
| `risco` | Probabilidade calibrada de abandono, entre 0 e 1 |
| `risco_percentagem` | O mesmo valor em %, com 1 casa decimal |
| `sinalizado` | `true` se `risco` ≥ `limiar` (0,3112). Escolhido para apanhar cerca de 80 % dos abandonos |
| `factores_aumentam_risco` | Até 3 factores que mais aumentam o risco deste estudante |
| `factores_diminuem_risco` | Até 3 factores que mais o diminuem |

Cada factor tem `atributo`, `contribuicao` (peso em log-odds; serve para ordenar, não para mostrar ao utilizador) e `valor` (o valor do estudante). Os atributos do 1.º semestre aparecem juntos como **"Desempenho no 1.º semestre"**, com um resumo legível, por exemplo "4 aprovadas de 5 inscritas; nota média 12.5".

### Exemplo

Pedido:
```json
{
  "id": "2024-0001",
  "Application mode": 1,
  "Course": 9130,
  "Previous qualification": 1,
  "Daytime/evening attendance": 1,
  "Displaced": 1,
  "Debtor": 0,
  "Tuition fees up to date": 1,
  "Scholarship holder": 0,
  "Application order": 1,
  "Previous qualification (grade)": 137.0,
  "Admission grade": 136.3,
  "Unemployment rate": 10.8,
  "Inflation rate": 1.4,
  "GDP": 1.74,
  "Curricular units 1st sem (credited)": 0,
  "Curricular units 1st sem (enrolled)": 5,
  "Curricular units 1st sem (evaluations)": 8,
  "Curricular units 1st sem (approved)": 4,
  "Curricular units 1st sem (grade)": 12.5,
  "Curricular units 1st sem (without evaluations)": 1
}
```

Resposta (resumida):
```json
{"id": "2024-0001", "risco": 0.3101, "risco_percentagem": 31.0, "sinalizado": false,
 "factores_aumentam_risco": [{"atributo": "Course", "contribuicao": 0.993, "valor": 9130}, ...],
 "factores_diminuem_risco": [{"atributo": "Desempenho no 1.º semestre", "contribuicao": -0.402,
                              "valor": "4 aprovadas de 5 inscritas; nota média 12.5"}, ...]}
```

Este estudante tem risco de 31,0 %, mesmo abaixo do limiar de 31,1 %, por isso não está sinalizado. É um bom exemplo de porque a interface deve mostrar **sempre a percentagem**, e não apenas a sinalização: um estudante perto do limiar merece a mesma atenção.

## 4. Erros

Se a entrada for inválida, `predict` levanta `InferenceInputError`. O atributo `.errors` tem a **lista de todos os problemas** encontrados, não só o primeiro. Exemplo:

```
Entrada inválida:
- estudante 0 (id=2024-0001): 'Debtor' deve ser 0 ou 1, recebido 3
- estudante 0 (id=2024-0001): campo obrigatório em falta: 'GDP'
```

Tipos de erro: campo em falta; valor não numérico; inteiro esperado; binário diferente de 0/1; fora do intervalo; aprovadas > inscritas; campo desconhecido (só em modo estrito). Se houver um erro em qualquer estudante, nenhum resultado é devolvido. A aplicação deve mostrar os erros ao utilizador para corrigir o ficheiro (RF03).

## 5. Como mostrar o resultado (recomendações)

1. Mostrar a **percentagem** e a **sinalização**, com os factores ao lado.
2. Mostrar sempre o texto de `aviso` (RF14, RNF12).
3. Traduzir os nomes dos atributos para português na interface. As descrições estão em `feature_schema.json`.
4. Não criar níveis "baixo/médio/alto" sem validação. Se forem precisos, partir da tabela de faixas em `docs/model-evaluation.md`.
5. Ler as regras de uso responsável em `docs/limitations-and-responsible-use.md`, secção 6.

## 6. Desempenho e limitações

Métricas no conjunto de teste (885 estudantes), em `artifacts/model_metadata.json`: recall de Dropout 0,796 (IC 95 % 0,745–0,841), precision 0,713, PR-AUC 0,854. Os dados são de uma instituição portuguesa (2008–2019). **Antes de uso real na INSUTEC, o modelo deve ser reavaliado e recalibrado com dados locais.**
