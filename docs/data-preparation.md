# Fase 2 — Preparação dos dados (explicada para quem está a começar)

**Estado:** concluída em 2026-12-08. Cenário B (previsão no fim do 1.º semestre).
**Código:** `src/data/` e `src/features/`. **Notebook:** `notebooks/02_data_preparation.ipynb`. **Testes:** `tests/test_preprocessing.py` (13 testes, todos passam).

---

## Ideia geral

Um modelo de Machine Learning aprende padrões a partir de exemplos (estudantes do passado cujo resultado já conhecemos) e depois aplica esses padrões a estudantes novos. Para isso funcionar, os dados têm de:

1. estar **limpos e validados**;
2. conter **só informação que existiria no momento da previsão**;
3. estar num **formato numérico** que o algoritmo entenda;
4. ter uma parte **guardada à parte** para testar o modelo no fim, de forma honesta.

A Fase 2 trata destes quatro pontos.

## 1. Carregar e validar (`src/data/load.py`)

`load_dataset()` lê o CSV e verifica: 4.424 linhas e 37 colunas, só as classes Dropout/Enrolled/Graduate, sem valores em falta, sem duplicados, aprovadas ≤ inscritas e notas entre 0 e 20. Se alguma coisa falhar, o programa pára com uma mensagem clara. Isto responde ao requisito de integridade dos dados (RNF08) e vai ser reaproveitado quando a aplicação importar CSV/Excel (RF02/RF03).

## 2. Que atributos entram (`src/features/config.py`)

**Cenário B:** imagina-se que a previsão é feita no fim do 1.º semestre. Nessa altura a instituição conhece os dados de admissão e as notas do 1.º semestre, mas **não** as do 2.º.

| Grupo | Exemplos | Decisão |
|---|---|---|
| Admissão / matrícula | curso, nota de admissão, idade, modo de candidatura, pais | entra |
| 1.º semestre | unidades inscritas, avaliadas, aprovadas, nota média | entra |
| Macroeconomia do ano de entrada | desemprego, inflação, PIB | entra (pouco peso) |
| Financeiras | devedor, propinas em dia, bolseiro | entra **num** dos conjuntos; ver abaixo |
| 2.º semestre | as 6 colunas `Curricular units 2nd sem (...)` | **removido**: ainda não existe no momento da previsão (*data leakage*) |
| `International` | | **removido**: repete a informação de `Nacionality` |

**O que é data leakage?** É deixar o modelo "espreitar" informação do futuro. O modelo parece óptimo nos testes, mas falha na vida real porque essa informação não estará disponível quando for usado.

Definimos três **conjuntos de atributos** para comparar na Fase 3:

| Conjunto | O que tem | Para quê |
|---|---|---|
| `B` | admissão + financeiras + 1.º semestre (29 colunas) | modelo principal |
| `B_sem_financeiras` | igual, sem devedor/propinas/bolseiro (26 colunas) | ver se o resultado depende demasiado de variáveis suspeitas de leakage (a EDA mostrou que 86,6 % dos que têm propinas em atraso são Dropout e não se sabe quando isso foi medido) |
| `A` | só admissão + financeiras (23 colunas) | comparação: quanto se ganha por esperar pelo fim do 1.º semestre |

**Indicadores novos (RF05).** A partir do 1.º semestre calculam-se três indicadores fáceis de explicar a um responsável académico:
- *taxa de aprovação* = aprovadas ÷ inscritas;
- *sem nota* = a nota média é 0, o que no ficheiro significa "nenhuma unidade aprovada", não "tirou zero";
- *sem avaliações* = não fez nenhuma avaliação.

**Atributos sensíveis** (género, idade, nacionalidade, estado civil, dados dos pais, situação financeira) estão marcados em `SENSITIVE`. Por agora entram no modelo; na Fase 5 vamos verificar se o modelo trata grupos de forma desigual.

## 3. O target

- **Binário** (o modelo do sistema): 1 = Dropout, 0 = Enrolled ou Graduate. Significa "abandonou / não abandonou até ao fim da duração normal do curso". Proporção: 32 % / 68 %.
- **Multiclasse** (análise complementar, para comparar com o artigo original): as 3 classes.

O código suporta as duas formas (`make_target`).

## 4. Treino e teste (`src/data/split.py`)

Separamos os estudantes em **80 % treino (3.539)** e **20 % teste (885)**.
- O modelo só aprende com o treino.
- O teste fica "fechado na gaveta" até à Fase 4. Se o usássemos para escolher o modelo, o resultado final seria optimista demais.
- **Estratificado:** as proporções das 3 classes são iguais nos dois grupos (Dropout 32,1 % em ambos).
- `random_state=42` torna a divisão sempre igual, e os índices ficam gravados em `data/splits/split_indices.csv` para todas as fases usarem o mesmo teste.
- Não há ano/coorte no ficheiro, por isso não é possível separar por tempo (ex.: treinar com 2008–2015 e testar com 2016–2018). Fica registado como limitação.

## 5. Pré-processamento (`src/features/preprocessing.py`)

Os algoritmos só trabalham com números e alguns são sensíveis à escala. O `Pipeline` faz:

1. **Indicadores do 1.º semestre** (ponto 2).
2. **Categóricas → one-hot.** `Course = 9238` não é "maior" do que `Course = 171`: são só códigos. One-hot transforma cada categoria numa coluna 0/1. Categorias com menos de 10 estudantes no treino são agrupadas numa coluna "infrequent" (ex.: 27 das 41 profissões do pai), o que evita padrões baseados em 2 ou 3 pessoas e protege a privacidade. Uma categoria nunca vista (ex.: um curso novo) não dá erro.
3. **Binárias** ficam como estão (0/1).
4. **Numéricas → normalização** (média 0, desvio-padrão 1). Importante para a Regressão Logística; as árvores não precisam, e há a opção `scale=False`.
5. **Imputação** de valores em falta (mediana / valor mais frequente). O dataset não tem nulos, mas a aplicação real pode ter.

**Regra de ouro:** tudo o que é "aprendido" (que categorias são raras, médias, desvios) é calculado **só com o treino** e depois aplicado ao teste. Por estar dentro de um `Pipeline`, na Fase 3 isto acontece automaticamente dentro de cada fold da validação cruzada, e na Fase 6 o mesmo pipeline é exportado para a aplicação.

Resultado: o conjunto `B` passa de 29 colunas para 128 colunas numéricas, sem nulos.

## Como verificar

```bash
pip install -r requirements.txt
python -m pytest           # 13 testes
cd notebooks && jupyter nbconvert --to notebook --execute --inplace 02_data_preparation.ipynb
```
