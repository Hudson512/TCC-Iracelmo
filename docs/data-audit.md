# Auditoria dos dados e EDA — Fase 1

**Dataset:** *Predict Students' Dropout and Academic Success* (Realinho et al., 2021), UCI Machine Learning Repository, DOI 10.24432/C5MC89, licença CC BY 4.0.
**Ficheiro usado:** `data.csv` do ZIP oficial do UCI (enviado pelo Hudson em 2026-12-08), SHA-256 `3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae`.
**Notebook:** `notebooks/01_eda.ipynb` (executado de ponta a ponta). Tabelas em `reports/eda/`, gráficos em `reports/figures/`.

Nenhum modelo foi treinado. As associações descritas abaixo são estatísticas e **não indicam causas**.

---

## 1. Estrutura

- **4.424 registos e 36 atributos** + a coluna `Target`. Bate com a ficha oficial do UCI.
- Todos os atributos são numéricos; muitos são **códigos de categorias** (ex.: `Course`, `Application mode`, `Nacionality`, profissões e habilitações dos pais). Na fase 2 têm de ser tratados como categóricos, não como números.
- Detalhes técnicos do ficheiro: separador `;`, codificação UTF-8 com BOM e um TAB no fim do nome `Daytime/evening attendance`. O notebook trata isto.

## 2. Qualidade

| Verificação | Resultado |
|---|---|
| Valores em falta | **0** em todas as colunas |
| Linhas duplicadas | **0** (também 0 ignorando o Target) |
| Unidades aprovadas > inscritas | 0 casos |
| Notas semestrais fora de 0–20 | 0 casos |
| Notas de admissão / qualificação prévia | entre 95 e 190 (escala 0–200) |
| Idade na matrícula | 17 a 70 anos (mediana 20) |

Pontos de atenção:
- A **nota semestral é 0 sempre que não há unidades aprovadas** (não há nenhum caso de nota > 0 sem aprovações). Ou seja, "0" significa "sem nota", não "nota zero". Isto deve ser documentado e pode justificar um indicador próprio.
- 180 estudantes têm **0 unidades inscritas** nos dois semestres, e 349 (1.º sem) / 401 (2.º sem) têm 0 avaliações.
- Há muitas **categorias raras** (menos de 10 estudantes): por ex. 32 das 46 profissões do pai, 16 das 21 nacionalidades. Na fase 2 convém agrupá-las em "Outros" (instabilidade no treino e risco de identificar pessoas).

## 3. Distribuição das classes

| Classe | N | % |
|---|---|---|
| Dropout | 1.421 | 32,1 % |
| Enrolled | 794 | 17,9 % |
| Graduate | 2.209 | 49,9 % |

Desequilíbrio moderado (maioria/minoria = 2,8). A classe de interesse, `Dropout`, tem um terço dos casos. Em formulação binária (Dropout vs restantes) fica 32 % / 68 %. Implica usar métricas por classe (recall e F1 de Dropout, macro F1, PR-AUC) e não só accuracy; `class_weight` é provavelmente suficiente, sem necessidade de reamostragem.
Gráfico: `reports/figures/01_distribuicao_classes.png`.

## 4. Relação com o Target

Medida com **informação mútua** (capta relações não lineares e funciona com códigos categóricos). Top 10:

| Atributo | Inf. mútua | Momento |
|---|---|---|
| Curricular units 2nd sem (approved) | 0,316 | C — 2.º sem |
| Curricular units 1st sem (approved) | 0,247 | B — 1.º sem |
| Curricular units 2nd sem (grade) | 0,236 | C — 2.º sem |
| Curricular units 1st sem (grade) | 0,188 | B — 1.º sem |
| Curricular units 2nd sem (evaluations) | 0,096 | C — 2.º sem |
| Tuition fees up to date | 0,092 | financeiro (data incerta) |
| Curricular units 1st sem (evaluations) | 0,086 | B — 1.º sem |
| Course | 0,067 | A — admissão |
| Age at enrollment | 0,058 | A — admissão |
| Application mode | 0,052 | A — admissão |

Médias por classe (Dropout / Enrolled / Graduate):
- Unidades aprovadas no 1.º sem: 2,6 / 4,3 / 6,2. No 2.º sem: 1,9 / 4,1 / 6,2.
- Nota média do 1.º sem: 7,3 / 11,1 / 12,6.
- Idade na matrícula: 26,1 / 22,4 / 21,8.
- Nota de admissão: 125,0 / 125,5 / 128,8 (diferença pequena).

Taxa de Dropout em variáveis binárias:
- Propinas **não** em dia: **86,6 %** de Dropout (vs 24,7 % com propinas em dia).
- Devedor: 62,0 % (vs 28,3 %).
- Bolseiro: 12,2 % (vs 38,7 %).
- Género codificado 1: 45,1 % (vs 25,1 % no código 0).
- Deslocado: 27,6 % (vs 37,6 %).

Os macroindicadores (desemprego, inflação, PIB) quase não têm relação com o Target (inf. mútua ≈ 0,006).
Gráficos: `reports/figures/02_informacao_mutua.png`, `reports/figures/03_boxplots_por_classe.png`.

## 5. Correlações entre atributos

6 pares com |ρ de Spearman| ≥ 0,7 (`reports/eda/pares_alta_correlacao.csv`):
- `Nacionality` e `International`: ρ = 1,0 (redundantes; basta uma).
- 1.º vs 2.º semestre: inscritas 0,96, creditadas 0,91, aprovadas 0,89, nota 0,76.
- Inscritas vs aprovadas no 1.º sem: 0,71.

Para modelos lineares (Regressão Logística) esta multicolinearidade afecta a leitura dos coeficientes; para árvores é menos grave.
Mapa completo: `reports/figures/04_correlacao_spearman.png`.

## 6. Risco de data leakage

Soma da informação mútua por momento em que o atributo fica disponível:

| Grupo | N.º atributos | Soma | Máximo |
|---|---|---|---|
| C — 2.º semestre | 6 | 0,713 | 0,316 |
| B — 1.º semestre | 6 | 0,586 | 0,247 |
| A — admissão | 18 | 0,419 | 0,067 |
| Financeiro (data incerta) | 3 | 0,170 | 0,092 |
| Macro | 3 | 0,017 | 0,006 |

Conclusões:
1. **Os atributos do 2.º semestre são os mais preditivos e são leakage em qualquer cenário anterior ao fim do 1.º ano.** Num modelo de cenário A ou B têm de ser removidos.
2. **O desempenho semestral pode reflectir o próprio abandono.** Dos 870 estudantes sem nenhuma aprovação no 2.º sem, 83,6 % são Dropout; com 0 avaliações, 74 %. Um estudante que já saiu não é avaliado; o modelo estaria a "detectar" o abandono em vez de o antecipar. Isto reforça usar no máximo informação do 1.º semestre (cenário B).
3. **`Tuition fees up to date`, `Debtor` e `Scholarship holder` são suspeitos.** A documentação não diz quando foram medidos. Se foram registados no fim do percurso, quem abandonou deixa de pagar propinas, e a taxa de 86,6 % de Dropout pode ser consequência e não sinal precoce. Recomendo treinar o cenário B **com e sem** estas três variáveis e confirmar com a orientadora/fonte.
4. Os macroindicadores são por ano de entrada e não causam leakage, mas acrescentam pouco.

## 7. Atributos sensíveis e possíveis proxies

Sensíveis ou potenciais proxies: `Gender`, `Age at enrollment`, `Marital status`, `Nacionality`/`International`, `Displaced`, `Educational special needs`, habilitações e profissões dos pais (proxy de nível socioeconómico), `Debtor`/`Scholarship holder` (situação financeira).
- `Gender` e `Age at enrollment` têm associação visível com o Target. Usá-los pode melhorar métricas mas levanta questões de equidade. Proposta: comparar o desempenho com e sem eles, e avaliar o modelo por subgrupo na fase 5.
- Grupos pequenos (nacionalidades raras, necessidades educativas especiais) não devem ser reportados individualmente.

## 8. Limitações

- Dados de **uma única instituição portuguesa** (Instituto Politécnico de Portalegre), coortes 2008/09–2018/19. Não generaliza automaticamente para Angola/INSUTEC.
- Não há identificador de coorte/ano no ficheiro, por isso não é possível fazer split temporal; o split terá de ser estratificado aleatório.
- `Enrolled` = ainda inscrito no fim da duração normal do curso; o resultado final é desconhecido.

## 9. Recomendações para a Fase 2

1. **Decidido (2026-12-08): cenário B** (admissão + 1.º semestre) é o cenário principal. O cenário A pode servir de comparação.
2. Remover sempre as 6 variáveis do 2.º semestre nesses cenários.
3. Treinar com e sem as 3 variáveis financeiras de data incerta e reportar a diferença.
4. Tratar os códigos como categóricos, agrupar categorias com menos de 10 casos, eliminar `International` (redundante).
5. Split estratificado treino/teste, validação cruzada com `Pipeline`, `class_weight='balanced'`.
