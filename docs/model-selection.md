# Fase 3 — Comparação de modelos e escolha do candidato

**Data:** 2026-12-09. **Notebook:** `notebooks/03_model_training.ipynb`. **Tabela completa:** `reports/model-comparison.csv`.
**Dados:** só o conjunto de treino (3.539 estudantes, 32,1 % Dropout). O conjunto de teste (885) **não foi usado**.
**Protocolo:** validação cruzada aninhada. 5 folds externos medem o desempenho. Dentro de cada um, um GridSearch com 3 folds escolhe os hiperparâmetros. O pré-processamento é reajustado dentro de cada fold.

Critérios definidos pelo Hudson (2026-12-09):
1. O pior erro é **não sinalizar** um estudante que vai abandonar, por isso o recall de Dropout tem prioridade.
2. Se o modelo sem variáveis financeiras for só um pouco pior, preferimos esse.
3. Se a diferença for pequena, preferimos um modelo simples e explicável.

---

## 1. Resultados: target binário (Dropout vs. resto)

Médias dos 5 folds (± desvio-padrão da PR-AUC). O limiar usado para recall e precision é 0,5.

### Conjunto B (admissão + financeiras + 1.º semestre)

| Modelo | PR-AUC | ROC-AUC | Recall Dropout | Precision Dropout | F1 Dropout | Precision com recall 80 % |
|---|---|---|---|---|---|---|
| Baseline (Dummy) | 0,321 | 0,500 | 0,000 | 0,000 | 0,000 | 0,321 |
| **Regressão Logística** | **0,861** ± 0,016 | 0,904 | **0,807** | 0,740 | 0,771 | 0,735 |
| Árvore de Decisão | 0,811 ± 0,028 | 0,876 | 0,763 | 0,721 | 0,741 | 0,651 |
| Random Forest | 0,855 ± 0,014 | 0,903 | 0,761 | 0,780 | 0,770 | 0,734 |
| HistGradientBoosting | **0,864** ± 0,018 | 0,906 | 0,789 | 0,757 | 0,772 | 0,744 |

### Conjunto B sem financeiras (sem `Debtor`, `Tuition fees up to date`, `Scholarship holder`)

| Modelo | PR-AUC | ROC-AUC | Recall Dropout | Precision Dropout | F1 Dropout | Precision com recall 80 % |
|---|---|---|---|---|---|---|
| **Regressão Logística** | 0,820 ± 0,013 | 0,877 | 0,768 | 0,681 | 0,721 | 0,645 |
| Árvore de Decisão | 0,764 ± 0,007 | 0,840 | 0,756 | 0,644 | 0,695 | 0,574 |
| Random Forest | 0,821 ± 0,009 | 0,881 | 0,749 | 0,723 | 0,735 | 0,664 |
| HistGradientBoosting | 0,831 ± 0,008 | 0,884 | 0,774 | 0,719 | 0,745 | 0,685 |

### Conjunto A (só admissão, para comparação)

| Modelo | PR-AUC | Recall Dropout | Precision com recall 80 % |
|---|---|---|---|
| Regressão Logística | 0,739 | 0,708 | 0,534 |
| Árvore de Decisão | 0,683 | 0,667 | 0,466 |
| Random Forest | 0,736 | 0,655 | 0,531 |
| HistGradientBoosting | 0,751 | 0,684 | 0,543 |

Gráficos: `reports/figures/05_comparacao_modelos_pr_auc.png` e `reports/figures/06_curvas_precision_recall.png`.

## 2. O que os números dizem

**Todos os modelos aprenderam alguma coisa.** A PR-AUC fica entre 0,68 e 0,86, contra 0,32 da baseline.

**Esperar pelo 1.º semestre compensa.** Com a Regressão Logística, passar do cenário A para o B sem financeiras sobe a PR-AUC de 0,74 para 0,82. Na prática, para apanhar 80 % dos Dropouts, a precision sobe de 53 % para 65 %. Isto confirma a escolha do cenário B.

**A Regressão Logística está empatada com os modelos complexos.** No conjunto B, a diferença para o HistGradientBoosting é de 0,004 de PR-AUC, bem menor do que a variação entre folds (± 0,016). Com o limiar de 0,5, é até o modelo com **maior recall** (80,7 %). A Árvore de Decisão é claramente pior (cerca de −0,05). Segundo o **critério 3**, a escolha é a **Regressão Logística**: tão boa como as outras e muito mais fácil de explicar.

**As variáveis financeiras pesam bastante.** Retirá-las baixa a PR-AUC de 0,861 para 0,820 (−0,04). Isto acontece em todos os modelos, por isso não é ruído. Em termos práticos, para apanhar 80 Dropouts:
- **com** financeiras, o modelo sinaliza cerca de 109 estudantes, dos quais **29 são falsos alarmes**;
- **sem** financeiras, sinaliza cerca de 124, dos quais **44 são falsos alarmes**.

No modelo B, `Tuition fees up to date` é das variáveis com mais peso de todo o modelo (coeficiente −2,5: ter as propinas em dia está muito associado a não abandonar).

**3 classes (complementar, conjunto B):** a melhor F1 macro é cerca de 0,70 (HistGradientBoosting 0,699, Regressão Logística 0,693). A classe `Enrolled` é a mais difícil (F1 ≈ 0,51), o que confirma a escolha do binário para o sistema.

## 3. A questão das variáveis financeiras

O critério 2 diz para preferir o modelo sem financeiras se for "só um pouco pior". A diferença encontrada é **moderada, não pequena**: são cerca de 15 falsos alarmes a mais por cada 80 Dropouts apanhados.

A recomendação técnica inicial foi o modelo **sem financeiras**. Há três razões:
- O dataset não diz **quando** estas variáveis foram registadas. Se foram registadas no fim do percurso, um estudante que já abandonou deixa de pagar propinas, e parte do ganho é **leakage**: o modelo estaria a ver o abandono, não a antecipá-lo. Nesse caso, a vantagem de 0,04 seria ilusória.
- É uma escolha fácil de defender no TCC: usamos só informação de que temos a certeza de estar disponível.
- Evita basear a previsão na situação financeira do estudante, um atributo sensível.

A decisão final foi seguir **com** financeiras (ver secção 4), com o pressuposto documentado.

## 4. Decisão e candidato que segue para a Fase 4

**Decisão do Hudson (2026-12-09): seguir com as variáveis financeiras** (conjunto B completo), pelo melhor desempenho.

| | |
|---|---|
| Modelo | Regressão Logística, `class_weight="balanced"`, `C=1.0` (escolhido em todos os folds) |
| Atributos | cenário B **completo**: 29 colunas de entrada, 128 depois do pré-processamento |
| Target | binário: 1 = Dropout |
| Desempenho esperado (CV) | PR-AUC 0,86 · ROC-AUC 0,90 · recall 0,81 e precision 0,74 com limiar 0,5 |
| Referência | a mesma Regressão Logística sem financeiras (PR-AUC 0,82), reportada como análise de sensibilidade |

**Condição a documentar no TCC:** esta escolha assume que o estado das propinas, a condição de devedor e a de bolseiro são conhecidos no fim do 1.º semestre. O dataset não documenta quando foram registados. Deve ficar escrito como pressuposto e limitação, e convém confirmá-lo com a orientadora. O resultado sem financeiras serve para mostrar quanto do desempenho depende deste pressuposto.

Na Fase 4 este modelo é avaliado **uma única vez** no conjunto de teste. Aí escolhemos o limiar de decisão (provavelmente abaixo de 0,5, para dar prioridade ao recall, conforme o critério 1) e verificamos a calibração das probabilidades.

## 5. Sobre os pesos da Regressão Logística

O gráfico `reports/figures/07_coeficientes_logreg.png` mostra os 20 maiores pesos do modelo sem financeiras; os pesos do modelo B completo estão em `reports/model_training/coeficientes_logreg.csv`. O atributo com mais peso é *unidades aprovadas no 1.º semestre*: mais aprovações estão associadas a menor risco. Alguns cursos e alguns modos de candidatura aparecem associados a risco maior.

Cuidados na leitura:
- São **associações, não causas**.
- Os pesos de categorias pequenas (algumas profissões dos pais) e de atributos muito correlacionados entre si (aprovadas, nota, "sem nota") são **instáveis**. Por exemplo, "sem nota" aparece com peso negativo só porque "aprovadas" já capta quase a mesma informação. Não devem ser lidos isoladamente.
- A explicação mais rigorosa (importância por permutação, SHAP e análise por subgrupos) é feita na Fase 5.

## 6. Limitações desta fase

- As métricas vêm de validação cruzada no treino. O número final, honesto, só sai da Fase 4 (teste).
- A pesquisa de hiperparâmetros é pequena de propósito, para ser reproduzível e fácil de descrever. Uma pesquisa maior poderia dar ganhos marginais aos modelos de árvores.
- Os dados são de uma instituição portuguesa (2008–2019). O desempenho na INSUTEC pode ser diferente.
