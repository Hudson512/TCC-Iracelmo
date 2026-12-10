# Fase 4 — Avaliação final do modelo

**Data:** 2026-12-09. **Notebook:** `notebooks/04_model_evaluation.ipynb`. **Métricas:** `reports/final_metrics.json`.
**Modelo:** Regressão Logística (`class_weight="balanced"`, `C=1.0`) com calibração *sigmoid*, cenário B com variáveis financeiras (29 atributos de entrada).
**Decisões do Hudson:** limiar escolhido para garantir recall de Dropout ≥ 80 %; o sistema mostra a percentagem de risco.

O conjunto de teste (885 estudantes, 284 Dropouts) foi usado **uma única vez**, depois de todas as escolhas terem sido feitas com o treino.

---

## 1. Escolhas feitas só com o treino

| Escolha | Opções comparadas | Resultado | Critério |
|---|---|---|---|
| Calibração | nenhuma / sigmoid / isotonic | **sigmoid** (Brier 0,1035 contra 0,1142 sem calibração) | menor Brier nas previsões fora-do-fold |
| Limiar | todos os possíveis | **0,339**: o estudante é sinalizado se o risco ≥ 33,9 % | maior limiar com recall ≥ 80 % no treino |

A calibração não muda a ordem dos estudantes (a PR-AUC fica igual). Só corrige as percentagens, que o `class_weight="balanced"` tornava exageradas.

## 2. Resultados no teste

| Métrica | Valor | IC 95 % |
|---|---|---|
| **Recall de Dropout** | **0,778** | 0,727 – 0,824 |
| **Precision de Dropout** | **0,744** | 0,696 – 0,791 |
| F1 de Dropout | 0,761 | 0,718 – 0,798 |
| PR-AUC | 0,864 | 0,830 – 0,894 |
| ROC-AUC | 0,905 | 0,880 – 0,927 |
| Balanced accuracy | 0,826 | 0,796 – 0,854 |
| Brier score | 0,105 | 0,092 – 0,119 |

Os intervalos de confiança vêm de 1.000 reamostragens *bootstrap* do teste.

Os resultados no teste estão muito próximos dos da validação cruzada da Fase 3 (PR-AUC 0,861 no treino, 0,864 no teste). Isto indica que o modelo **não decorou** os dados de treino.

### Matriz de confusão (limiar 0,339)

| | Previsto: risco | Previsto: sem risco |
|---|---|---|
| **Abandonou** (284) | **221** acertos | **63** esquecidos |
| **Não abandonou** (601) | **76** falsos alarmes | **525** acertos |

**Em linguagem simples:**
- Dos 284 estudantes que abandonaram, o modelo sinalizou **221 (78 %)** e deixou escapar 63.
- Sinalizou 297 estudantes (34 % do teste). Destes, **221 abandonaram de facto (74 %)** e 76 eram falsos alarmes.
- Ou seja, **de cada 4 estudantes sinalizados, cerca de 3 abandonaram**.

### Sobre a meta de 80 %

O recall no teste ficou em **77,8 %**, ligeiramente abaixo da meta. A meta foi cumprida no treino, onde o limiar foi escolhido. No teste, o intervalo de confiança (72,7 % a 82,4 %) inclui os 80 %, por isso a diferença está dentro da variação esperada para 284 Dropouts. **Não ajustámos o limiar depois de ver o teste**, porque isso tornaria este resultado optimista. No TCC deve ficar escrito assim: "o limiar foi escolhido para recall de 80 % no treino; no teste obteve-se 77,8 % (IC 95 %: 72,7–82,4 %)".

### Comparação com o limiar 0,5

Com o limiar 0,5, o recall cairia para 69,4 % e a precision subiria para 85,7 %. Baixar o limiar para 0,339 apanha mais 24 estudantes em risco, à custa de mais falsos alarmes. Isto está de acordo com o teu critério de que esquecer um estudante em risco é o pior erro.

Gráfico: `reports/figures/08_avaliacao_teste.png` (matriz de confusão, curva precision-recall e curva ROC).

## 3. As percentagens de risco são credíveis? (calibração)

Sim. Na curva de calibração do teste (`reports/figures/09_calibracao_teste.png`), o modelo calibrado fica praticamente em cima da diagonal. O Brier desce de 0,115 (sem calibração) para **0,105**. Sem calibração, o modelo exagerava sistematicamente o risco.

| Risco previsto | Estudantes do teste | % do teste | % que abandonou de facto |
|---|---|---|---|
| 0 – 20 % | 490 | 55,4 % | 7,3 % |
| 20 – 40 % | 121 | 13,7 % | 29,8 % |
| 40 – 60 % | 74 | 8,4 % | 48,6 % |
| 60 – 80 % | 65 | 7,3 % | 72,3 % |
| 80 – 100 % | 135 | 15,3 % | 95,6 % |

Por isso, quando o sistema mostrar "risco de 70 %", isso corresponde aproximadamente à realidade observada nestes dados.

**Proposta para discussão (não é decisão):** estas faixas podem servir de base a níveis de risco. Por exemplo, *baixo* abaixo do limiar de 34 %, *médio* entre 34 % e 70 % e *alto* acima de 70 %. A definição final cabe ao Hudson e à orientadora, idealmente com os responsáveis académicos.

## 4. Análise de sensibilidade: sem variáveis financeiras

Mesmo procedimento. O modelo sem financeiras teve calibração *sigmoid* e limiar 0,282, ambos escolhidos no treino.

| Métrica (teste) | Com financeiras | Sem financeiras |
|---|---|---|
| Recall de Dropout | 0,778 | 0,799 |
| Precision de Dropout | 0,744 | 0,670 |
| PR-AUC | 0,864 | 0,828 |
| ROC-AUC | 0,905 | 0,889 |
| Brier | 0,105 | 0,118 |
| Falsos alarmes | 76 | 112 |

Sem as variáveis financeiras, o modelo apanha um número parecido de Dropouts (227 contra 221), mas com **36 falsos alarmes a mais**. A diferença confirma o que se viu na Fase 3. Esta é a dimensão do ganho que depende do pressuposto de que o estado das propinas é conhecido no fim do 1.º semestre.

## 5. Limitações

- **Pressuposto das variáveis financeiras:** o dataset não documenta quando foram registadas. Se foi no fim do percurso, parte do desempenho (ver secção 4) é leakage.
- **Uma instituição, outro país:** os dados são do Instituto Politécnico de Portalegre (2008–2019). O desempenho e a calibração podem ser diferentes na INSUTEC. Antes de um uso real, seria necessário reavaliar e recalibrar com dados locais.
- **Sem validação temporal:** o ficheiro não tem ano de entrada, por isso o teste é uma amostra aleatória e não "estudantes do futuro".
- **Teste de dimensão moderada:** 885 estudantes. Daí os intervalos de confiança de ± 4 a 5 pontos.
- **Equidade ainda não avaliada:** o desempenho por género, idade ou nacionalidade é analisado na Fase 5.
- O resultado é uma **probabilidade indicativa** para apoiar a decisão humana (RF14, RNF12). Não é uma certeza nem uma decisão automática.

## 6. Próximo passo

**Fase 5 — Explicabilidade e uso responsável:** que factores pesam nas previsões (importância por permutação e, se fizer sentido, SHAP), e se o modelo funciona igualmente bem em diferentes grupos de estudantes.
