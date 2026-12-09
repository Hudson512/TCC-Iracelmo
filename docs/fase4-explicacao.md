# Fase 4 — Avaliação final (explicação para iniciantes)

**Estado:** plano, ainda **não executado**. Aguarda aprovação do Hudson.
**Modelo a avaliar:** Regressão Logística, cenário B com variáveis financeiras (decisão de 2026-12-09).

---

## 1. Para que serve esta fase?

Na Fase 3 comparámos modelos só com os dados de treino. Agora queremos responder à pergunta: **como é que este modelo se vai portar com estudantes que nunca viu?**

Para isso usamos o **conjunto de teste**, os 885 estudantes (20 %) que separámos na Fase 2 e que ficaram "na gaveta" até agora.

**Regra mais importante:** o teste é usado **uma única vez**. Se olhássemos para o resultado e depois voltássemos atrás a mudar o modelo, o teste deixava de ser "dados novos" e o número final ficava optimista. Por isso, tudo o que é escolha (incluindo o limiar) é decidido **antes**, só com o treino.

## 2. Os passos

### Passo 1 — Treinar o modelo final
Treinamos a Regressão Logística com **todos** os 3.539 estudantes de treino, com os hiperparâmetros já escolhidos (`C=1.0`).

### Passo 2 — Escolher o limiar de risco (só com o treino)
O modelo devolve uma probabilidade, por exemplo 0,62. O **limiar** decide a partir de que valor um estudante é "sinalizado".
- Limiar 0,5: sinaliza quem tem 50 % ou mais.
- Um limiar mais baixo (ex.: 0,35) sinaliza mais estudantes: apanha mais Dropouts (**mais recall**), mas com mais falsos alarmes.

Como disseste que o pior erro é **não sinalizar** quem vai abandonar, propomos escolher o limiar que garante **recall de pelo menos 80 %**, usando as previsões fora-do-fold da validação cruzada no treino. Esse limiar fica fixo antes de abrirmos o teste.
*(A meta de 80 % é uma proposta. Podes pedir outra, por exemplo 85 % ou 90 %, sabendo que aumenta os falsos alarmes.)*

### Passo 3 — Avaliar no teste (uma vez)
Aplicamos o modelo e o limiar aos 885 estudantes de teste e calculamos:

- **Matriz de confusão**: uma tabela 2×2 com quatro números:

  | | Previsto: risco | Previsto: sem risco |
  |---|---|---|
  | **Abandonou** | acertos (verdadeiros positivos) | **esquecidos** (falsos negativos) |
  | **Não abandonou** | falsos alarmes (falsos positivos) | acertos (verdadeiros negativos) |

- **Recall, precision e F1** de Dropout, **PR-AUC**, **ROC-AUC** e **balanced accuracy** (já explicados na Fase 3).
- **Intervalos de confiança** (bootstrap): 885 estudantes é um número limitado, por isso indicamos uma margem, por exemplo "recall 0,81 (entre 0,76 e 0,86)". Isto mostra ao júri quanto os números podem variar.
- Os mesmos números com o limiar 0,5, para comparação.

### Passo 4 — Calibração: as probabilidades são credíveis?
Se o sistema mostrar "risco de 70 %", então, de 100 estudantes com 70 %, cerca de 70 devem abandonar mesmo. Verificamos isto com:
- uma **curva de calibração** (gráfico previsto vs. real);
- o **Brier score** (erro médio das probabilidades; menor é melhor).

Atenção: o `class_weight="balanced"` que usámos para apanhar mais Dropouts **inflaciona** as probabilidades (o modelo exagera o risco). Se a curva o confirmar, há duas opções. Podemos recalibrar o modelo dentro do treino (`CalibratedClassifierCV`), ou mostrar no sistema só "sinalizado / não sinalizado" em vez da percentagem. Esta escolha é feita com os dados de treino.

### Passo 5 — Análise de sensibilidade
Avaliamos também, no mesmo teste, o modelo **sem** variáveis financeiras. Não é para escolher entre os dois (essa decisão já está tomada), mas para documentar no TCC quanto do desempenho depende do pressuposto sobre as propinas.

### Passo 6 — Níveis de risco? (proposta, não decisão)
O handoff proíbe inventar limiares "baixo/médio/alto". Se o sistema precisar de níveis, apresentamos uma **proposta** com base nas probabilidades e nos números do teste, por exemplo quantos estudantes ficariam em cada nível e que % deles abandona de facto. A decisão final cabe a ti e à orientadora.

## 3. O que vais receber

- `notebooks/04_model_evaluation.ipynb`, explicado passo a passo.
- `reports/final_metrics.json`, com as métricas finais e os intervalos de confiança.
- Gráficos: matriz de confusão, curva precision-recall, curva ROC e curva de calibração.
- `docs/model-evaluation.md`, em português: resultados, o que significam na prática (ex.: "de cada 100 estudantes sinalizados, X abandonaram"), o compromisso entre falsos negativos e falsos positivos, e as limitações.

## 4. O que **não** faz parte da Fase 4

- Mudar o modelo depois de ver o teste.
- Explicar previsões individuais e analisar a equidade por grupos (género, idade...). Isso é a Fase 5.
- Exportar o modelo para a aplicação. Isso é a Fase 6.

## 5. Perguntas para ti

1. A meta de **recall de 80 %** para o limiar parece-te bem, ou preferes outra (85 %, 90 %)?
2. O sistema vai mostrar ao responsável académico a **percentagem de risco** ou apenas **sinalizado / não sinalizado**? (Se for a percentagem, a calibração passa a ser obrigatória.)
