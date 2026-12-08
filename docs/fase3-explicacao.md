# Fase 3 — Treinar e comparar modelos (explicação para iniciantes)

**Estado:** plano, ainda **não executado**. Aguarda aprovação.
Este documento explica o que vai ser feito, porquê, e o que vais receber no fim.

---

## 1. O que é "treinar um modelo"?

Temos 3.539 estudantes de treino. Para cada um sabemos os atributos (curso, idade, notas do 1.º semestre, etc.) e o resultado (abandonou ou não).

Treinar é dar estes exemplos a um **algoritmo**, que procura uma regra do tipo "quando os atributos são assim, a probabilidade de abandono é X". O resultado desse processo é o **modelo**: uma função que recebe os atributos de um estudante novo e devolve uma probabilidade de abandono (por exemplo 0,73 = 73 %).

Na Fase 3 vamos treinar **vários algoritmos diferentes** e ver qual aprende a regra mais útil, sem tocar no conjunto de teste.

## 2. Os modelos que vamos comparar

Do mais simples ao mais complexo:

| Modelo | Como funciona, em poucas palavras | Porque está na lista |
|---|---|---|
| **DummyClassifier** | Não olha para os atributos. Prevê sempre a classe mais comum ou probabilidades iguais às proporções (32 % Dropout para todos). | É a **linha de base**. Qualquer modelo real tem de ser claramente melhor do que isto, senão não aprendeu nada. |
| **Regressão Logística** | Dá um peso a cada atributo (positivo aumenta o risco, negativo diminui), soma tudo e converte numa probabilidade. | Simples, rápida e **fácil de explicar**: os pesos mostram que factores estão associados ao risco (RNF09). |
| **Árvore de Decisão** | Faz uma sequência de perguntas: "aprovou menos de 3 unidades?", "tem propinas em dia?"... e chega a uma folha com uma probabilidade. | Muito intuitiva, dá para desenhar no TCC. Tende a "decorar" os dados (*overfitting*) se ficar muito funda, por isso limitamos a profundidade. |
| **Random Forest** | Treina centenas de árvores, cada uma com uma amostra diferente dos dados, e faz a média das respostas. | Normalmente mais precisa e estável do que uma árvore sozinha. Menos fácil de explicar. |
| **HistGradientBoosting** | Treina árvores em sequência; cada nova árvore tenta corrigir os erros das anteriores. | Costuma ser dos melhores em dados em tabela. Já vem no scikit-learn, sem instalar nada extra. |

Não sabemos à partida qual vai ganhar. O handoff pede explicitamente para não assumir isso.
Não vamos usar XGBoost/LightGBM/CatBoost: dão ganhos pequenos neste tipo de dataset e acrescentam dependências; só os consideramos se os resultados o justificarem.

## 3. Como comparamos de forma justa: validação cruzada

Se treinássemos e avaliássemos com os mesmos estudantes, o modelo ia parecer melhor do que é (é como um aluno que viu as perguntas do exame antes). E não podemos usar o teste, que fica guardado para o fim.

A solução é a **validação cruzada estratificada com 5 partes (5-fold)**:

1. Dividimos os 3.539 estudantes de treino em 5 grupos com as mesmas proporções de classes.
2. Treinamos com 4 grupos e avaliamos no 5.º.
3. Repetimos 5 vezes, trocando o grupo de avaliação.
4. Ficamos com 5 resultados por modelo; reportamos a **média** e o **desvio-padrão** (quanto varia).

O pré-processamento da Fase 2 está dentro de um `Pipeline`, por isso em cada uma das 5 voltas é recalculado só com os 4 grupos de treino. Assim não há fuga de informação nem aqui.

## 4. Como medimos "melhor": as métricas

Não chega a **accuracy** (percentagem de acertos). Um modelo que diz "ninguém abandona" acerta 68 % das vezes e é inútil. Por isso olhamos para:

| Métrica | Pergunta a que responde | Porque importa aqui |
|---|---|---|
| **Recall de Dropout** (sensibilidade) | Dos estudantes que realmente abandonaram, quantos o modelo sinalizou? | Um estudante em risco que não é sinalizado não recebe acompanhamento. É a métrica mais importante. |
| **Precision de Dropout** | Dos estudantes que o modelo sinalizou, quantos abandonaram mesmo? | Sinalizar demasiados estudantes sem risco gasta o tempo dos responsáveis. |
| **F1 de Dropout** | Equilíbrio entre recall e precision. | Uma só medida para comparar. |
| **PR-AUC** | Qualidade do modelo em todos os limiares possíveis, focada na classe Dropout. | Não depende de escolher já um limiar. |
| **ROC-AUC** | Probabilidade de o modelo dar mais risco a um estudante que abandona do que a um que não abandona. | Métrica clássica, fácil de comparar com a literatura. |
| **Balanced accuracy** | Accuracy que dá o mesmo peso às duas classes. | Não é enganada pelo desequilíbrio. |
| **Brier score** | Quão próximas da realidade estão as probabilidades. | O sistema vai mostrar um *risco*, por isso as probabilidades têm de ser credíveis. |

**O compromisso falso negativo vs falso positivo.** Se baixarmos a exigência para sinalizar (ex.: sinalizar a partir de 30 % de risco), apanhamos mais estudantes em risco (mais recall) mas também mais "falsos alarmes" (menos precision). A Fase 3 mostra este compromisso; a escolha do limiar fica para a Fase 4 e deve ser validada com a orientadora.

## 5. O desequilíbrio de classes

Só 32 % são Dropout. Muitos algoritmos tendem a favorecer a classe maioritária. Vamos testar `class_weight="balanced"`, que faz o algoritmo dar mais importância aos erros na classe Dropout. É simples e não cria dados artificiais.
Não vamos usar SMOTE (criar estudantes sintéticos) nesta fase; se for necessário, só seria aplicado dentro dos folds de treino.

## 6. Ajuste de hiperparâmetros

Cada algoritmo tem "botões" (hiperparâmetros), como a profundidade máxima da árvore ou o número de árvores da floresta. Vamos testar um conjunto pequeno de combinações razoáveis para cada modelo, sempre com a validação cruzada do ponto 3, e escolher a combinação com melhor **PR-AUC** de Dropout. Mantemos a busca pequena para o trabalho ser rápido de reproduzir e fácil de descrever no TCC.

## 7. O que vamos correr, no concreto

- 5 modelos × 3 conjuntos de atributos (`B`, `B_sem_financeiras`, `A`) para o **target binário**.
- Os mesmos modelos com o conjunto `B` para o **target de 3 classes** (análise complementar; métricas: macro F1, F1 por classe, balanced accuracy).
- Tudo com 5-fold estratificado e `random_state` fixo.

## 8. O que vais receber

- `notebooks/03_model_training.ipynb` com tudo explicado passo a passo.
- `reports/model-comparison.csv`: uma linha por modelo/conjunto, com a média e o desvio de cada métrica.
- Gráficos: comparação de modelos e curvas precision-recall.
- `docs/model-selection.md`: que modelo recomendamos e porquê, em português, incluindo:
  - quanto se ganha com o 1.º semestre (B vs A);
  - quanto o modelo depende das variáveis financeiras (B vs B_sem_financeiras);
  - o modelo candidato que segue para a avaliação final.
- `src/models/`: código de treino reutilizável.

## 9. O que **não** faz parte da Fase 3

- Não usamos o conjunto de teste. Isso é a Fase 4 (avaliação final, matriz de confusão, escolha do limiar, calibração).
- Não definimos ainda níveis "baixo/médio/alto".
- Não explicamos previsões individuais (SHAP, equidade por grupos). Isso é a Fase 5.

## 10. Perguntas que podes levar à orientadora

1. Para o sistema, é pior **não sinalizar** um estudante que vai abandonar ou **sinalizar** um que não ia abandonar? (Define se damos mais peso ao recall ou à precision.)
2. Se o modelo sem variáveis financeiras for só um pouco pior, preferimos o mais seguro (sem financeiras)?
3. Preferimos um modelo mais simples e explicável (Regressão Logística / Árvore) mesmo que seja ligeiramente menos preciso?
