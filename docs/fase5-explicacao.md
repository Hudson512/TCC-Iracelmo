# Fase 5 — Explicabilidade e uso responsável (explicação para iniciantes)

**Modelo:** o da Fase 4 (Regressão Logística calibrada, cenário B com variáveis financeiras, limiar 0,339).
**Nesta fase o modelo não muda.** Só tentamos perceber **porque** prevê o que prevê e **se trata todos os grupos de estudantes de forma igual**.

---

## 1. Porque é que isto importa?

Um responsável académico não deve receber só "risco 72 %". Precisa de saber **o que pesa** nesse valor (ex.: "aprovou só 2 de 6 unidades no 1.º semestre") para decidir se e como intervir. É o que pede o requisito **RNF09 (explicabilidade)**.

Também temos de verificar que o modelo não funciona pior para certos grupos (por exemplo, falhar mais estudantes de um género do que de outro). Um sistema que apoia decisões sobre pessoas tem de ser justo e transparente.

## 2. O que vamos fazer

### 2.1 Factores globais: o que pesa mais no modelo, em geral
**Importância por permutação:** baralhamos aleatoriamente uma coluna no conjunto de teste (por exemplo, a nota de admissão) e vemos quanto o desempenho piora.
- Se piora muito, o modelo depende bastante dessa coluna.
- Se não muda, a coluna quase não é usada.

A vantagem é funcionar com **qualquer** modelo e trabalhar sobre as colunas originais (ex.: "Curso" como um todo, não 17 colunas one-hot). Repetimos 10 vezes para ter uma margem de variação.

### 2.2 Explicação individual: porque é que *este* estudante tem risco alto
Para a Regressão Logística, a previsão é uma soma de contribuições: cada atributo empurra o risco para cima ou para baixo em relação a um estudante "médio". Calculamos essas contribuições exactamente, sem aproximações (é o mesmo que o SHAP calcularia para um modelo linear, por isso não é preciso instalar o SHAP).

Resultado: uma função `explicar(estudante)` que devolve os **principais factores** de cada previsão, por exemplo:
> Risco 81 %. Aumentam o risco: propinas em atraso, 1 de 6 unidades aprovadas. Diminuem o risco: bolseiro.

Esta função será usada na Fase 6 para a aplicação web mostrar os factores ao lado da percentagem.

**Atenção:** são **factores associados** à previsão, não causas. "Propinas em atraso" estar associado ao abandono não quer dizer que pagar as propinas evitaria o abandono.

### 2.3 Equidade: o modelo funciona igual para todos os grupos?
No conjunto de teste, dividimos os estudantes por grupos e calculamos, para cada um:
- **Recall:** dos que abandonaram, quantos o modelo apanhou. Se for muito mais baixo num grupo, esse grupo fica sem acompanhamento.
- **Taxa de falsos alarmes:** dos que não abandonaram, quantos foram sinalizados. Se for muito mais alta num grupo, esse grupo é "perseguido" sem razão.
- **Precision** e **calibração** (o risco previsto bate certo com a realidade nesse grupo?).

Grupos analisados: género, idade na matrícula (≤ 20, 21–25, > 25), estado civil (solteiro vs outros), deslocado, bolseiro e devedor.
**Cuidado com grupos pequenos:** grupos com poucos estudantes (por exemplo nacionalidades estrangeiras ou necessidades educativas especiais, com cerca de 10 a 20 no teste) dão números instáveis e podem expor pessoas. Não são reportados individualmente. Mostramos também intervalos de confiança, para não tirar conclusões de diferenças que podem ser acaso.

### 2.4 Teste sem atributos demográficos
Treinamos o mesmo modelo **sem** género, idade, estado civil, nacionalidade e dados dos pais, e vemos quanto se perde. Se a perda for pequena, é um argumento forte para os retirar no sistema real. Isto é **informação para decidir**, não muda já o modelo.

## 3. O que vais receber

- `notebooks/05_explainability_fairness.ipynb`, explicado passo a passo.
- `src/models/explain.py`, com a função de explicação individual (testada).
- Gráficos: importância dos atributos, exemplo de explicação individual, desempenho por grupos.
- `docs/limitations-and-responsible-use.md`: factores do modelo, resultados de equidade, limitações e regras de uso responsável para o sistema (o modelo apoia a decisão, não decide).

## 4. O que fica para ti decidir depois

1. Se o teste da secção 2.4 mostrar pouca perda, retiramos os atributos demográficos do modelo final?
2. Se algum grupo tiver recall claramente mais baixo, que medida preferes (aceitar e documentar, ou ajustar)?
