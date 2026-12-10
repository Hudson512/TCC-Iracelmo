# Fase 5 — Explicabilidade, equidade, limitações e uso responsável

**Data:** 2026-12-09. **Notebook:** `notebooks/05_explainability_fairness.ipynb`. **Código:** `src/models/explain.py`.
**Modelo analisado:** o modelo final da Fase 4 (Regressão Logística calibrada, cenário B com financeiras, limiar 0,339). Nesta fase o modelo **não foi alterado**. O conjunto de teste foi usado só para análise.

Todos os factores descritos são **associações estatísticas, não causas**.

---

## 1. Que factores pesam no modelo (visão global)

**Importância por permutação no teste:** quanto cai a PR-AUC (0,864) quando se baralha cada factor. Os atributos do 1.º semestre foram baralhados em conjunto.

| Factor | Queda da PR-AUC |
|---|---|
| **Desempenho no 1.º semestre** (aprovadas, inscritas, avaliações, notas) | **0,344** |
| **Propinas em dia** (`Tuition fees up to date`) | **0,072** |
| Curso | 0,020 |
| Taxa de desemprego do ano de entrada | 0,013 |
| Género | 0,008 |
| Idade na matrícula | 0,008 |
| Modo de candidatura | 0,007 |
| Restantes | < 0,007 cada |

**Leitura:**
- O modelo assenta sobretudo no **desempenho do 1.º semestre**. Sem ele, a PR-AUC cairia para cerca de 0,52.
- O segundo factor é o **estado das propinas**. É exactamente a variável cujo momento de registo não está documentado (ver Fase 3 e 4). O modelo depende dela de forma significativa.
- Os atributos demográficos (género, idade, pais) têm um peso **pequeno** individualmente.
- A *taxa de desemprego* aparece com algum peso. Como é igual para todos os estudantes do mesmo ano de entrada, funciona como um indicador indirecto do **ano/coorte**. Isto merece cautela: para estudantes de anos futuros, este efeito pode não se manter.

Gráfico: `reports/figures/10_importancia_permutacao.png`.

## 2. Explicação individual de cada previsão

`LinearExplainer.explain(estudante)` devolve o risco e os principais factores que o aumentam ou diminuem. As contribuições são **exactas** para a Regressão Logística: equivalem ao SHAP de um modelo linear e a sua soma reproduz a previsão. Isto está verificado num teste automático.

Exemplo real do teste (estudante com risco de 98 %):
> ↑ Desempenho no 1.º semestre: 1 aprovada de 6 inscritas, nota média 11,0
> ↑ Propinas em dia: não
> ↓ Curso: 8014

**Decisão de desenho:** os atributos do 1.º semestre são apresentados como **um só factor**. Explicados separadamente, os pesos compensavam-se entre si (por exemplo, "sem nota" aparecia a *diminuir* o risco de um aluno sem aprovações), o que confundiria o utilizador.

Esta função será usada na Fase 6 para a aplicação mostrar os factores ao lado da percentagem (RNF09).
Gráfico: `reports/figures/11_explicacoes_individuais.png`.

## 3. Equidade: o modelo funciona igual para todos?

Desempenho por grupo no teste, com o limiar 0,339. *Recall* = Dropouts apanhados; *falsos alarmes* = % de não-Dropouts sinalizados.

| Grupo | n | % Dropout real | % risco médio previsto | Recall (IC 95 %) | Falsos alarmes |
|---|---|---|---|---|---|
| Feminino | 570 | 24,4 | 25,6 | **0,72** (0,64–0,79) | 0,11 |
| Masculino | 315 | 46,0 | 43,1 | **0,83** (0,77–0,89) | 0,17 |
| Idade ≤ 20 | 490 | 21,8 | 23,1 | 0,72 (0,64–0,80) | 0,10 |
| Idade 21–25 | 180 | 32,2 | 33,2 | 0,78 (0,67–0,86) | 0,16 |
| Idade > 25 | 215 | 55,3 | 50,7 | 0,83 (0,76–0,90) | 0,20 |
| Solteiro | 775 | 30,5 | 30,2 | 0,77 (0,72–0,83) | 0,12 |
| Outro estado civil | 110 | 43,6 | 43,5 | 0,81 (0,67–0,92) | 0,23 |
| Deslocado | 484 | 27,9 | 29,1 | 0,75 (0,67–0,81) | 0,12 |
| Não deslocado | 401 | 37,2 | 35,2 | 0,81 (0,74–0,87) | 0,14 |
| **Bolseiro** | 205 | 9,3 | 12,8 | **0,47** (0,26–0,68) | 0,05 |
| Não bolseiro | 680 | 39,0 | 37,6 | 0,80 (0,75–0,85) | 0,16 |
| Devedor | 114 | 55,3 | 56,0 | 0,95 (0,89–1,00) | **0,29** |
| Não devedor | 771 | 28,7 | 28,3 | 0,73 (0,67–0,79) | 0,11 |

Não reportados, por terem poucos estudantes (números instáveis e risco de identificação): nacionalidades diferentes do código 1 (24 no teste) e estudantes com necessidades educativas especiais. Códigos segundo a ficha UCI: Gender 1 = masculino, 0 = feminino.

**O que se vê:**
1. **A calibração é boa em todos os grupos.** O risco médio previsto bate certo com a taxa real de abandono em cada grupo. As percentagens mostradas são tão credíveis para mulheres como para homens.
2. **O recall é mais baixo nos grupos onde o abandono é menos frequente**: mulheres (0,72 contra 0,83), estudantes mais novos e, sobretudo, **bolseiros** (0,47: o modelo apanha menos de metade dos bolseiros que abandonam). É um efeito conhecido de usar um único limiar sobre probabilidades calibradas: num grupo com risco de base baixo, menos estudantes ultrapassam o limiar.
3. **Devedores** são quase todos apanhados (0,95), mas com muitos falsos alarmes (29 %). Quem não abandonou e é devedor tem grande probabilidade de ser sinalizado.
4. Os intervalos de confiança dos grupos de género quase não se sobrepõem. A diferença é **provavelmente real**, não acaso. No grupo dos bolseiros, só há 19 Dropouts no teste, por isso o valor é muito incerto.

Gráfico: `reports/figures/12_equidade_grupos.png`.

## 4. E se retirarmos os atributos demográficos?

O mesmo modelo foi treinado **sem** género, idade, estado civil, nacionalidade, necessidades especiais e habilitações/profissões dos pais. A calibração e o limiar (0,311) foram escolhidos no treino.

| Métrica (teste) | Com demográficos | Sem demográficos |
|---|---|---|
| PR-AUC | 0,864 | 0,854 |
| ROC-AUC | 0,905 | 0,901 |
| Recall de Dropout | 0,778 | 0,796 |
| Precision de Dropout | 0,744 | 0,713 |
| Falsos alarmes | 76 | 91 |
| Recall feminino / masculino | 0,72 / 0,83 | 0,74 / 0,85 |

**Leitura:**
- A perda é **pequena** (−0,01 de PR-AUC; 15 falsos alarmes a mais em 885 estudantes).
- Retirar o género **não elimina** a diferença de recall entre géneros. Essa diferença vem de outros atributos associados ao género (curso, desempenho), não do atributo em si.
- Um modelo sem atributos demográficos é mais fácil de defender, ética e legalmente: a previsão não usa directamente o género, a idade ou a família do estudante.

## 5. Limitações (para o capítulo de discussão do TCC)

1. **Generalização:** os dados são de uma única instituição portuguesa (IP Portalegre, 2008–2019). Não há garantia de que os padrões se apliquem à INSUTEC ou a Angola. Antes de qualquer uso real, o modelo teria de ser reavaliado e recalibrado com dados locais.
2. **Variáveis financeiras:** o 2.º factor mais importante (propinas em dia) tem momento de registo desconhecido. Se foi registado no fim do percurso, parte do desempenho é *leakage*. Sem as variáveis financeiras, a PR-AUC no teste desce de 0,864 para 0,828 (Fase 4).
3. **Efeito de coorte:** a taxa de desemprego funciona como proxy do ano de entrada, e não houve validação temporal (o ficheiro não tem ano). O desempenho em coortes futuras pode ser inferior.
4. **Equidade:** o recall é menor para mulheres, estudantes mais novos e bolseiros. Estes grupos têm maior probabilidade de não serem sinalizados quando estão em risco.
5. **Grupos pequenos** (nacionalidades estrangeiras, necessidades especiais) não puderam ser avaliados.
6. **Associação não é causa:** os factores explicam a previsão, não as razões do abandono.
7. **Dimensão do teste:** 885 estudantes, com intervalos de confiança de ± 4 a 5 pontos nas métricas globais e mais largos por grupo.

## 6. Regras de uso responsável para o sistema

1. **Apoio, não decisão (RF14, RNF12).** A percentagem de risco é uma indicação para um responsável académico analisar. Nunca pode desencadear automaticamente sanções, cancelamentos ou qualquer decisão sobre o estudante.
2. **Mostrar sempre o contexto.** A aplicação deve mostrar a percentagem **junto com os principais factores** e uma nota fixa: "Previsão indicativa baseada em dados históricos; deve ser interpretada por um responsável académico."
3. **Atenção a quem não é sinalizado.** Como o recall é menor para mulheres, estudantes mais novos e bolseiros, um risco baixo não significa ausência de risco. O sistema não deve substituir outros canais de acompanhamento.
4. **Intervenções de apoio, não punitivas.** A sinalização deve levar a medidas de apoio (tutoria, apoio social, orientação) e não a consequências negativas.
5. **Privacidade (RNF02).** Acesso só para responsáveis autorizados. Não mostrar dados individuais em relatórios agregados nem grupos pequenos.
6. **Reavaliação periódica.** Com dados da INSUTEC: recalibrar, reavaliar o desempenho global e por grupo, e rever o limiar.
7. **Transparência com os estudantes.** Os estudantes devem saber que existe um sistema de sinalização, que dados usa e para que serve.

## 7. Decisões em aberto

1. ~~Retirar os atributos demográficos do modelo final?~~ **Decidido (Hudson, 2026-12-09): sim.** O modelo exportado na Fase 6 é a Regressão Logística calibrada (sigmoid) com o conjunto `B_sem_demograficos` e limiar 0,311 (escolhido no treino). No teste: PR-AUC 0,854, recall 0,796, precision 0,713. Nota de transparência: esta decisão foi tomada depois de ver os resultados no teste das duas versões. Como a escolha não se baseou em ganhar desempenho (a versão escolhida é ligeiramente pior), o risco de optimismo é baixo, mas deve ser mencionado no TCC.
2. Como tratar a diferença de recall entre grupos: documentar e mitigar com as regras da secção 6 (recomendado), ou testar limiares diferentes por grupo. Esta segunda opção é tecnicamente possível, mas usaria directamente atributos sensíveis para decidir, o que levanta outros problemas.
