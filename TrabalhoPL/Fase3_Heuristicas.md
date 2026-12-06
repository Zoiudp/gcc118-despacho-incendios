# GCC118 — Programação Matemática · Trabalho Prático
## Fase 3 — Métodos heurísticos e comparação com o exato

**Discente:** Rodrigo Marques Duarte · **Matrícula:** 2026160164 · **Data:** 22/11/2026
**Modalidade:** Opção A (problema real com dados públicos), trabalho individual vinculado ao tema de mestrado.
**Código:** `wildfire/heuristics/ea/` (métodos), `wildfire/experiments/` (campanhas), `data/rl_data/` (resultados).

---

## Resumo

Na Fase 2, o modelo exato só terminou em tempo razoável com até 16 posições de
ataque, enquanto uma instância real tem de 27 a 156. Nesta fase implementamos
uma heurística construtiva, uma busca local e uma meta-heurística, o GRASP.
Comparamos esses métodos com o exato de duas formas. Sobre as mesmas 16
posições, o exato fornece um limite. Sobre todas as posições, só é possível
comparar um método com outro.

Os principais resultados foram:

- Sobre as 16 posições, o GRASP com 3 s chega ao melhor plano viável conhecido
  nas 8 instâncias. A construtiva chega em 6 das 8, em 0,13 s, e no pior caso
  fica a 2,78% do limite.
- O valor do exato é um limite inferior, e não necessariamente o valor de um
  plano executável. Em 2 das 8 instâncias, o plano que o *solver* devolve com
  otimalidade provada é rejeitado pelo nosso avaliador. O problema já existia
  na Fase 2 e é corrigido na Seção 9.
- Com todas as posições, nenhum par de métodos se distingue estatisticamente
  em 16 instâncias. Quando há diferença, ela aparece em poucas instâncias.
- A busca local estava subdimensionada. Com mais sorteios por vizinhança, ela
  passa a ser o método que mais vezes encontra o melhor valor, em cerca de um
  quarto do tempo do GRASP.
- Calibramos os parâmetros do GRASP com o SMAC3. Em 150 instâncias de teste, a
  versão calibrada evita mais fogo que a original em 37 e menos em 16.

---

## 1. Como as heurísticas representam um plano

Baseado em Alvelos, Marto e Mendes (2026), o modelo da Fase 2 decide a rota de
cada unidade e os ataques ao longo dela. O plano tem de respeitar restrições de
propagação do fogo, de rota, de janela de ataque e de segurança. As heurísticas
trabalham com um objeto mais simples: para cada unidade, a lista ordenada das
posições que ela vai atacar.

Dois componentes ligam essa lista ao modelo. O **decodificador**
(`heuristics/ea/solution.py`) transforma as listas num plano viável: avalia o
plano, encontra o ataque que viola alguma restrição, retira-o e repete. Como
todas as restrições ficam nele, os operadores das heurísticas não precisam
saber nada sobre tempo, fogo ou segurança. O **avaliador** (`core/ea_model.py`)
calcula os objetivos: propaga o fogo com os atrasos causados pelos ataques, soma
os tempos de rota e confere janelas e segurança. Como o plano do *solver* passa
pelo mesmo avaliador, o exato e as heurísticas cabem na mesma tabela.

Dois planos são comparados como no modelo, em ordem lexicográfica: primeiro o
peso queimado $Z_1$, depois o custo das unidades acionadas e, por último, a
duração das rotas. A unidade de trabalho de todos os métodos é a avaliação, que
custa uma propagação do fogo mais os caminhos mínimos das pernas da rota.

---

## 2. Os métodos

As Figuras 1 a 4 mostram cada método agindo sobre a mesma instância da
campanha, o foco 53462. Ela tem 78 células, das quais 29 queimam em 360 min sem
despacho, 38 posições candidatas e as 3 unidades do cenário. Como todas as
células têm peso 1, $Z_1$ é o número de células que queimam. No modelo, um
ataque não apaga o fogo: ele atrasa em 180 min a propagação a partir das
células que cobre, num raio de 1,7 km. Uma célula é salva quando, com esses
atrasos, o fogo só chegaria a ela depois de 360 min.

**Construtiva por arrependimento.** A cada passo, uma gulosa comum insere o
ataque que mais reduz $Z_1$. Com isso, pode gastar cedo uma unidade que faria
mais falta em outro lugar. A inserção por arrependimento (*regret*) escolhe a
posição que mais perderia se não fosse inserida agora. Para cada posição livre,
testamos sua inserção no fim da rota de cada unidade que ainda tem ataques
disponíveis. O arrependimento é a diferença entre a segunda melhor inserção e a
melhor. Inserimos a posição de maior arrependimento e paramos quando nenhuma
inserção melhora o plano. Com 3 unidades e até 3 ataques por unidade, são no
máximo 9 passos. Nas instâncias reais, a construção leva 1,3 s na mediana.

Na Figura 1, só 3 das 38 candidatas reduzem $Z_1$ sozinhas no primeiro passo.
Nos dois passos o arrependimento é zero, porque as duas unidades diretas dariam
o mesmo $Z_1$, e o desempate escolhe a inserção que mais reduz $Z_1$. Depois do
segundo ataque nenhuma candidata melhora o plano, e a construtiva para em
$Z_1 = 23$. Ela para com 2 dos 9 ataques possíveis: o que a detém é a falta de
melhora, não a capacidade das unidades.

![](../figures/artigo/fase3_ilustra_construtiva.png)

*Figura 1. A construtiva no foco 53462. Cinza: células que queimam até 360 min;
hachurado: células salvas pelo plano; anel: o ataque inserido no passo. Pontos
cheios: candidatas que ainda melhoram o plano. O número no ataque é a ordem na
rota da unidade, e o quadrado é o posto de onde ela sai.*

**Busca local.** Parte do plano da construtiva e faz uma descida em vizinhanças
variáveis (VND). São sete vizinhanças, das mais baratas às mais caras: mover um
ataque dentro da própria rota, trocar ataques entre rotas, passar um ataque para
outra rota, inverter um trecho da rota, trocar a posição por outra que cubra a
mesma célula, retirar um ataque e inserir uma posição livre. Ao achar uma
melhora, a busca volta à primeira vizinhança. Quando uma vizinhança se esgota,
passa à seguinte. As vizinhanças não são percorridas por inteiro: em cada uma,
sorteamos até 12 vizinhos antes de desistir. Esse detalhe vai pesar nos
resultados (Seção 6).

A Figura 2 mostra a busca local com 200 sorteios, a partir do plano da
construtiva. Na primeira passagem, as seis primeiras vizinhanças não acham
melhora. A sétima, inserir posição, acha no 56º sorteio: a unidade 2 ganha um
ataque antes do que já tinha, e $Z_1$ cai de 23 para 22. A busca volta à
primeira vizinhança, percorre as sete sem melhora e para. Foram 2.656 sorteios
para salvar uma célula a mais.

![](../figures/artigo/fase3_ilustra_busca_local.png)

*Figura 2. A busca local, com 200 sorteios por vizinhança, no foco 53462. Acima,
o plano antes e depois da única melhora; o anel marca a posição inserida.
Abaixo, a ordem em que as vizinhanças foram visitadas. Cada linha é uma
passagem, que recomeça da primeira vizinhança depois de uma melhora.*

**GRASP.** Escolhemos o GRASP como meta-heurística porque ele combina as duas
peças anteriores. Até o tempo acabar, ele repete uma construção aleatorizada
seguida da mesma busca local. Na construção, em vez de inserir sempre a posição
de maior arrependimento, sorteamos uma entre as que estão a uma fração
$\alpha = 0{,}3$ da melhor. Cada iteração custa uma construção inteira. O GRASP
não parte do plano da construtiva.

A Figura 3 mostra 20 s de GRASP no mesmo foco, com a configuração original. Em
47 iterações, a construção aleatorizada deu $Z_1 = 23$ em 43 e $Z_1 = 22$ em 4,
e a busca local levou 8 delas de 23 para 22. O valor quase não muda, mas o
plano muda: saíram 39 planos diferentes, e 11 acionam a unidade indireta, que a
construtiva não usa nesta instância. O melhor valor, 22, aparece já na primeira
iteração. Aqui a diversificação não supera a busca local com 200 sorteios, que
chega ao mesmo 22.

![](../figures/artigo/fase3_ilustra_grasp.png)

*Figura 3. O GRASP no foco 53462 ($\alpha = 0{,}3$, 12 sorteios por vizinhança,
20 s, semente 0). Acima, cada iteração: círculo vazado é a construção
aleatorizada, cheio é o resultado da busca local, e a linha preta é o melhor
plano encontrado até ali. Abaixo, três iterações com planos diferentes.*

**Exato.** É o modelo da Fase 2, resolvido pelo SCIP. Ele só termina em tempo
razoável sobre um recorte de 16 posições, as de maior ganho isolado, e por isso
é comparado com as heurísticas de duas formas (Seção 3). Na Figura 4, sobre as
16 posições, o exato termina com $Z_1 = 25$, o limite da Seção 4, e com um
plano que o avaliador aceita. A busca local, com as 38 candidatas, chega a 22
usando duas posições que ficaram fora do recorte. O SCIP minimiza só $Z_1$, e
entre planos com o mesmo $Z_1$ fica com qualquer um. Aqui ele mandou a unidade
2, que vem de longe, quando a unidade 1, ao lado, daria o mesmo $Z_1$ com rota
de 183 min em vez de 235.

![](../figures/artigo/fase3_ilustra_exato.png)

*Figura 4. O exato e o recorte no foco 53462. Losangos: as 16 posições do
recorte. À esquerda, o plano do exato sobre elas; à direita, o plano da busca
local com todas as candidatas, com anel nos ataques fora do recorte.*

O código traz ainda duas outras meta-heurísticas, ALNS e busca em feixe, que
usamos no artigo do mestrado. Elas ficam fora deste relatório, que segue o
enunciado: uma construtiva, uma busca local e uma meta-heurística.

Como o GRASP para por tempo de relógio, o tempo dele nas tabelas é o orçamento
que recebeu. Os parâmetros acima, escolhidos à mão, são os usados nas Seções 4
a 6, e a Seção 7 os calibra.

---

## 3. Como comparamos

| aspecto | escolha |
|---|---|
| instâncias | sorteadas com a semente da Fase 2; as 8 primeiras são as mesmas daquela fase |
| regime A | 8 instâncias; exato e heurísticas sobre as mesmas 16 posições, as de maior ganho isolado |
| regime B | 16 instâncias; heurísticas sobre todas as posições candidatas (de 27 a 156, mediana 89) |
| cenário | 2 unidades de ataque direto e 1 de indireto, até 3 ataques por unidade, horizonte de 360 min, vento de 12 m/s, propagação dobrada |
| exato | SCIP 8, limite de 60 s |
| orçamento do GRASP | regime A: 1, 3 e 10 s; regime B: 5 e 20 s |
| sementes | regime A: uma, e três na busca local com 200 sorteios; regime B: três nas buscas locais e no GRASP com 20 s, uma no GRASP com 5 s |

Comparar um regime com o outro (heurística com todas as posições contra exato
com 16) mede o efeito do recorte, e não a qualidade de um método. Fazemos essa
comparação uma única vez, na Seção 8.

O orçamento de 20 s no regime B veio de um ensaio feito antes da campanha. Com
5 s, o GRASP ficou pior que a construtiva (34 e 36 contra 32). Com 129
candidatas, cada construção leva 3,3 s, e por isso ele mal completava duas
iterações.

O **fogo evitado** é a fração do peso que queimaria sem despacho e que o plano
poupa, $(Z_1^{\text{vazio}} - Z_1)/Z_1^{\text{vazio}}$. Resumimos essa medida
pela mediana por instância. Métodos com três sementes entram, em cada
instância, com a mediana das três. As comparações entre métodos usam a diferença
pareada por instância, com teste de Wilcoxon e correção de Holm. Todas as 240
execuções de heurística produziram planos viáveis.

Antes de rodar, listamos situações que indicariam erro: uma heurística abaixo do
ótimo do exato; um plano do regime A usando posição fora das 16; a busca local
terminando pior que a construtiva da qual parte; e, nas instâncias comuns, o
melhor valor do regime B pior que o do regime A. Nenhuma ocorreu. Faltou na
lista conferir se o avaliador aceita o plano do exato. A revisão deste
relatório fez essa conferência e encontrou o problema descrito a seguir.

---

## 4. Regime A: as mesmas 16 posições para todos

Com 16 posições, o modelo tem 953 variáveis e 3.652 restrições na mediana. Como
na Fase 2, o SCIP prova a otimalidade nas 8 instâncias, em 1,51 s na mediana
(de 0,56 a 14,05 s).

O avaliador, porém, aceita o plano do *solver* em apenas 6 das 8 instâncias. No
foco 46412, a caminho do primeiro ataque, a unidade passa por dois nós da
estrada junto à célula de ignição 40 min depois de o fogo chegar ali. O modelo
não escreve a restrição de segurança para o trecho entre o posto e o primeiro
ataque. No foco 7290, a unidade chega ao segundo ataque aos 120,5 min, quando o
fogo já está na célula desde os 102,5. No modelo, a chegada do fogo a uma
célula só é limitada por cima pelo caminho mínimo. O *solver* pode então
declará-la mais cedo do que ela acontece e liberar a unidade antes da hora. Os
autores do modelo observam que as chegadas calculadas por ele podem não
corresponder ao caminho mínimo, e por isso as recalculam depois de resolver
(Alvelos, Marto e Mendes, 2025).

Com essas duas lacunas, o modelo aceita todo plano que o avaliador aceita, e
também alguns que ele rejeita. Funciona, portanto, como uma relaxação: seu
valor ótimo é um limite inferior para o problema real sobre as mesmas posições.
Isso é uma hipótese apoiada pelos dados, e não uma demonstração. Em nenhuma
instância um plano viável de heurística ficou abaixo desse valor. Quando o
plano do *solver* é inviável, nós o passamos pelo decodificador, que retira o
ataque problemático e devolve um plano utilizável.

Chamamos um plano de ótimo quando ele é viável e atinge o limite, como acontece
em 7 das 8 instâncias. No foco 46412, o limite é 37 e o melhor plano viável
conhecido vale 38. Não sabemos qual dos dois é o ótimo.

| método | tempo [s] | instâncias em que atinge o melhor plano viável conhecido | maior distância ao limite |
|---|---:|:---:|---:|
| exato (plano viável) | 1,51 | 7/8 | 2,70% |
| construtiva | 0,13 | 6/8 | 2,78% |
| construtiva + busca local, 12 sorteios | 0,20 | 6/8 | 2,78% |
| construtiva + busca local, 200 sorteios | 1,67 | 6/8 | 2,78% |
| GRASP | 1 | 7/8 | 2,78% |
| GRASP | 3 | 8/8 | 2,70% |
| GRASP | 10 | 8/8 | 2,70% |

*Tempo: mediana por instância para o exato, a construtiva e a busca local;
orçamento para o GRASP. O "exato (plano viável)" é o plano do solver quando o
avaliador o aceita, e o plano reparado quando não aceita.*

Com 3 s, o GRASP chega ao melhor plano conhecido nas 8 instâncias. A
construtiva acerta 6 das 8 em 0,13 s e, no pior caso, fica a uma unidade de
peso do limite (2,78%). A busca local não acrescenta nada aqui, nem com 12 nem
com 200 sorteios. Com só 16 posições, a construtiva provavelmente já ocupa as
que rendem. No foco 7290, o plano reparado do exato vale 38 e as heurísticas
encontram 37, o próprio limite. Nessa instância, o plano ótimo vem da
heurística, e o exato serve para certificá-lo.

---

## 5. Regime B: todas as posições candidatas

Aqui não há limite conhecido, e a medida é o fogo evitado.

| método | orçamento [s] | fogo evitado: mediana (IQR) | tempo [s] | instâncias em que é o melhor |
|---|---:|---|---:|:---:|
| construtiva | — | 16,29% (9,27–25,19) | 1,33 | 7/16 |
| construtiva + busca local, 200 sorteios | — | 19,16% (9,30–25,19) | 5,57 | 13/16 |
| GRASP | 5 | 17,45% (11,16–21,73) | 5,17 | |
| GRASP | 20 | 20,93% (11,16–25,36) | 20,38 | 11/16 |

*Última coluna: instâncias em que o método tem o menor $Z_1$, sozinho ou
empatado, entre os três comparados (construtiva, busca local com 200 sorteios e
GRASP com 20 s). Em 5 das 16, os três empatam. A busca local com 12 sorteios foi
omitida: na mediana das sementes, ela devolve o plano da construtiva em todas as
instâncias.*

![](../figures/artigo/fase3_qualidade_tempo_gcc118.png)

*Figura 5. À esquerda, o regime A: em quantas das 8 instâncias o plano de cada
método atinge o limite do exato, em função do tempo. A linha tracejada marca o
máximo possível, 7. À direita, o regime B: fogo evitado, mediana por instância,
em função do tempo. A linha liga o GRASP com orçamentos diferentes.*

Nenhum dos três pares de métodos se distingue depois da correção de Holm. O
par mais próximo é a construtiva contra a busca local com 200 sorteios: a busca
melhora a construtiva em 6 instâncias e nunca a piora, com p ajustado de 0,08.
Com 16 instâncias, isso quer dizer que não detectamos diferença, e não que os
métodos sejam equivalentes. Quando há diferença, ela se concentra em poucas
instâncias. Em cada par, os dois métodos empatam em metade ou mais delas, e a
mediana da diferença pareada é zero. Por isso as medianas da tabela variam até
4,6 pontos percentuais (de 16,29% a 20,93%) sem que nenhum teste acuse
diferença.

Há duas consequências práticas. Primeiro, o GRASP, que não parte da
construtiva, fica pior que ela em 2 das 16 instâncias, mesmo com 20 s. A busca
local, que parte dela, nunca fica. Segundo, o orçamento importa. De 5 para
20 s, a mediana do GRASP sobe de 17,45% para 20,93%.

---

## 6. A busca local estava subdimensionada

Com 12 sorteios por vizinhança, a busca local devolveu o plano da construtiva em
todas as instâncias, na mediana das sementes. Seria tentador concluir que a
construtiva já chega a um ótimo local, mas a busca só examina uma amostra de
cada vizinhança. Com 200 sorteios, ela melhora a construtiva em 6 das 16
instâncias na mediana das sementes (em 7 com pelo menos uma semente e em 3 com
todas), contra nenhuma com 12. O tempo passa de 1,46 para 5,57 s.

Com 200 sorteios, a busca local é o método que mais vezes atinge o melhor valor
entre os três (13 de 16), e gasta cerca de um quarto do tempo do GRASP. No foco
45587, uma das sementes chega a $Z_1 = 30$. Nessa instância, o GRASP com 20 s
chega a 33 nas três sementes. A vantagem sobre o GRASP, porém, não é
significativa (p = 0,67). O resultado mostra que o plano da construtiva não era
ótimo local em pelo menos 7 das 16 instâncias, e que 12 sorteios não bastavam
para perceber isso. Como o GRASP usa essa mesma busca local, ele herdava o
problema. A Seção 7 testa isso.

---

## 7. Calibração do GRASP com SMAC3

Os parâmetros da Seção 2 foram escolhidos à mão. Para que o GRASP não perdesse
por estar mal ajustado, calibramos seus parâmetros com o SMAC3 (Lindauer et al.,
2022). O SMAC ajusta uma floresta aleatória que prevê o desempenho de uma
configuração a partir das já testadas. Com essa previsão, escolhe a próxima
configuração a testar.

O treino usou 20 instâncias novas, sorteadas da mesma forma e sem nenhuma em
comum com as de teste. Em 150 execuções de 20 s, o SMAC minimizou a fração do
peso que ainda queima. Calibramos $\alpha$ e o número de sorteios da busca
local, este incluído por causa da Seção 6. A configuração original fazia parte
do ponto de partida e só seria trocada por outra que a superasse nas mesmas
instâncias.

O SMAC levou $\alpha$ de 0,30 para 0,90 e os sorteios de 12 para 32. Testamos
as duas versões nas 150 instâncias da campanha do artigo, que incluem as 16
desta fase, com semente 0 e 20 s. A versão calibrada evita mais fogo que a
original em 37 instâncias, empata em 97 e evita menos em 16. Em média, ela
evita 0,75 ponto percentual a mais por instância (IC 95% de 0,24 a 1,42, por
bootstrap). Usamos a média porque a mediana da diferença é zero. No teste de
Wilcoxon pareado, p = 0,004. Esse p já está corrigido por Holm para as três
calibrações que fizemos no projeto. As da ALNS e da busca em feixe não mudaram
o desempenho de forma mensurável.

A versão calibrada faz construções quase aleatórias e sorteia mais vizinhos na
busca local, como a Seção 6 sugeria. Nas 16 instâncias desta fase, ela é melhor
que a original em 4 e pior em 1.

Descartamos uma primeira rodada da calibração. Com outro programa pesado
aberto, a máquina estava cerca de três vezes mais lenta que na campanha de
referência. Nos mesmos 20 s, o GRASP fez menos iterações. Desde então, cada
execução começa medindo a velocidade da máquina e só prossegue se ela estiver
no máximo 25% mais lenta que na referência. Na rodada válida, a máquina ficou
20% mais lenta na calibração e 11% no teste. Conferimos também que a velocidade
da máquina não afetou a campanha desta fase. Ela reproduz a campanha de
referência em 16 das 16 instâncias na construtiva e no GRASP.

A calibração tem limites. O teste usou uma única semente, um único orçamento
(20 s) e um único teto de ataques. Os dois parâmetros mudaram juntos, e não
sabemos quanto do ganho vem de cada um. As tabelas das Seções 4 e 5 continuam
com os parâmetros originais.

---

## 8. O que o recorte de 16 posições custa

Esta é a única comparação entre conjuntos de posições diferentes. Nas 8
instâncias comuns, a mediana por instância do fogo evitado é de 11,77% para o
limite do exato sobre 16 posições, 11,20% para o melhor plano viável sobre
essas posições e 25,43% para o melhor plano com todas as candidatas. A
diferença pareada entre os dois últimos é de 15,12 pontos percentuais na
mediana. Ela aparece nas 8 instâncias, como se espera quando um conjunto de
posições contém o outro.

A diferença mede o recorte de que o exato precisa para terminar, e não a
heurística contra o exato. Esse recorte deixa de fora mais da metade do que é
possível evitar. Mesmo o limite sobre 16 posições (11,77%) fica abaixo da
metade do que as heurísticas alcançam com todas (25,43%). Na Fase 2, um recorte
de 30 posições custava 5,23 pontos, e o de 16 custa 15,12. Isso define a divisão
de trabalho para a Fase 4: o exato limita e certifica em subconjuntos, e as
heurísticas resolvem o problema no tamanho real.

---

## 9. Errata da Fase 2

O problema descrito na Seção 4 já estava nos dados da Fase 2, entregue em 03/10
e complementada em 06/11. O arquivo `mip_escada.csv` registrava, por linha, se o
avaliador aceitava o plano do *solver*, mas não lemos essa coluna. Em 11 das 56
execuções, de 3 das 8 instâncias, o plano não era viável, embora todas tivessem
status `optimal`.

Na tabela da Seção 6.2 da Fase 2, as colunas de tamanho, tempo, gap e status
continuam corretas. A de otimalidade provada também continua, desde que lida
como otimalidade do modelo, cujo valor é um limite inferior. Com os planos
reparados, a coluna de fogo evitado muda em três degraus:

| posições | fogo evitado entregue | fogo evitado com plano viável | planos inviáveis no degrau |
|---:|---:|---:|:---:|
| 4 | 6,98% | 6,98% | 1 de 8 |
| 8 | 8,80% | 8,80% | 1 de 8 |
| 12 | 10,69% | 9,96% | 2 de 8 |
| 16 | 11,77% | 10,12% | 2 de 8 |
| 20 | 11,85% | 11,28% | 2 de 8 |
| 25 | 15,12% | 15,12% | 2 de 8 |
| 30 | 15,12% | 15,12% | 1 de 8 |

*Mediana por instância. Os valores entregues são os do limite; os corrigidos,
os de um plano viável do exato.*

A curva de tratabilidade e o valor de 15,12% para 30 posições (Seção 6.3 da Fase
2) não mudam. Nos trechos em que a Fase 2 diz que gap zero significa ótimo sobre
as posições dadas, leia-se ótimo do modelo sobre essas posições. Esse valor é um
limite inferior para o problema real.

---

## 10. Limitações

- O modelo do *solver* e o avaliador não definem exatamente o mesmo problema.
  Faltam no modelo a segurança do trecho entre o posto e o primeiro ataque e a
  igualdade entre a chegada do fogo e o caminho mínimo. Tratamos o valor do
  exato como limite inferior, uma hipótese apoiada pelos dados, mas não
  demonstrada.
- O exato, resolvido pelo SCIP, minimiza só $Z_1$. O custo das unidades e a
  duração das rotas, que as heurísticas usam para desempatar, não entram nele.
  Por isso todas as comparações deste relatório usam só $Z_1$.
- O modelo permite que duas unidades ataquem a mesma posição, e a representação
  das heurísticas não permite. Nas 8 instâncias do regime A, isso não impediu
  as heurísticas de atingir o melhor plano conhecido.
- São 8 instâncias no regime A, e esse regime é só descritivo. No regime B, com
  16, a ausência de diferença significativa pode ser falta de poder
  estatístico.
- O GRASP para por tempo, numa máquina específica. Não registramos o número de
  avaliações nem o momento em que ele encontrou seu melhor valor.
- As 16 posições do regime A são escolhidas por ganho isolado. Esse critério é
  guloso e pode favorecer a construtiva ali.
- Há um único cenário, severo (vento de 12 m/s e propagação dobrada), e a rota
  entre dois ataques é sempre o caminho mínimo. Nenhum resultado deste
  relatório estabelece ótimo ou limite para o problema completo, com todas as
  candidatas.

---

## 11. O que levamos para a Fase 4

- Escrever no modelo as duas restrições que faltam. Só então o valor do exato
  volta a corresponder a um plano executável, e o foco 46412 pode ser decidido.
- Rodar as verificações da Seção 3 em toda campanha, agora com a viabilidade do
  plano do exato. Medir a velocidade da máquina antes de qualquer campanha com
  orçamento de tempo.
- Com incerteza no vento, o número de resoluções cresce e o custo de cada uma
  passa a importar. Para avaliar muitos cenários, usar a construtiva com busca
  local de 200 sorteios. Ela entrega em cerca de 6 s o que o GRASP entrega em
  20 s, sem diferença detectada.
- Usar no GRASP a configuração calibrada.
- Ficam em aberto duas perguntas: como o GRASP se comporta ao longo do
  orçamento, e quanto do ganho da calibração vem de $\alpha$ e quanto vem dos
  sorteios.

---

## Reprodução

Os módulos ficam em `wildfire/experiments/` e rodam com
`python -m wildfire.experiments.<módulo>`: `run_fase3`, `fase3_extras`,
`fase3_exato_reparo`, `fig_fase3` e `calibra_smac` (este com as ações `prepara`,
`calibra`, `avalia` e `resume`). As tabelas e a figura deste relatório saem de
`fig_fase3` com as opções `--metodos gulosa,gulosa+bl,gulosa+bl200,grasp` e
`--comparar gulosa,gulosa+bl200,grasp`. As Figuras 1 a 4 saem de
`fig_fase3_metodos`, que roda os métodos no foco 53462 com o registro de passos
ligado e confere que eles reproduzem a campanha. Os dados ficam em `data/rl_data/`:
`fase3.csv`, `fase3_bl200.csv`, `fase3_exato_reparo.csv`,
`mip_escada_reparada.csv` e a pasta `smac/`. Os arquivos de resultado registram
a revisão `97694d3` do código, com alterações locais.

---

## Referências

ALVELOS, F.; MARTO, M.; MENDES, A. B. A MIP model for wildfire extended attack.
In: ALVELOS, F.; MARTINS, I.; ROCHA, A. M. A. C. (ed.). *Advances in
Optimization and Wildfire*. Cham: Springer, 2026. p. 73–86.

ALVELOS, F.; MARTO, M.; MENDES, A. Dispatching, positioning and routing
resources for wildfire initial attack. *Networks*, v. 86, n. 1, p. 80–102,
2025.

LINDAUER, M.; EGGENSPERGER, K.; FEURER, M.; BIEDENKAPP, A.; DENG, D.;
BENJAMINS, C.; RUHKOPF, T.; SASS, R.; HUTTER, F. SMAC3: a versatile Bayesian
optimization package for hyperparameter optimization. *Journal of Machine
Learning Research*, v. 23, n. 54, p. 1–9, 2022.
