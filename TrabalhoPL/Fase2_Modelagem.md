# GCC118 — Programação Matemática · Trabalho Prático
## Fase 2 — Modelagem matemática (PLI): formulação exata e testes em solver

**Discente:** Rodrigo Marques Duarte · **Matrícula:** 2026160164 · **Data:** 03/10/2026
**Modalidade:** Opção A — problema real com dados públicos, individual, vinculado ao tema de mestrado.
**Repositório:** `wildfire/` (código), `data/rl_data/` (resultados), `paper/` (formulação em LaTeX).

---

**Complemento de 06/11/2026.** Esta versão acrescenta, em resposta ao parecer da
entrega anterior: a Seção 2, *Como uma instância é criada*, com o modelo de
propagação do fogo; e a Seção 4, *O modelo em código*, que mostra como a
formulação vira modelo para o *solver*. As demais seções foram renumeradas;
nenhum número ou conclusão da versão anterior mudou.

---

## 0. O que mudou desde a Fase 0, e por quê

A proposta de 30/08 descrevia o **ataque inicial** — uma única ação por guarnição —
e dizia que a contenção *bloqueia* a propagação. Os dois pontos mudaram, e a
mudança precisa ser declarada antes de qualquer número.

| Fase 0 (30/08) | Agora | Motivo |
|---|---|---|
| ataque inicial: uma ação por guarnição | **ataque estendido**: até $g^r$ ações encadeadas | o artigo-base ganhou uma continuação, o capítulo de ataque estendido de Alvelos, Marto e Bergsten Mendes (LNOR/Springer 2026, pp. 73–86), que generaliza o modelo de 2025 |
| a contenção **bloqueia** o fogo | a contenção **atrasa** a transmissão por $t^{fr}$ minutos | o bloqueio não está no modelo de referência; adotá-lo tornaria o problema mais fácil do que ele é |

O ataque inicial não desapareceu: ele é o caso particular $g^r = 1$, e serve de
linha de base nas comparações. Toda a Fase 1 (dados) permanece válida — a base
geoespacial é a mesma.

---

## 1. O problema, em uma frase

Detectado um foco, decide-se **quais** guarnições acionar, de **quais** postos,
por **quais** rotas da malha viária real, e em **quais** posições do terreno
posicioná-las — sabendo que cada guarnição pode atacar várias posições em
sequência, e que uma posição só serve se a guarnição chegar antes do fogo.

A paisagem é discretizada em grade hexagonal de $\approx$2 km. O fogo se propaga
pelo modelo de Rothermel acoplado ao Tempo Mínimo de Percurso: cada arco da rede
de fogo tem um tempo de travessia, e o instante de chegada a cada célula é o
caminho mínimo desde a ignição. Um ataque na posição $p$ **atrasa em $t^{fr}$
minutos** a transmissão pelos arcos que *saem* das células cobertas por $p$ —
não a impede. A área queimada passa, assim, a depender da decisão de despacho, e
é isso que torna o problema um problema de otimização e não de contabilidade.

## 2. Como uma instância é criada

Esta seção descreve o caminho da paisagem real até o objeto que o *solver*
recebe. Ela existe porque a formulação da Seção 3 só tem sentido depois de
estabelecido **o que** ela formaliza: sem a instância, as restrições são
notação.

### 2.1 Duas redes, e por que são duas

O problema vive sobre **duas redes distintas e sobrepostas**, e quase toda
confusão a respeito dele nasce de tratá-las como uma só:

| rede | nós | arcos | peso do arco |
|---|---|---|---|
| $G^f$, do **fogo** | hexágonos da paisagem | vizinhança entre hexágonos | tempo de travessia da frente [min] |
| $G^r$, dos **recursos** | nós da malha viária, mais os postos | trechos de estrada | tempo de deslocamento da guarnição [min] |

O fogo anda por $G^f$; as guarnições andam por $G^r$. Uma posição de ataque é um
nó de $G^r$ que, por estar a menos de $a^r$ metros, **cobre** um conjunto de
células de $G^f$. É nessa cobertura que as duas redes se tocam, e é só aí.

### 2.2 Fontes de dados, todas públicas

| camada | fonte | uso na instância |
|---|---|---|
| limites estaduais e municipais | BC250/IBGE (`lml_unidade_federacao_a`, `lml_municipio_a`) | recorte do território |
| mancha urbana densamente edificada | BC250/IBGE (`lml_area_densamente_edificada_a`) | peso de proteção |
| malha viária | BC250/IBGE (`rod_trecho_rodoviario_l`, `rod_via_deslocamento_l`) | rede de recursos $G^r$ |
| massas d'água | BC250/IBGE (`hid_massa_dagua_a`) | ausência de combustível |
| relevo | modelo digital de elevação, em cache | declividade, fator $\phi_s$ |
| vegetação | recortes de vegetação de Minas Gerais | modelo de combustível por célula |
| população | grade de 1 km do IBGE (BR1KM) | objetivo populacional $Z_{pop}$ |
| postos | unidades operacionais do CBMMG | origens das guarnições |
| vento | ECMWF IFS Open Data na operação; **campo sintético uniforme nas campanhas** | fatores $\phi_w$ dos arcos |

O vento merece nota. Na central de comando ele vem da previsão do ECMWF; **nas
campanhas deste relatório ele é sintético e uniforme**, por uma razão de método:
uma campanha não pode mudar de resultado porque o vento do dia mudou. É um
parâmetro do experimento, declarado junto dos resultados que dele dependem.

### 2.3 A grade hexagonal

A paisagem é discretizada em hexágonos regulares. Hexágono, e não quadrado,
porque os seis vizinhos são todos equidistantes do centro: numa grade quadrada o
vizinho diagonal está a $\sqrt{2}$ vezes a distância do vizinho lateral, e a
frente de fogo herda essa anisotropia artificial.

Na resolução usada — a que o simulador chama "Detalhada (~2 km)" — os números
são:

| grandeza | valor |
|---|---|
| circunraio | 2.004 m |
| distância entre centros | 3.471 m |
| área de uma célula | 10,43 km² |
| células em Minas Gerais inteira | 59.639 |

**O "~2 km" do nome é o circunraio, não o lado da célula nem o espaçamento entre
centros.** A distinção não é preciosismo: confundi-la por uma vez levou a supor
células de 3,5 km² onde elas têm 10,4 km², e o diagnóstico construído sobre essa
suposição dava falso positivo.

### 2.4 O modelo de propagação do fogo

**O que precisa ser calculado.** Para cada arco $(i,j)$ de $G^f$, quanto tempo a
frente leva para ir do hexágono $i$ ao vizinho $j$. Esse tempo é o peso do arco,
e dele sai tudo o mais.

**A intuição.** A velocidade com que o fogo avança depende de três coisas: o que
há para queimar, o vento que empurra a chama, e a inclinação do terreno — fogo
sobe ladeira mais rápido do que desce. O modelo de Rothermel (1972) é a forma
clássica de pôr as três juntas num número só, a **taxa de propagação** $R$, em
metros por minuto.

**O modelo.** Cada hexágono recebe um modelo de combustível NFFL
(Anderson, 1982), calibrado para a vegetação de Cerrado, que fixa carga, razão
superfície/volume, profundidade do leito e umidade de extinção $M_x$. Desses
parâmetros sai a taxa **básica** — sem vento e sem declive:

$$R_0 = \frac{I_R \cdot \xi \cdot \eta_M}{\rho_b \cdot \varepsilon \cdot Q_{ig}}$$

com $I_R$ a intensidade de reação, $\xi$ a razão de fluxo propagante, $\rho_b$ a
densidade aparente do leito, $\varepsilon$ o número de aquecimento efetivo, e

$$\eta_M = \max\{1 - 2{,}59\,r + 5{,}11\,r^2 - 3{,}52\,r^3,\; 0\},
\qquad r = M_f / M_x, \qquad Q_{ig} = 250 + 1116\,M_f .$$

O termo $\eta_M$ é o amortecimento por umidade: quando a umidade do combustível
$M_f$ alcança a umidade de extinção $M_x$, ele zera e o fogo não se propaga.

**Os dois fatores direcionais.** $R_0$ é isotrópica; o que torna a propagação
direcional são dois multiplicadores calculados **por arco**, não por célula:

$$R_{ij} = R_0(i) \cdot \left(1 + \phi_w + \phi_s\right) \cdot ros_{mult}$$

- $\phi_w$, **fator de vento**: só a componente do vento *a favor* do arco
  conta, $w = \max\{0,\; \vec{U}\cdot\hat{e}_{ij}\}$. Vento contrário não
  freia o fogo no modelo; apenas deixa de acelerá-lo.
- $\phi_s$, **fator de declive**: $\phi_s = 5{,}275\,\beta^{-0,3}\tan^2\theta$,
  com $\theta$ a inclinação ao longo do arco e $\beta$ a razão de empacotamento.
  Como depende de $\tan^2\theta$, só a subida acelera.

Ambos são limitados a 500 para que uma ladeira muito íngreme ou uma rajada não
produzam taxa infinita. `ros_mult` é o multiplicador de severidade do
cenário, e vale 2,0 em todas as campanhas deste relatório.

**O peso do arco.** Com a taxa em m/min e a distância entre centros em metros:

$$\tau_{ij} = \frac{d_{ij}}{R_{ij}} \quad [\text{min}]$$

Arco que sai de célula sem combustível — água, mancha urbana, solo exposto — ou
cuja taxa é desprezível recebe peso **infinito**: ali o fogo não passa.

**Do arco ao instante de chegada.** O instante $t^f_i$ em que o fogo alcança a
célula $i$ é o **caminho mínimo** do foco até $i$ sobre $G^f$, com esses pesos —
é o princípio do **Tempo Mínimo de Percurso** (MTT, Finney 2002), resolvido por
Dijkstra. É exatamente o que as restrições **F1** e **F2** formalizam, e a
razão de elas serem lineares.

A hipótese embutida merece ser dita: supõe-se que a frente alcança cada célula
pelo **percurso mais rápido disponível**, e não pela forma elíptica que uma
frente real desenha. É a aproximação padrão da literatura de MTT, e é o que
permite que o instante de chegada seja uma variável contínua num MIP em vez de
uma simulação.

### 2.5 A rede de recursos e os postos

A malha viária é amostrada a cada **1.000 m**, como em [EA], gerando os nós de
$G^r$. As velocidades são **80 km/h sobre estrada** e **15 km/h fora dela**, com
entrada e saída da malha computadas em linha reta à velocidade de campo.

Os tempos posto → posição saem de **uma busca de caminho mínimo por posto** —
custo proporcional ao número de postos, não ao produto postos × nós. Cada
instância toma os **8 postos mais próximos** do centro do recorte.

### 2.6 Os pesos de proteção, e o que o objetivo conta

Nem todo hexágono vale o mesmo. Cada célula recebe

$$w_i = \begin{cases} 50 & \text{se protegida (mancha urbana ou território)} \\
1 & \text{caso contrário} \end{cases}$$

e o objetivo $Z_1$ é a **soma dos pesos das células que queimam** dentro do
horizonte. Daí "peso queimado" e não "área queimada": salvar um hexágono urbano
vale cinquenta hexágonos de cerrado.

Essa ponderação é uma **decisão deste trabalho**, não do capítulo, e é
declaradamente grosseira — o salto de 1 para 50 é degenerado, no sentido de que
qualquer plano que alcance uma célula protegida domina planos que salvem dezenas
de células comuns.

### 2.7 O que define uma instância

Reunindo: uma instância é o recorte em torno de um foco, com tudo o que ele
contém.

| elemento | valor nas campanhas |
|---|---|
| foco | sorteado entre células com combustível, semente fixa `20260918` |
| janela | $\pm 0{,}15^\circ$ em torno do foco, $\approx$1.060 km² |
| resolução | hexágonos de 10,43 km² |
| horizonte | $T = 360$ min |
| postos | os 8 mais próximos do centro |
| frota | 2 unidades de ataque direto + 1 de ataque indireto |
| vento | sintético, uniforme, de leste |

Cada instância é construída **uma única vez** e reutilizada em todas as
comparações. É o que permite que campanhas diferentes falem das mesmas
instâncias e que os resultados se cruzem.

### 2.8 O que o modelo de propagação deliberadamente ignora

Nenhum dos itens abaixo é defeito de implementação; são fronteiras do modelo
adotado, e precisam ser lidas junto de qualquer número:

1. **É um modelo de fogo de superfície.** Não há fogo de copa nem *spotting* —
   focos secundários lançados por brasas à frente da frente principal. Em
   incêndio severo real, o *spotting* é um mecanismo de avanço importante.
2. **Vento uniforme e constante.** Não há rajada, mudança de direção ao longo do
   horizonte, nem efeito do relevo sobre o escoamento.
3. **Umidade uniforme** sobre todo o recorte.
4. **A célula é grossa para uma frente de fogo.** Com 10,43 km², um hexágono é
   um pedaço de paisagem, não uma chama: o modelo diz quando a frente alcança
   aquele pedaço, não como ela o percorre.
5. **O MTT ignora a forma da frente.** Assume percurso mais rápido, não elipse.
6. **Barreiras só existem via combustível nulo.** Água e mancha urbana param o
   fogo porque não há o que queimar; não há aceiro nem barreira explícita.

---

## 3. Formulação exata

A formulação completa, com a notação, as 26 restrições na numeração do capítulo
e as divergências declaradas, está em
[`paper/formulacao_ataque_estendido.tex`](../paper/formulacao_ataque_estendido.tex)
(471 linhas, compilável isoladamente). Resumo do que ela contém:

### 3.1 Variáveis

| símbolo | tipo | significado |
|---|---|---|
| $t^f_i$ | contínua | instante em que o fogo alcança o nó $i$ |
| $y^f_i$ | binária | o nó $i$ queima antes do horizonte $T$ |
| $z^{ru}$ | binária | a unidade $u$ do recurso $r$ é utilizada |
| $v^{ru}_p$ | binária | $u$ visita a posição $p$ |
| $x^{ru}_p$ | binária | $u$ **ataca** a partir de $p$ |
| $w^{ru}_{pq}$ | binária | $u$ percorre o arco $(p,q)$ |
| $t^{ru,a}_p$, $t^{ru,b}_p$ | contínuas | instantes de chegada e de partida de $u$ em $p$ |

As variáveis de rota $w^{ru}_{pq}$ são o termo dominante: há uma por **par** de
posições e por unidade, de modo que o modelo cresce aproximadamente com o
quadrado do número de posições disponíveis. É essa a razão de a tratabilidade se
medir contra o número de posições, e não contra a extensão do território.

### 3.2 As restrições, agrupadas

A numeração abaixo é **deste relatório**, e segue a ordem em que o modelo é
montado. A letra diz a que bloco a restrição pertence, de modo que o rótulo se
lê sozinho: **F** de fogo, **R** de rota, **A** de ataque, **S** de segurança,
**O** de objetivo.

| | restrição | o que impõe |
|---|---|---|
| **F1** | foco em $t=0$ | o fogo começa no ponto de ignição |
| **F2** | propagação | $t^f_j \le t^f_i + \tau_{ij} + $ atraso dos ataques que cobrem $i$ |
| **F3** | queima | a célula arde se o fogo a alcança antes de $T$ |
| **R1** | teto de ataques | cada unidade ataca no máximo $g^r$ posições |
| **R2** | acionamento | atacar exige a unidade acionada |
| **R3** | preparação e viagem | chegada $\ge$ preparo $n^r$ + viagem do posto |
| **R4** | duração do ataque | partida $\ge$ chegada + $d^r$ |
| **R5** | encadeamento | chegada em $q$ $\ge$ partida de $p$ + deslocamento |
| **R6** | ordem | só há percurso entre posições de fato atacadas |
| **A1** | direto: chegar | a guarnição chega **antes** do fogo |
| **A2** | direto: permanecer | fica até $t^f_i + d^r$, enquanto o fogo passa |
| **A3** | indireto: concluir | a obra termina antes de o fogo chegar |
| **A4** | indireto: retirar-se | a guarnição sai antes de o fogo chegar |
| **S1** | segurança | não atravessar célula que já estará em chamas |
| **O1** | objetivo | minimizar o peso queimado $Z_1$ |

Os objetivos seguintes da cascata lexicográfica do capítulo — número de unidades
acionadas e duração das rotas — não são resolvidos por este caminho, e isso é
limitação declarada na Seção 7.

A correspondência item a item com a numeração (1)–(26) do capítulo publicado
está em [`paper/formulacao_ataque_estendido.tex`](../paper/formulacao_ataque_estendido.tex),
para quem quiser conferir contra a fonte.

### 3.3 Divergências declaradas em relação ao capítulo

Seis, todas registradas na formulação com a medição que as motivou. As três que
mais afetam os números desta fase:

1. **A rota não é decisão.** Usa-se o caminho mínimo entre posições, com os
   tempos reais da malha viária. O viés é conservador: o modelo não pode
   encurtar a rota.
2. **Raio de ataque derivado**, $a^r = 0{,}5 \times$ espaçamento $= 1.735$ m, em
   vez dos 1.000 m absolutos da Tab. 2 do capítulo. Com o valor absoluto, 66% a
   71% das posições não cobriam célula alguma.
3. **Atraso finito**, $t^{fr} = 180$ min, em vez de bloqueio.

## 4. O modelo em código

A Seção 3 deu a formulação; esta mostra como ela vira modelo para o *solver*.
O construtor inteiro está em
[`wildfire/optimize/mip_ea.py`](../wildfire/optimize/mip_ea.py), função
`_resolve_scip`, e usa a interface Python do SCIP (`pyscipopt`). Os trechos
abaixo são o código real, na ordem em que o modelo é montado.

Cada bloco abaixo leva o rótulo da Seção 3.2 — **F** fogo, **R** rota,
**A** ataque, **S** segurança, **O** objetivo —, de modo que o código e a
formulação possam ser lidos lado a lado sem tabela de conversão.

### 4.1 As variáveis

```python
tipo = "C" if relax else "B"
binaria = dict(vtype=tipo, lb=0.0, ub=1.0)

tf    = {i: m.addVar(lb=0.0, ub=UB, name=f"tf{i}") for i in N_f}
y     = {i: m.addVar(name=f"y{i}", **binaria) for i in N_f}
z     = {u: m.addVar(name=f"z{u}", **binaria) for u in U}
x     = {(u, p): m.addVar(**binaria) for u in U for p in pos}
ordem = {(u, p, q): m.addVar(**binaria)
         for u in U for p in pos for q in pos if p != q}
ta    = {(u, p): m.addVar(lb=0.0, ub=M) for u in U for p in pos}
tb    = {(u, p): m.addVar(lb=0.0, ub=M) for u in U for p in pos}
```

| variável | papel | domínio |
|---|---|---|
| `tf[i]` | instante em que o fogo alcança a célula $i$ | contínua |
| `y[i]` | a célula $i$ queima antes de $T$ | binária |
| `z[u]` | a unidade $u$ é acionada | binária |
| `x[u,p]` | $u$ **ataca** a partir da posição $p$ | binária |
| `ordem[u,p,q]` | $u$ vai de $p$ para $q$ | binária |
| `ta`, `tb` | chegada e partida de $u$ em $p$ | contínuas |

`ordem` é o termo dominante: uma variável por **par** de posições e por unidade.
É dela que vem o crescimento quadrático medido na Seção 6 — com $|U|$ unidades
e $k$ posições são $|U|\,k(k-1)$ variáveis só aí.

**O interruptor `relax`** troca `vtype="B"` por `"C"`, o que transforma o PLI na
sua **relaxação linear**. O ótimo da relaxação é o limite dual da raiz da árvore
de Branch & Bound, e a distância entre ele e o ótimo inteiro é o **gap de
integralidade** — a razão pela qual o B&B precisa ramificar. É o mesmo modelo,
com uma linha de diferença.

### 4.2 Propagação do fogo e o acoplamento com o ataque — F1 a F3

```python
for i in inst["foci"]:
    if i in tf:
        m.addCons(tf[i] == 0.0)

cobre = {i: [(u, p) for u in U for p in pos if i in cobertura[p]]
         for i in N_f}

for (i, j, t) in A_f:
    m.addCons(tf[j] <= tf[i] + t + quicksum(
        (res[u].t_fr if np.isfinite(res[u].t_fr) else UB) * x[u, p]
        for (u, p) in cobre[i]))

for i in N_f:
    m.addCons(y[i] >= 1 - tf[i] / T)
```

Três ideias, nessa ordem. O foco arde em $t=0$. Para **cada arco** $(i,j)$ da
rede de fogo, o instante de chegada em $j$ não passa do instante em $i$ mais o
tempo de travessia $t$ — **mais o atraso imposto por qualquer ataque que cubra
$i$**. É a restrição **F2**, e é o único ponto em que a decisão de
despacho toca a propagação.

Repare no que o somatório **não** faz: ele não impede o fogo de passar, apenas
empurra o instante para a frente. No modelo não existe extinção.

A desigualdade `tf[j] <= ...` por si só é o **dual do caminho mínimo**:
minimizando o objetivo, cada `tf` é empurrado para baixo até o menor valor
compatível com todos os arcos — que é exatamente o Tempo Mínimo de Percurso da
Seção 2.4. É o que torna a propagação linear em vez de simulada.

A última linha liga `y[i]`: se o fogo chega antes de $T$, então `tf[i]/T < 1` e
`y[i]` é forçada a 1. Como o objetivo minimiza $\sum w_i y_i$, nada impede
`y[i]` de ficar em 1 quando poderia ser 0 — exceto a própria pressão do
objetivo, que é o que torna a formulação correta sem precisar da desigualdade
contrária.

### 4.3 Rota, teto de ataques e tempos — R1 a R5

```python
m.addCons(quicksum(x[u, p] for p in pos) <= r.g_r)             # R1
m.addCons(x[u, p] <= z[u])                                  # atacar exige acionar

m.addCons(ta[u, p] >= r.n_r + t1                            # R3 preparação
          - M * quicksum(ordem[u, q, p] for q in pos if q != p)
          - M * (1 - x[u, p]))
m.addCons(tb[u, p] >= ta[u, p] + r.d_r - M * (1 - x[u, p])) # R4 duração

m.addCons(ta[u, q] >= tb[u, p] + tempos[(p, q)]             # R5 encadeamento
          - M * (1 - ordem[u, p, q]))
```

A restrição **R1** é **o único parâmetro que separa ataque inicial de ataque
estendido**: com `g_r = 1` cada unidade ataca uma posição e o problema é o
inicial; com `g_r = 3`, o estendido. É por isso que as campanhas variam só ela.

Os três `- M(1 - ·)` são **big-M de desativação**: a restrição só morde quando a
variável binária correspondente vale 1. O primeiro deles carrega um erro
corrigido em 26/09/2026 e vale registrar, porque é o tipo de defeito que um
modelo não denuncia:

> O piso `ta >= n_r + viagem` valia **incondicionalmente**. Uma unidade em posto
> distante recebia piso de chegada para posições que nunca ataca, e a janela de
> ataque **A3**, cujo big-M é $T = 360$, não conseguia absorver um `ta` de 900 min.
> O modelo saía **inviável na origem** — o pré-processamento do SCIP detectava
> antes mesmo de ramificar. No foco 53462, só dois dos oito postos sobreviviam.
> O termo `- M(1 - x[u,p])` restaura o comportamento do capítulo: o piso só vale
> onde a unidade de fato ataca.

### 4.4 As janelas de ataque — A1 a A4

```python
for i in cobertura[p]:
    if r.attack == "direct":
        m.addCons(ta[u, p] <= tf[i] + T * (1 - x[u, p]))            # A1
        m.addCons(tb[u, p] >= tf[i] + r.d_r - T * (1 - x[u, p]))    # A2
    else:
        m.addCons(ta[u, p] + r.d_r <= tf[i] + T * (1 - x[u, p]))    # A3
        m.addCons(tb[u, p] <= tf[i] + T * (1 - x[u, p]))            # A4
```

Aqui os dois tipos de ataque se separam, e a diferença é física. O **ataque
direto** combate a chama: a guarnição tem de chegar **antes** do fogo (**A1**)
e **permanecer** enquanto ele passa, até $t^f_i + d^r$ (**A2**). O **ataque
indireto** constrói uma barreira: a obra tem de estar **concluída** antes de o
fogo chegar (**A3**), e a guarnição tem de **se retirar** antes disso (**A4**)
— ela não fica para ver.

### 4.5 Sequenciamento e segurança — R6 e S1

```python
m.addCons(ordem[u, p, q] <= x[u, p])
m.addCons(ordem[u, p, q] <= x[u, q])
m.addCons(ordem[u, p, q] + ordem[u, q, p]
          >= x[u, p] + x[u, q] - 1)

for dt_no, cel in (inseguras or {}).get((p, q), ()):
    if cel in tf:
        m.addCons(tb[u, p] + dt_no
          <= tf[cel] + M * (1 - ordem[u, p, q]))
```

As três primeiras ligam `ordem` a `x`: só há percurso entre posições que a
unidade de fato ataca, e se ataca as duas, uma delas vem antes. É o que evita
que o modelo "ataque" dois pontos sem pagar o deslocamento entre eles.

A última é a **segurança** (**S1**), e ela merece destaque porque a sua ausência
produziu o pior defeito já encontrado neste modelo: **o solver reportava gap
0,00% — ótimo provado — para planos que mandavam a guarnição atravessar o fogo.**
Como o caminho entre $p$ e $q$ é fixo (caminho mínimo), o instante em que a
unidade passa por cada nó exposto é uma **constante**, e a restrição sai linear.

### 4.6 O objetivo e a leitura dos resultados

```python
m.setObjective(quicksum(w[i] * y[i] for i in N_f), "minimize")
porte = dict(n_vars=m.getNVars(), n_cons=m.getNConss())
m.optimize()
gap = m.getGap()
db  = m.getDualbound()
```

O objetivo é $Z_1$, o **peso queimado**: a soma dos pesos das células que ardem
dentro do horizonte, com os pesos da Seção 2.6. Os objetivos seguintes da
cascata lexicográfica do capítulo — número de unidades e duração
das rotas — não são resolvidos por este caminho, e isso é limitação declarada
na Seção 7.

As quatro últimas linhas são a origem de **todos os números da Seção 6**:
`getNVars` e `getNConss` dão o porte do modelo, lidos **antes** de otimizar;
`getGap` e `getDualbound` dão o gap de integralidade remanescente e o melhor
limite dual ao fim do orçamento.

### 4.7 Onde o modelo não pontua a si mesmo

```python
plan = Plan.from_sequences(units, out["seqs"])
r = evaluate(inst, plan, horizon, **eval_kw)
```

A solução devolvida pelo SCIP é convertida em `Plan` e **repontuada pelo
avaliador comum** do projeto, o mesmo que pontua as heurísticas. Nenhum método
reporta o próprio objetivo. Sem essa fronteira, um erro de modelagem apareceria
como vantagem do método: foi assim que a ausência da restrição de segurança
passou despercebida até ser procurada.

---

## 5. O modelo efetivamente resolvido: por que um subconjunto de posições

O capítulo resolve instâncias de 252 nós. Uma instância real deste trabalho tem
de 38 a 147 **posições candidatas** — posições que cobrem ao menos uma célula
ameaçada — sobre uma malha viária de milhares de arcos. Resolver sobre o grafo
inteiro não é tratável, e não é o que o capítulo faz.

Restringe-se, portanto, a um subconjunto de `max_pos` posições, e o roteamento é
modelado sobre o grafo completo induzido por elas, com os tempos de caminho
mínimo da malha real. **Gap zero neste relatório significa, sempre, ótimo
*sobre as posições dadas*** — nunca ótimo do problema.

### 5.1 A regra de seleção, e o erro que ela corrigiu

A escolha de *quais* posições entregar ao modelo não é detalhe de implementação:
ela determina o que o modelo pode decidir. A primeira versão ordenava as
candidatas por **urgência** — o instante em que o fogo livre alcança a célula
coberta — e tomava as `max_pos` primeiras. Parecia natural: atacar primeiro onde
o fogo chega antes.

**Está errado, e o erro é mecânico.** A posição só rende se a guarnição chegar
antes do fogo; e o fogo chega cedo justamente onde a guarnição, partindo de um
posto distante, não chega. Ordenar por urgência crescente seleciona, portanto, o
conjunto das posições inúteis. Medido em 03/10/2026 sobre quatro instâncias:

| foco | candidatas | com ganho em ataque isolado | **capturadas no top-30 por urgência** |
|---|---|---|---|
| 45587 | 129 | 21 | **0** |
| 50932 | 147 | 7 | **0** |
| 7290 | 126 | 21 | **0** |
| 5147 | 105 | 12 | **0** |

Zero, em todas, em todos os degraus até 30 posições. No foco 45587 as 21
posições que rendem ocupam os postos 54 a 112 de 129 nesse ranking. A
consequência era que o MIP devolvia o **plano vazio** em 5 de 8 instâncias — e
devolvia corretamente, porque dadas aquelas posições não atacar *é* ótimo —
enquanto as heurísticas, que dispõem de todas as candidatas, evitavam de 10% a
30% do peso nas mesmas instâncias.

Dois critérios foram testados contra essa verdade de referência:

| critério | posições úteis capturadas no top-12 / top-30 (foco 45587) |
|---|---|
| urgência (fogo chega mais cedo) | 0 / 21 · 0 / 21 |
| folga (urgência menos tempo de chegada) | 0 / 21 · 9 / 21 |
| **ganho isolado medido** | **12 / 21 · 21 / 21** |

Adotou-se o **ganho isolado**: para cada candidata, mede-se quanto um ataque
sozinho nela evita, e ordena-se decrescentemente, com desempate por urgência.
Custa $|C| \times |U|$ chamadas ao avaliador — barato diante do MIP.

### 5.2 O que essa escolha custa em honestidade

Três coisas, todas declaradas:

1. O subconjunto passa a depender de uma **varredura gulosa**. Comparar este MIP
   com a heurística gulosa deixa de ser independente: a gulosa ajudou a escolher
   o terreno.
2. Posições que só rendem **em combinação** têm ganho isolado zero e caem para o
   fim da fila. Isso não é hipotético: nas mesmas instâncias, um ataque isolado
   evita 1 a 2 unidades de peso, enquanto seis ataques evitam cerca de 11. **O
   valor é combinatório** — o que, aliás, é a justificativa para otimizar em vez
   de escolher gulosamente.
3. Em compensação, apenas **10% a 16%** das candidatas têm ganho isolado positivo
   (21 de 129, 7 de 147, 12 de 105), de modo que um `max_pos` moderado já alcança
   todas elas — e é por isso que a qualidade satura antes do porte.

---

## 6. Testes em solver

### 6.1 Montagem do experimento

| item | valor |
|---|---|
| solver | **SCIP 8** (`pyscipopt`), código aberto |
| limite de tempo | 60 s por resolução |
| instâncias | 8, sorteadas com semente fixa `20260918` |
| recorte | $\pm 0{,}15^\circ$ em torno do foco ($\approx$1.060 km²), grade hexagonal de $\approx$2 km |
| horizonte | $T = 360$ min |
| frota | 2 unidades de ataque direto + 1 de ataque indireto, $g^r = 3$ |
| cenário | vento de 12 m/s de leste, taxa de propagação dobrada |
| posições candidatas | de 38 a 147 por instância |
| degraus de `max_pos` | 4, 8, 12, 16, 20, 25, 30 |
| execuções | 56 (47 ótimas, 9 por limite de tempo) |

**Só SCIP.** O Gurobi disponível está sob licença restrita a 2.000 variáveis e
2.000 restrições, e o degrau 12 já passa disso. Um solver que não roda metade
dos degraus informa sobre a licença, não sobre o problema.

**Por que o eixo é o número de posições.** A instância geográfica é a mesma em
todos os degraus: mesmo foco, mesma rede de fogo, mesma frota, mesmo horizonte.
Varia só quantas posições de ataque o modelo pode usar. Crescer o recorte
geográfico mudaria rede de fogo, malha viária e postos ao mesmo tempo, e a curva
deixaria de ser interpretável.

### 6.2 Resultado

Reprodução: `python -m wildfire.experiments.run_mip_escada --n-inst 8 --limite 60`
e `python -m wildfire.experiments.fig_mip_escada`.
Dados brutos em `data/rl_data/mip_escada.csv`.

| posições | variáveis | restrições | tempo [s] | gap [%] | otimalidade provada | fogo evitado [%] |
|---:|---:|---:|---:|---:|:---:|---:|
| 4 | 161 | 452 | 0,34 | 0,00 | **8/8** | 6,98 |
| 8 | 329 | 1.070 | 0,16 | 0,00 | **8/8** | 8,80 |
| 12 | 593 | 2.134 | 0,58 | 0,00 | **8/8** | 10,69 |
| 16 | 953 | 3.652 | 1,65 | 0,00 | **8/8** | 11,77 |
| 20 | 1.409 | 5.575 | 8,33 | 0,00 | 6/8 | 11,85 |
| 25 | 2.114 | 8.742 | 7,93 | 0,00 | 5/8 | 15,12 |
| 30 | 2.969 | 12.538 | 36,08 | 0,16 | 4/8 | 15,12 |

Mediana por instância em todas as colunas. "Fogo evitado" é a redução de $Z_1$
contra o plano vazio.

![Escada do MIP](../figures/artigo/mip_escada.png)

**O que a tabela diz, em uma frase:** o modelo exato prova otimalidade em todas
as instâncias enquanto dispõe de até **16 posições** de ataque, e a partir daí a
prova se perde em metade delas — não por o modelo ficar grande em termos
absolutos (2.969 variáveis é pequeno), mas porque o número de rotas possíveis
cresce com o quadrado das posições.

**O porte cresce como esperado.** De 4 para 30 posições, as variáveis vão de 161
a 2.969 (fator 18) e as restrições de 452 a 12.538 (fator 28), enquanto as
posições crescem por fator 7,5. O termo dominante são as variáveis de arco
$w^{ru}_{pq}$, uma por par de posições e por unidade.

**A qualidade satura antes do porte.** O fogo evitado sobe de 6,98% para 15,12%
e então para de subir entre 25 e 30 posições. Não é coincidência: só 10% a 16%
das candidatas têm ganho isolado positivo (Seção 5.1), de modo que por volta de
25 posições o modelo já recebeu todas as que rendem, e as seguintes só
acrescentam variáveis.

**Uma violação de monotonia, e o que ela denuncia.** O conjunto viável cresce com
`max_pos` — todo plano com 20 posições continua válido com 25 —, logo o melhor
valor conhecido não pode piorar. Observou-se **1 piora em 48 passos**: no foco
57295, de 20 para 25 posições, $Z_1$ subiu de 330 para 331. É exatamente o
degrau em que aquela instância estourou o limite de tempo. A piora é do
orçamento, não do problema, e serve de verificação independente de que o limite
está mordendo.

### 6.3 O que o recorte de posições custa

Comparação **pareada** nas mesmas 8 instâncias, contra as heurísticas da Fase 3,
que dispõem de **todas** as candidatas:

| | fogo evitado, mediana por instância |
|---|---|
| exato, sobre no máximo 30 posições | **15,12%** |
| heurísticas, sobre todas as 38 a 147 candidatas | **24,71%** |
| diferença mediana pareada | 5,23 p.p. |

O exato **iguala** as heurísticas em 3 das 8 instâncias — e são justamente as de
menor número de candidatas (38, 43 e 83), em que 30 posições já cobrem quase
tudo o que rende.

Isto não é "a heurística vence o exato": são espaços de decisão diferentes, e a
comparação não seria legítima se lida assim. A leitura correta é que **o recorte
de que o modelo exato precisa para ser resolvível custa cerca de 5 pontos
percentuais de fogo evitado** — e que esse custo desaparece onde o recorte não
morde.

---

## 7. Limitações declaradas

1. **"Ótimo" é sempre sobre o subconjunto.** Gap zero na tabela significa ótimo
   sobre as posições dadas ao modelo, nunca ótimo do problema. Nenhuma linha
   deste relatório estabelece limite dual para o problema completo.
2. **A seleção de posições depende de uma varredura gulosa** (Seção 5.2), o que
   torna a comparação entre este MIP e a heurística gulosa não independente, e
   penaliza posições que só rendem em combinação.
3. **$n = 8$ instâncias.** Suficiente para a curva de tratabilidade, insuficiente
   para qualquer afirmação estatística: não há teste de hipótese nem cálculo de
   poder nesta fase. A comparação da Seção 6.3 é descritiva.
4. **Um único cenário meteorológico**, severo por necessidade — vento de 12 m/s e
   taxa de propagação dobrada. Sob os ventos típicos da região o incêndio mal se
   propaga e não há decisão de despacho a tomar. As conclusões valem para o
   regime exigente e não se estendem ao dia típico.
5. **A rota não é decisão** (divergência 1): usa-se o caminho mínimo. O modelo
   não pode encurtar o percurso, o que o penaliza em relação ao capítulo.
6. **Um único limite de tempo**, 60 s. Não se mediu o perfil de convergência:
   não se sabe quanto do gap restante fecharia com 600 s. A afirmação sustentada
   é sobre o orçamento testado.

---

## 8. O que esta fase define para a Fase 3

A Fase 3 pede heurística construtiva e metaheurística comparadas com o exato. O
enunciado (Seção 4) prevê exatamente o fluxo que esta fase instancia: apresentar
a formulação, testá-la em instâncias crescentes, e — se ela não resolver o
tamanho real — propor adaptação justificada.

A adaptação está identificada e medida: o modelo exato só fecha sobre um
subconjunto de posições, e esse subconjunto é uma fração do conjunto real de
decisão. Daí decorrem as duas comparações legítimas da Fase 3:

- **No regime em que o exato fecha**, restringir *todos* os métodos ao mesmo
  subconjunto — e então "a heurística fica a x% do ótimo" é frase verdadeira.
- **No porte real**, comparar as heurísticas entre si, com o exato presente
  apenas como estudo de tratabilidade.
