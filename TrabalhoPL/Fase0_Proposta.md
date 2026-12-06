# GCC118 — Programação Matemática · Trabalho Prático
## Fase 0 — Proposta (escolha do problema)

**Discente:** Rodrigo Marques Duarte · **Matrícula:** 2026160164 · **Data:** 30/08/2026
**Modalidade:** Opção A — problema real com dados públicos, **individual**, vinculado ao tema de mestrado
(orientador: Prof. Mayron César O. Moreira).

**Título:** Despacho, posicionamento e roteamento (DPR) de recursos no ataque inicial a incêndios florestais:
formulação PLI e métodos heurísticos sobre instâncias reais das unidades da federação brasileiras.

### 1. O problema

Detectado um foco, a central de comando tem cerca de 90 minutos — a janela do **ataque inicial** — para decidir
**quais** guarnições acionar, de **quais** postos, por **quais** rotas da malha viária real e em **quais** células
do terreno posicioná-las. A paisagem é discretizada em grade hexagonal; o fogo se propaga pelo modelo de
**Rothermel** acoplado ao **Tempo Mínimo de Percurso** (caminho mínimo sobre os arcos de propagação) e uma célula
contida por uma guarnição **bloqueia** a propagação — logo, a área queimada é função da decisão. As variáveis de
acionamento e posicionamento são binárias e acopladas no tempo (o recurso só contém a célula se chegar antes do
fogo), o que caracteriza um **PLI** de grande porte; a supressão sobre grafos é NP-completa mesmo sem restrições
de temporização (Delazeri & Ritt, 2025). Objetivos: minimizar a área ponderada queimada (peso maior em cidades,
terras indígenas e unidades de conservação), o número de guarnições e a duração das rotas — hoje tratados de
forma **lexicográfica**.

### 2. Artigo-base e literatura de apoio

**Base:** ALVELOS, F.; MARTO, M.; MENDES, A. *Dispatching, Positioning and Routing Resources for Wildfire Initial
Attack.* **Networks**, 2025. DOI: 10.1002/net.22251 — MIP em rede em camadas e heurística PRH. A proposta se
apoia ainda em quatro frentes:

- *Modelos e complexidade:* DELAZERI & RITT, *A General Model for Wildfire Suppression Problems* (UFRGS, 2024);
  DELAZERI & RITT, *Wildfire Suppression: Complexity, Models, and Instances* (arXiv, 2025); AVEIRO et al.,
  *Graph-based strategies for optimising wildfire suppression*, **J. Phys. Complexity** 7:015002, 2026.
- *Métodos heurísticos:* DELAZERI & RITT, *Iterated Beam Search for Wildland Fire Suppression* (UFRGS, 2025);
  WANG, ZHAO & WU, **IEEE T-ITS** 25(6):5791–5805, 2024 (colônia de abelhas + VNS); ROOZBEH, ÖZLEN & HEARNE,
  **Computers & OR** 97:125–134, 2018 (ALNS).
- *Proteção de ativos e interface urbano-florestal:* VAN DER MERWE et al., **CJFR** 45, 2015; BASHIRI et al.,
  **Omega**, 2021; ZHOU & ERDOGAN, **Computers & Industrial Engineering** 138, 2019 (supressão + evacuação).
- *Incerteza e panorama:* MENDES & ALVELOS, **ITOR** 32:1312–1342, 2025 (otimização robusta);
  RÖNNQVIST, MARTELL & WEINTRAUB, **ITOR** 30:3296–3328, 2023 (cinquenta anos de PO em floresta).

**Contribuição pretendida:** construir e resolver instâncias reais para as demais unidades da federação — Minas
Gerais já foi trabalhada em etapa anterior e passa a servir de referência metodológica —, cobrindo a diversidade
de biomas e de malhas operacionais do território brasileiro, e comparar a PRH com heurísticas e metaheurísticas
próprias.

### 3. Fontes de dados (todas públicas)

| Dado | Fonte |
|---|---|
| Uso do solo → carga de combustível | PRODES e MapBiomas (INPE) |
| Relevo e declividade | Modelos digitais de elevação (SRTM / TOPODATA-INPE) |
| Malha viária (roteamento posto→célula) | BC250/IBGE e OpenStreetMap |
| Postos e guarnições | Unidades operacionais dos Corpos de Bombeiros Militares estaduais |
| Alvos de proteção (pesos) | Cidades (IBGE), terras indígenas (FUNAI) e unidades de conservação (CNUC/MMA) |
| Vento (velocidade e direção) | ECMWF IFS Open Data, campo do dia (*earthkit*) |
| Focos e risco de fogo | Programa Queimadas / INPE |
