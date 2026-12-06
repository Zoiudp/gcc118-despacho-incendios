#!/usr/bin/env python3
"""
ea_model.py — Núcleo do problema DPR de ATAQUE ESTENDIDO (T1/T2 do plano em
docs/PLANO_ATAQUE_ESTENDIDO.md).

Define o contrato único do problema — recursos, ataques, plano — e o AVALIADOR
único `evaluate`, pelo qual TODOS os métodos (MIP, PRH, perfis, meta-heurísticas,
DQN, BC) são pontuados. É ele que dá sentido operacional à frase "todos os
métodos resolvem o mesmo problema com os mesmos objetivos": nenhum método
pontua a si próprio.

Referência: ALVELOS, MARTO & MENDES, "A MIP Model for Wildfire Extended Attack",
LNOR/Springer 2026, pp. 73-86 (doravante [EA]). A numeração das restrições
citada nos comentários é a do trecho do artigo em
paper/trecho_B_metodos_e_mip_detalhado.tex, que reproduz [EA].

O QUE O AVALIADOR FAZ
  1. Do conjunto de ataques do plano, deriva o atraso por célula de fogo:
     cada ataque em p acrescenta t_fr aos arcos que SAEM de toda célula i
     coberta por p (restrição 12).
  2. Recalcula os instantes de chegada do fogo t^f por Dijkstra multi-fonte
     sobre os arcos com os atrasos aplicados — uma única passada, pois os
     atrasos dependem só do CONJUNTO de ataques, não dos instantes.
  3. Recalcula os tempos da rota de cada unidade (preparação n_r, viagem,
     duração do ataque d_r) — restrições (7)-(10) — ignorando quaisquer
     instantes que o plano traga: o avaliador é a fonte de verdade.
  4. Valida as janelas de ataque direto (20)-(21) e indireto (22)-(23), o teto
     g_r (6), a capacidade de água e o horizonte.
  5. Devolve (Z1, Z2, Z3, Z4) — ver `EvalResult`.

DUAS REGRAS DE QUEIMA (atenção: mudam os números do artigo)
  `burn_rule="timed"` (padrão, fiel a [EA]): uma célula queima se o fogo chega
  a ela até T, COM os atrasos aplicados. Bloquear uma célula não só corta um
  caminho: desvia o fogo por rotas mais longas, e o que chegaria aos 175 min
  pode passar a chegar aos 719 — fora do horizonte, portanto não queima.

  `burn_rule="legacy"`: reproduz `dpr_benchmark._burned_with_control`, que é um
  modelo de ALCANÇABILIDADE, não temporal — propaga pelo DAG da ordem de b0 e
  usa a chegada LIVRE b0 para o corte do horizonte. Com isso, conta como
  queimada a célula cujo desvio a levaria muito além de T. Existe só para a
  verificação de consistência (T2) e para reproduzir os números antigos: a
  regra legada SUPERESTIMA a área queimada, de modo que os resultados
  regenerados sob "timed" não são diretamente comparáveis aos publicados.

  Na regra "timed", `attacked_burns` diz se a célula atacada conta como
  queimada: True = fiel a [EA] (o atraso incide sobre os arcos que SAEM dela,
  mas o fogo chega); False = semântica do simulador antigo (a célula atacada
  não queima).

REDE DE RECURSOS G^r
  Como em [EA], as POSIÇÕES DE ATAQUE são nós da malha viária, não células da
  grade de fogo: a guarnição só ataca de onde consegue chegar. A instância traz
  `res_net` (nós com coordenadas + arcos com tempo de percurso); o deslocamento
  entre posições sucessivas é caminho mínimo sobre essa malha (restrição 8), a
  cobertura F^r_i é dada pelo raio a^r entre posição e células, e a segurança
  (14) é verificada nos nós intermediários do caminho percorrido.

  Instâncias gravadas antes disso não têm `res_net`. Nesse caso — e só nesse —
  a posição de ataque é a própria célula e o deslocamento entre alvos é em linha
  reta fora de estrada, que é o que o simulador sempre fez. `has_res_net(inst)`
  diz em que regime se está.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

import numpy as np

# ── Geometria: espelha simulador_hexagonal, sem importá-lo ────────────────────
# (o módulo tem de ser importável sem a cadeia geoespacial do simulador; o teste
#  tests/test_ea_consistencia.py garante que estes valores não divergem)
M_PER_LAT = 111_320.0
LAT_MEAN = (-14.0 + -23.25) / 2
M_PER_LON = 111_320.0 * math.cos(math.radians(LAT_MEAN))
SPEED_OFFROAD_MPM = 15.0 * 1000 / 60      # m/min, fora de estrada

INF = float("inf")


# ══════════════════════════════════════════════════════════════════════════════
# Contrato do problema
# ══════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class Resource:
    """Tipo de recurso, na notação de [EA] (Seção 3 do capítulo).

    kind    : 'ground' | 'air' — aéreo voa em linha reta e não sofre a
              restrição de segurança (tratamento agregado de [EA]).
    attack  : 'direct' (conjunto D) | 'indirect' (conjunto E).
    g_r     : nº máximo de ataques por unidade. g_r == 1 ⇒ ataque inicial.
    n_r     : tempo de preparação [min].
    d_r     : duração do ataque em uma posição [min].
    a_r_m   : raio de ataque (define a cobertura F^r_i) [m].
    s_r_m   : raio de segurança (define S^r_i) [m].
    t_fr    : atraso imposto à transmissão do fogo [min]. INF ⇒ barreira.
    c_r     : custo de uma unidade (objetivo Z3).
    speed_mpm: velocidade entre posições sucessivas [m/min].
    """
    name: str
    kind: str = "ground"
    attack: str = "direct"
    g_r: int = 3
    n_r: float = 5.0
    d_r: float = 15.0
    a_r_m: float = 1000.0
    s_r_m: float = 500.0
    t_fr: float = INF
    c_r: float = 1.0
    speed_mpm: float = SPEED_OFFROAD_MPM      # usada só fora de G^r (ou aéreo)
    speed_mult: float = 1.0                   # multiplica a velocidade em G^r

    def __post_init__(self) -> None:
        if self.kind not in ("ground", "air"):
            raise ValueError(f"kind inválido: {self.kind!r}")
        if self.attack not in ("direct", "indirect"):
            raise ValueError(f"attack inválido: {self.attack!r}")
        if self.g_r < 1:
            raise ValueError("g_r deve ser >= 1")


# Catálogo de [EA], Tabela 2 (p. 84). O atraso de 180 min é o do capítulo; a
# duração do ataque (d_r) é a deste projeto — [EA] a deriva da taxa de supressão
# (100 m/min no direto, 50 m/min no indireto), o que exige G^r (T4).
EA_DIRECT = Resource(name="direto", attack="direct", n_r=30.0, d_r=15.0,
                     a_r_m=1000.0, s_r_m=500.0, t_fr=180.0, c_r=1.0)
EA_INDIRECT = Resource(name="indireto", attack="indirect", n_r=5.0, d_r=15.0,
                       a_r_m=1000.0, s_r_m=500.0, t_fr=180.0, c_r=1.0)
# Semântica legada deste projeto: a célula atacada bloqueia a propagação.
BARRIER_DIRECT = replace(EA_DIRECT, name="barreira", n_r=0.0, t_fr=INF)


@dataclass(frozen=True)
class Unit:
    """Uma unidade (u ∈ U^r) de um tipo de recurso, lotada em um posto."""
    idx: int
    resource: Resource
    station_id: int


@dataclass
class Attack:
    """Um ataque de uma unidade em uma posição.

    t_arrive/t_depart são PREENCHIDOS pelo avaliador; o que o método entrega é
    a sequência (unit, pos) — os instantes não são negociáveis com o avaliador.
    """
    unit: int
    pos: int
    t_arrive: float | None = None
    t_depart: float | None = None
    # tipo EFETIVAMENTE aplicado ('direct'/'indirect'). Preenchido pelo
    # avaliador: com `tipo_limiar_m` ele é derivado da distância à frente de
    # fogo, e pode diferir do tipo do recurso.
    kind: str | None = None
    # Só com `rota_segura`: minutos a mais que o caminho mínimo, e os nós de
    # G^r do desvio. Zero/None quando o caminho mínimo já era seguro.
    desvio_min: float = 0.0
    caminho: list[int] | None = None


@dataclass
class Plan:
    """Solução: para cada unidade, a sequência ordenada de posições de ataque.

    É o formato único de saída do MIP, da PRH, dos perfis, das meta-heurísticas,
    do DQN e do BC.
    """
    units: list[Unit]
    routes: dict[int, list[Attack]] = field(default_factory=dict)

    # ── construção ────────────────────────────────────────────────────────────
    @classmethod
    def from_sequences(cls, units: Sequence[Unit],
                       seqs: dict[int, Sequence[int]]) -> "Plan":
        """Plano a partir de {índice da unidade: [posições, em ordem]}."""
        return cls(list(units),
                   {u: [Attack(unit=u, pos=int(p)) for p in seq]
                    for u, seq in seqs.items() if len(seq) > 0})

    @classmethod
    def from_assignment(cls, units: Sequence[Unit],
                        pairs: Iterable[tuple[int, int]]) -> "Plan":
        """Plano a partir de pares (unidade, posição) na ordem de execução."""
        seqs: dict[int, list[int]] = {}
        for u, p in pairs:
            seqs.setdefault(int(u), []).append(int(p))
        return cls.from_sequences(units, seqs)

    # ── consultas ─────────────────────────────────────────────────────────────
    @property
    def attacks(self) -> list[Attack]:
        return [a for seq in self.routes.values() for a in seq]

    @property
    def used_units(self) -> list[int]:
        return sorted(u for u, seq in self.routes.items() if seq)

    def positions(self) -> set[int]:
        return {a.pos for a in self.attacks}

    def copy(self) -> "Plan":
        return Plan(list(self.units),
                    {u: [Attack(a.unit, a.pos) for a in seq]
                     for u, seq in self.routes.items()})

    # ── serialização (critério de pronto de T1) ───────────────────────────────
    def to_dict(self) -> dict:
        return {
            "units": [{"idx": u.idx, "station_id": u.station_id,
                       "resource": vars(u.resource)} for u in self.units],
            "routes": {str(u): [{"pos": a.pos, "t_arrive": a.t_arrive,
                                 "t_depart": a.t_depart} for a in seq]
                       for u, seq in self.routes.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Plan":
        units = [Unit(idx=int(u["idx"]), station_id=int(u["station_id"]),
                      resource=Resource(**u["resource"])) for u in d["units"]]
        routes = {int(u): [Attack(unit=int(u), pos=int(a["pos"]),
                                  t_arrive=a.get("t_arrive"),
                                  t_depart=a.get("t_depart"))
                           for a in seq]
                  for u, seq in d["routes"].items()}
        return cls(units, routes)


@dataclass
class EvalResult:
    """Resultado da avaliação de um plano.

    Z1: peso queimado Σ ω_i y_i  (objetivo primário; agrega área sensível e
        área total de [EA] pelos pesos de proteção)
    Z2: área queimada [km²]
    Z3: custo dos recursos empregados  Σ c^r z^{ru}
    Z4: soma das durações das rotas [min]
    """
    Z1: float
    Z2: float
    Z3: float
    Z4: float
    feasible: bool
    violations: list[str]
    # ataques culpados, como (unidade, índice na rota) — o decodificador repara
    # removendo-os, e para isso precisa saber QUAIS são, não só que há violação
    offenders: list[tuple[int, int]]
    t_fire: np.ndarray
    burned: set[int]
    n_attacks: int
    plan: Plan
    # Pessoas em risco: soma da população das células queimadas. Segunda lacuna
    # de WUI do pré-projeto, e objetivo SEPARADO de Z1 — dissolvê-lo no peso de
    # proteção impediria reportar qualquer um dos dois. Fica no fim da classe
    # com padrão porque os demais campos não têm padrão.
    Zpop: float = 0.0

    @property
    def objectives(self) -> tuple[float, float, float, float]:
        return (self.Z1, self.Z2, self.Z3, self.Z4)

    @property
    def t_primeiro_ataque(self) -> float:
        """Instante em que a PRIMEIRA guarnição chega à sua primeira posição.

        É o tempo de resposta no sentido operacional — quanto o fogo arde antes
        de alguém agir sobre ele. NÃO confundir com o tempo de DECISÃO, que é
        quanto o solver leva para produzir o plano e vive fora do avaliador
        (`t_metodo_s` nas campanhas): um é minuto de incêndio, o outro é segundo
        de CPU.

        Mede-se sobre `t_arrive`, que o avaliador preenche pela restrição (13)
        de [EA]. Plano vazio não tem resposta: devolve infinito, e não zero —
        zero leria como "respondeu instantaneamente".
        """
        chegadas = [a.t_arrive for seq in self.plan.routes.values() for a in seq
                    if a.t_arrive is not None]
        return min(chegadas) if chegadas else float("inf")

    @property
    def chave(self) -> tuple[float, float, float]:
        """Chave de ordenação LEXICOGRÁFICA de [EA]: Z1 -> Z3 -> Z4.

        [EA] resolve o problema em cascata: minimiza-se o peso queimado; entre
        os planos que salvam o mesmo, vence o de menor custo de recurso (Z3);
        persistindo o empate, o de menor duração total de rotas (Z4). Quem
        compara apenas Z1 declara empates que o modelo não declara — e então o
        desempate real sai por ordem de chegada do método, que é arbitrária.

        Z2 não entra: é a área queimada sem os pesos, monótona com Z1 e sem
        poder de desempate próprio.
        """
        return (self.Z1, self.Z3, self.Z4)


def melhor_chave(a: tuple[float, ...], b: tuple[float, ...],
                 tol: float = 1e-9) -> bool:
    """`a` precede `b` na ordem lexicográfica, com tolerância por componente.

    A tolerância é aplicada componente a componente de propósito: só se desce
    ao critério seguinte quando o anterior empata DENTRO da tolerância, senão
    ruído de ponto flutuante em Z1 decidiria antes de Z3 ter vez.
    """
    for x, y in zip(a, b):
        if x < y - tol:
            return True
        if x > y + tol:
            return False
    return False


# ══════════════════════════════════════════════════════════════════════════════
# Propagação do fogo
# ══════════════════════════════════════════════════════════════════════════════
def fire_arrival(n: int, arcs: Sequence[tuple[int, int, float]],
                 foci: Sequence[int], delay_out: np.ndarray | None = None,
                 legacy_dag: bool = False,
                 b0: np.ndarray | None = None) -> np.ndarray:
    """Instantes de chegada do fogo t^f por Dijkstra multi-fonte.

    delay_out[i]: atraso acrescido a TODO arco que sai de i (restrição 12).
    legacy_dag  : restringe a propagação aos arcos (i,j) com b0[i] < b0[j],
                  como faz o código legado; exige b0 (chegada livre).
    """
    if legacy_dag and b0 is None:
        raise ValueError("legacy_dag exige b0")
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i, j, t in arcs:
        if legacy_dag and not (b0[i] < b0[j]):
            continue
        adj[i].append((j, float(t)))

    tf = np.full(n, INF)
    heap: list[tuple[float, int]] = []
    for s in foci:
        s = int(s)
        if tf[s] > 0.0:
            tf[s] = 0.0
            heapq.heappush(heap, (0.0, s))
    while heap:
        d, u = heapq.heappop(heap)
        if d > tf[u]:
            continue
        extra = 0.0 if delay_out is None else float(delay_out[u])
        if extra == INF:                 # barreira: não transmite
            continue
        for v, w in adj[u]:
            nd = d + w + extra
            if nd < tf[v]:
                tf[v] = nd
                heapq.heappush(heap, (nd, v))
    return tf


def fire_adj(inst: dict, legacy_dag: bool = False) -> list[list[tuple[int, float]]]:
    """Adjacência da rede de fogo, memorizada na instância.

    O decodificador das meta-heurísticas chama a propagação milhões de vezes;
    remontar a lista a cada chamada dominava o custo."""
    key = "_fire_adj_dag" if legacy_dag else "_fire_adj"
    adj = inst.get(key)
    if adj is not None:
        return adj
    n = inst["n_nodes"]
    b0 = free_arrival(inst) if legacy_dag else None
    adj = [[] for _ in range(n)]
    for i, j, t in inst["fire_arcs"]:
        if legacy_dag and not (b0[i] < b0[j]):
            continue
        adj[i].append((int(j), float(t)))
    inst[key] = adj
    return adj


def arrival(inst: dict, delay_out: np.ndarray | None = None,
            legacy_dag: bool = False) -> np.ndarray:
    """Chegada do fogo com os atrasos dados, sobre a adjacência memorizada."""
    adj = fire_adj(inst, legacy_dag)
    tf = np.full(inst["n_nodes"], INF)
    heap: list[tuple[float, int]] = []
    for s in inst["foci"]:
        s = int(s)
        if tf[s] > 0.0:
            tf[s] = 0.0
            heapq.heappush(heap, (0.0, s))
    while heap:
        d, u = heapq.heappop(heap)
        if d > tf[u]:
            continue
        extra = 0.0 if delay_out is None else float(delay_out[u])
        if extra == INF:                 # barreira: não transmite
            continue
        for v, w in adj[u]:
            nd = d + w + extra
            if nd < tf[v]:
                tf[v] = nd
                heapq.heappush(heap, (nd, v))
    return tf


def legacy_burned(inst: dict, blocked: Iterable[int], horizon: float,
                  b0: np.ndarray | None = None) -> set[int]:
    """Conjunto queimado pela regra LEGADA (alcançabilidade, não temporal).

    Espelha `dpr_benchmark._burned_with_control`: propaga pelo DAG induzido pela
    ordem de b0, evitando as células bloqueadas, e usa b0 — a chegada LIVRE —
    para o corte do horizonte. Fica aqui, e não importado da databridge, para
    manter a direção das dependências (core não depende de databridge); o teste
    tests/test_ea_consistencia.py garante que as duas versões coincidem.
    """
    n = inst["n_nodes"]
    b0 = free_arrival(inst) if b0 is None else b0
    blocked = set(int(c) for c in blocked)
    reach = {i for i in range(n) if b0[i] <= horizon}
    adj: dict[int, list[int]] = {i: [] for i in reach}
    for (i, j, _t) in inst["fire_arcs"]:
        if i in reach and j in reach and b0[i] < b0[j]:
            adj[i].append(j)
    burned = {int(s) for s in inst["foci"] if int(s) not in blocked}
    for i in sorted(reach, key=lambda k: b0[k]):        # topológico por b0
        if i in burned and i not in blocked:
            for j in adj[i]:
                if j not in blocked:
                    burned.add(j)
    return burned


def free_arrival(inst: dict) -> np.ndarray:
    """Chegada livre b0 (sem qualquer ataque). Memorizada na instância."""
    cached = inst.get("_b0")
    if cached is not None:
        return cached
    # sem passar por `arrival`: ela depende de free_arrival quando legacy_dag
    b0 = fire_arrival(inst["n_nodes"], inst["fire_arcs"], inst["foci"])
    inst["_b0"] = b0
    return b0


# ══════════════════════════════════════════════════════════════════════════════
# Cobertura F^r_i e segurança S^r_i
# ══════════════════════════════════════════════════════════════════════════════
def has_res_net(inst: dict) -> bool:
    """A instância traz a rede de recursos G^r explícita (posições sobre a
    malha viária, como em [EA])? Instâncias antigas não trazem, e então a
    posição de ataque é a própria célula de fogo."""
    rn = inst.get("res_net")
    return bool(rn) and len(rn.get("lons", ())) > 0


def position_coords(inst: dict) -> tuple[np.ndarray, np.ndarray]:
    """(lons, lats) das posições de ataque — nós de G^r, ou as células."""
    if has_res_net(inst):
        rn = inst["res_net"]
        return (np.asarray(rn["lons"], dtype=float),
                np.asarray(rn["lats"], dtype=float))
    return (np.asarray(inst["lons"], dtype=float),
            np.asarray(inst["lats"], dtype=float))


def n_positions(inst: dict) -> int:
    return len(position_coords(inst)[0])


def covered_cells(inst: dict, pos: int, radius_m: float) -> np.ndarray:
    """F^r_i visto do outro lado: células de fogo cobertas por um ataque feito
    da posição `pos`, isto é, as que distam até a^r dela (restrição 12).

    `pos` indexa G^r quando a instância o traz; senão, indexa as células.
    Memorizado por (pos, raio): as meta-heurísticas chamam isto milhões de vezes.
    """
    cache = inst.setdefault("_cover_cache", {})
    key = (int(pos), round(float(radius_m), 3))
    hit = cache.get(key)
    if hit is not None:
        return hit
    plons, plats = position_coords(inst)
    if radius_m <= 0.0 and not has_res_net(inst):
        out = np.array([int(pos)], dtype=np.int64)
    else:
        lons = np.asarray(inst["lons"], dtype=float)
        lats = np.asarray(inst["lats"], dtype=float)
        dlat = (lats - plats[pos]) * M_PER_LAT
        dlon = (lons - plons[pos]) * M_PER_LON
        out = np.where(dlat * dlat + dlon * dlon <= radius_m * radius_m)[0]
        if out.size == 0 and not has_res_net(inst):
            out = np.array([int(pos)], dtype=np.int64)
    cache[key] = out
    return out


def unsafe_positions(inst: dict, cell: int, radius_m: float) -> np.ndarray:
    """S^r_i: posições da rede de recursos que se tornam inseguras quando o fogo
    alcança a célula `cell` (raio de segurança s^r, restrição 14)."""
    plons, plats = position_coords(inst)
    cache = inst.setdefault("_unsafe_cache", {})
    key = (int(cell), round(float(radius_m), 3))
    hit = cache.get(key)
    if hit is not None:
        return hit
    lons = np.asarray(inst["lons"], dtype=float)
    lats = np.asarray(inst["lats"], dtype=float)
    dlat = (plats - lats[cell]) * M_PER_LAT
    dlon = (plons - lons[cell]) * M_PER_LON
    out = np.where(dlat * dlat + dlon * dlon <= radius_m * radius_m)[0]
    cache[key] = out
    return out


# ── Movimento sobre G^r (restrição 8) ────────────────────────────────────────
def _res_adj(inst: dict) -> list[list[tuple[int, float]]]:
    adj = inst.get("_res_adj")
    if adj is not None:
        return adj
    m = n_positions(inst)
    adj = [[] for _ in range(m)]
    for p, q, t in inst["res_net"]["arcs"]:
        adj[int(p)].append((int(q), float(t)))
        adj[int(q)].append((int(p), float(t)))     # malha viária bidirecional
    inst["_res_adj"] = adj
    return adj


def _dijkstra_positions(inst: dict, src: int) -> tuple[np.ndarray, np.ndarray]:
    """Tempos e predecessores de `src` a toda posição, sobre G^r. Memorizado
    por origem: as rotas reconsultam as mesmas origens sem parar."""
    cache = inst.setdefault("_res_dist_cache", {})
    hit = cache.get(src)
    if hit is not None:
        return hit
    adj = _res_adj(inst)
    m = len(adj)
    dist = np.full(m, INF)
    prev = np.full(m, -1, dtype=np.int64)
    dist[src] = 0.0
    heap = [(0.0, int(src))]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    cache[src] = (dist, prev)
    return dist, prev


def move_time(inst: dict, p: int, q: int, res: Resource) -> float:
    """Tempo de deslocamento da posição p à posição q (restrição 8).

    Com G^r: caminho mínimo sobre a malha viária, escalado pela velocidade do
    recurso. Sem G^r (instâncias antigas): linha reta fora de estrada, que é o
    que o simulador sempre fez entre alvos sucessivos.
    """
    if res.kind == "air" or not has_res_net(inst):
        return _straight_min(inst, p, q, res.speed_mpm)
    dist, _ = _dijkstra_positions(inst, int(p))
    t = float(dist[int(q)])
    if not np.isfinite(t):                 # componentes desconexas da malha
        return _straight_min(inst, p, q, res.speed_mpm)
    return t / max(res.speed_mult, 1e-6)


def move_path(inst: dict, p: int, q: int) -> list[int]:
    """Nós de G^r percorridos de p a q (para a checagem de segurança)."""
    if not has_res_net(inst):
        return [int(p), int(q)]
    _, prev = _dijkstra_positions(inst, int(p))
    path = [int(q)]
    while path[-1] != int(p):
        nxt = int(prev[path[-1]])
        if nxt < 0:
            return [int(p), int(q)]        # inalcançável: trata como reta
        path.append(nxt)
    return path[::-1]


def _delay_field(inst: dict, plan: Plan, units: dict[int, Unit],
                 identity_cover: bool) -> tuple[np.ndarray, dict[int, set[int]]]:
    """delay_out[i] = Σ t_fr dos ataques que cobrem i  (restrição 12).

    Devolve também, por posição atacada, o conjunto de células cobertas — usado
    nas janelas temporais (20)-(23).
    """
    n = inst["n_nodes"]
    delay = np.zeros(n)
    cover: dict[int, set[int]] = {}
    for a in plan.attacks:
        res = units[a.unit].resource
        cells = (np.array([a.pos], dtype=np.int64) if identity_cover
                 else covered_cells(inst, a.pos, res.a_r_m))
        cover.setdefault(a.pos, set()).update(int(c) for c in cells)
        if res.t_fr == INF:
            delay[cells] = INF
        else:
            finite = np.isfinite(delay[cells])
            idx = cells[finite]
            delay[idx] += res.t_fr
    return delay, cover


# ══════════════════════════════════════════════════════════════════════════════
# Avaliador único
# ══════════════════════════════════════════════════════════════════════════════
def dist_celulas(inst: dict, pos: int) -> np.ndarray:
    """Distância, em metros, da posição `pos` a CADA célula de fogo.

    Memorizada por posição: o avaliador é chamado milhões de vezes e a
    geometria não muda.
    """
    cache = inst.setdefault("_dist_cel_cache", {})
    hit = cache.get(int(pos))
    if hit is not None:
        return hit
    plons, plats = position_coords(inst)
    lons = np.asarray(inst["lons"], dtype=float)
    lats = np.asarray(inst["lats"], dtype=float)
    dlat = (lats - float(plats[pos])) * M_PER_LAT
    dlon = (lons - float(plons[pos])) * M_PER_LON
    out = np.hypot(dlat, dlon)
    cache[int(pos)] = out
    return out


def dist_frente(inst: dict, pos: int, t: float, tf: np.ndarray) -> float:
    """Distância da posição `pos` à FRENTE DE FOGO no instante `t`.

    A frente, em `t`, é o conjunto de células já alcançadas pelo fogo
    (`tf <= t`). Devolve a distância à mais próxima delas, em metros, ou
    infinito se nada queimou ainda.

    É a grandeza que classifica o ataque: a guarnição que chega junto da frente
    está combatendo a chama (DIRETO); a que chega longe dela está erguendo uma
    linha à frente do fogo (INDIRETO).
    """
    queimadas = tf <= t
    if not queimadas.any():
        return INF
    return float(dist_celulas(inst, pos)[queimadas].min())


def espacamento_celulas(inst: dict) -> float:
    """Distância entre centros de células vizinhas, em metros.

    É o LIMIAR PADRÃO que separa ataque direto de indireto, e é geometria da
    grade, não constante escolhida. Para hexágono pointy-top de circunraio R, a
    área é 1,5·√3·R² e o espaçamento é √3·R — donde `√3·√(área/(1,5·√3))`.

    Derivar em vez de fixar importa: a 2 km o espaçamento é ~3460 m, a 1 km é
    ~1730 m. Um valor cravado em metros classificaria tudo como direto numa
    resolução e tudo como indireto na outra.
    """
    area_km2 = float(inst["params"].get("hex_area_km2", 0.0))
    if area_km2 <= 0:
        return 1000.0                    # sem geometria: cai no raio de ataque
    raio_m = math.sqrt(area_km2 / (1.5 * math.sqrt(3.0))) * 1000.0
    return math.sqrt(3.0) * raio_m


def tipo_do_ataque(inst: dict, pos: int, t: float, tf: np.ndarray,
                   limiar_m: float) -> str:
    """'direct' se a posição está a até `limiar_m` da frente; 'indirect' senão.

    DIVERGÊNCIA DECLARADA EM RELAÇÃO A [EA]
        Em [EA] o conjunto de recursos R é particionado em D (direto) e E
        (indireto): o TIPO É DO RECURSO, fixo, e uma unidade indireta ataca
        indiretamente onde quer que esteja. Aqui o tipo é derivado da GEOMETRIA
        de cada ataque.

        A razão é operacional: numa central de comando a mesma guarnição ataca
        a chama quando está sobre ela e abre aceiro quando está à frente dela —
        quem decide é a posição, não a lotação. Manter o tipo fixo permitia que
        uma guarnição "indireta" colada na frente de fogo fosse avaliada pelas
        janelas do ataque indireto, o que não descreve nada real.

        Efeito colateral bem-vindo: some uma decisão arbitrária (quantas
        unidades de cada tipo despachar) e o modelo fica mais simples.
    """
    return ("direct" if dist_frente(inst, pos, t, tf) <= limiar_m
            else "indirect")


def _straight_min(inst: dict, i: int, j: int, speed_mpm: float) -> float:
    """Linha reta entre duas POSIÇÕES de ataque, à velocidade dada."""
    lons, lats = position_coords(inst)
    dlat = (float(lats[j]) - float(lats[i])) * M_PER_LAT
    dlon = (float(lons[j]) - float(lons[i])) * M_PER_LON
    return math.hypot(dlat, dlon) / speed_mpm


def _first_leg_min(inst: dict, unit: Unit, pos: int) -> float:
    """Posto → primeira posição de ataque, pela malha viária.

    Com G^r, os tempos estão em `travel_pos` (posto → posição); sem ele, em
    `travel` (posto → célula), que é a convenção antiga e continua servindo o
    código legado sem alteração.
    """
    key = (int(unit.station_id), int(pos))
    table = inst["travel_pos"] if has_res_net(inst) else inst["travel"]
    t = table.get(key)
    if t is None:
        raise KeyError(f"sem tempo de viagem posto {unit.station_id} → "
                       f"posição {pos}")
    return float(t)


def evaluate(
    inst: dict,
    plan: Plan,
    horizon: float,
    *,
    burn_rule: str = "timed",
    attacked_burns: bool = True,
    identity_cover: bool = False,
    check_windows: bool = True,
    check_safety: bool = True,
    safety_primeira_perna: bool = True,
    rota_segura: bool = False,
    water_capacity: bool = True,
    tipo_limiar_m: float | None = None,
    direto_espera_fogo: bool = True,
) -> EvalResult:
    """Avalia um plano: devolve (Z1, Z2, Z3, Z4) e a viabilidade.

    burn_rule      : "timed" (padrão, fiel a [EA]) ou "legacy"
                     (alcançabilidade do código antigo). Ver o cabeçalho.
    attacked_burns : só vale em "timed" — a célula atacada conta como queimada?
                     True = [EA]; False = semântica do simulador antigo.
    identity_cover : ignora a^r e cobre apenas a própria célula (equivalente ao
                     modelo atual do simulador).
    check_windows  : valida as janelas (20)-(23); desligar só para diagnóstico.
    check_safety   : valida a segurança (14) ao longo do caminho em G^r; sem
                     G^r na instância, não há caminho a percorrer e nada é feito.
    rota_segura    : False (PADRÃO, reproduz todas as campanhas até 15/11/2026)
                     fixa o caminho mínimo em G^r e rejeita a perna se ele
                     violar a segurança. True procura DESVIO seguro antes de
                     rejeitar — ver `chegada_segura`. Aproxima a rota-decisão
                     de [EA], restrições (6)-(8) e (17).

        MEDIDO ANTES DE IMPLEMENTAR, em 1.866 pernas que a frota poderia
        querer (8 instâncias, plano do feixe, partida no instante real):
        em mediana por instância, 51,2% têm caminho mínimo inseguro, e 17,0%
        dessas têm desvio seguro — 7,2% das pernas eram rejeitadas pela rota
        fixa, não pelo fogo. O desvio custa 16,9 min em mediana.

        FICA DESLIGADO POR PADRÃO porque muda o avaliador, e todo número já
        medido sai dele. Ligar exige rodar de novo as campanhas que se quiser
        comparar. O MIP (`optimize/mip_ea.py`) continua com caminho mínimo:
        com a chave ligada, heurística e MIP deixam de resolver o mesmo
        problema, e a comparação entre eles precisa dizer isso.
    tipo_limiar_m  : se dado, o tipo do ataque (direto/indireto) NÃO vem do
                     recurso e sim da distância à frente de fogo no instante da
                     chegada: até `tipo_limiar_m` metros é direto, além disso é
                     indireto. Ver `tipo_do_ataque` para a divergência
                     declarada em relação a [EA]. None = comportamento de [EA].
    direto_espera_fogo : True (PADRÃO E DECISÃO DO PROJETO, fiel a [EA]) faz o
                     ataque direto cumprir (16) — a unidade permanece até
                     `t^f + d^r`, porque ataque direto é combater a chama e
                     isso exige estar lá quando ela chega.

        A ALTERNATIVA `False` FOI MEDIDA E REJEITADA
            `False` faz a unidade trabalhar `d^r` desde a CHEGADA e seguir.
            Medido, sobre o mesmo plano em 12 instâncias reais:

                [EA] fiel                     44,7 min de ocupação, 66% espera
                só classificação por distância 25,7 min,            42% espera
                classificação + sem espera     15,0 min,             0% espera

            Zera a espera, e o conjunto queimado não muda (a contenção vale
            pelo CONJUNTO de posições atacadas, restrição 12, não pelo tempo
            parado — ver test_sem_espera_nao_altera_o_que_queima).

            REJEITADA mesmo assim, por razão de modelagem: sem a espera, a
            guarnição "direta" ergue a linha e vai embora antes de o fogo
            chegar, que é a definição do ataque INDIRETO. Os dois viram a mesma
            operação e a partição D/E de [EA] perde sentido. Mantém-se a
            literatura.

            A opção fica no código para reproduzir a medição acima, não para
            uso. Quem quiser presença de verdade precisa de `x^{ru}_p` com
            componente temporal — o que muda o MIP, não só o avaliador.
    """
    if burn_rule not in ("timed", "legacy"):
        raise ValueError(f"burn_rule desconhecida: {burn_rule!r}")
    n = inst["n_nodes"]
    w = np.asarray(inst["node_weight"], dtype=float)
    hex_km2 = float(inst["params"]["hex_area_km2"])
    units = {u.idx: u for u in plan.units}
    viol: list[str] = []
    offenders: list[tuple[int, int]] = []

    for u, seq in plan.routes.items():
        if u not in units:
            raise KeyError(f"plano refere unidade inexistente: {u}")
        res = units[u].resource
        if len(seq) > res.g_r:
            viol.append(f"unidade {u}: {len(seq)} ataques > g_r={res.g_r}")
            offenders += [(u, k) for k in range(res.g_r, len(seq))]
        if len(set(a.pos for a in seq)) != len(seq):
            viol.append(f"unidade {u}: posição atacada mais de uma vez")

    # ── 1-2. atrasos e propagação ─────────────────────────────────────────────
    b0 = free_arrival(inst)
    delay, cover = _delay_field(inst, plan, units, identity_cover)
    tf = arrival(inst, delay_out=delay, legacy_dag=(burn_rule == "legacy"))

    # ── 3. tempos da rota (restrições 7-10) ───────────────────────────────────
    route_span = 0.0
    for u, seq in plan.routes.items():
        if not seq:
            continue
        res = units[u].resource
        t_depart = res.n_r                      # (12) sai do posto após preparo
        prev: int | None = None
        for k, a in enumerate(seq):
            leg = (_first_leg_min(inst, units[u], a.pos) if prev is None
                   else move_time(inst, prev, a.pos, res))
            a.t_arrive = t_depart + leg         # (13)
            a.desvio_min, a.caminho = 0.0, None  # o Attack pode ser reavaliado
            # SEGURANCA DO TRAJETO. Entre ataques, sempre. Na PRIMEIRA perna
            # (posto -> 1o ataque), so sob `safety_primeira_perna`.
            #
            # LIGADO POR PADRAO desde 27/09/2026.
            #
            # A isencao era DIVERGENCIA de [EA] e de [IA]: o Dijkstra
            # modificado do artigo roda precisamente "between base l^r and
            # attack node k" — a primeira perna e a que eles MAIS
            # explicitamente verificam. Ela nasceu de limitacao tecnica (o
            # posto nao era no de G^r, nao havia caminho a percorrer), nao de
            # decisao de modelagem, e ficou silenciosa desde o inicio.
            #
            # MEDIDO antes de ligar, em 60 planos de 10 instancias: 17 deles
            # (28%) deixavam de ser viaveis com a verificacao. Atingia os tres
            # metodos por igual (feixe 6, gulosa 6, PRH 4), entao a comparacao
            # entre eles nunca foi injusta — o que estava errado era a
            # VALIDADE OPERACIONAL dos planos: 28% mandavam a guarnicao
            # atravessar o fogo para chegar ao primeiro alvo.
            #
            # `safety_primeira_perna=False` reproduz os numeros anteriores a
            # esta data.
            origem = prev
            if origem is None and safety_primeira_perna:
                origem = inst.get("station_pos", {}).get(int(units[u].station_id))
            if check_safety and origem is not None:
                v = _safety_violations(inst, u, res, origem, a.pos,
                                       t_depart, tf)
                if v and rota_segura:
                    # o caminho mínimo é inseguro: há desvio? O atraso do
                    # desvio é medido sobre G^r e somado à perna, de modo que
                    # a primeira perna preserve a entrada/saída fora de
                    # estrada já contida em `travel_pos`.
                    t_seg, cam = chegada_segura(inst, res, origem, a.pos,
                                                t_depart, tf)
                    if np.isfinite(t_seg):
                        t_min = t_depart + move_time(inst, origem, a.pos, res)
                        a.desvio_min = max(0.0, t_seg - t_min)
                        a.caminho = cam
                        a.t_arrive += a.desvio_min
                        v = []
                if v:
                    viol += v
                    offenders.append((u, k))
            cells = cover.get(a.pos, {a.pos})
            tf_cov = [tf[c] for c in cells if np.isfinite(tf[c])]
            # O tipo do ataque: do RECURSO (como em [EA]) ou derivado da
            # distância à frente de fogo no instante da chegada. Ver
            # `tipo_do_ataque` para a divergência declarada.
            tipo = (res.attack if tipo_limiar_m is None
                    else tipo_do_ataque(inst, a.pos, a.t_arrive, tf,
                                        tipo_limiar_m))
            a.kind = tipo
            if tipo == "direct" and direto_espera_fogo:
                # (19) e (21): fica até a supressão terminar em toda a cobertura
                last = max(tf_cov) if tf_cov else a.t_arrive
                a.t_depart = max(a.t_arrive, last) + res.d_r
            else:
                # Trabalha d^r e segue. Ver `direto_espera_fogo` no cabeçalho de
                # `evaluate` para a divergência de (16).
                a.t_depart = a.t_arrive + res.d_r         # (19)

            if check_windows:
                v = _window_violations(u, k, a, res, cells, tf, horizon,
                                       tipo=tipo)
                if v:
                    viol += v
                    offenders.append((u, k))
            # a próxima perna parte DAQUI e DESTE instante — sem isto a rota
            # não acumula tempo e o múltiplo ataque sai de graça
            t_depart = a.t_depart
            prev = a.pos
        # (Z4) duração da rota: sai do posto e a ele retorna. O retorno usa o
        # mesmo tempo rodoviário da ida (a malha é tratada como simétrica).
        back = _first_leg_min(inst, units[u], seq[-1].pos)
        route_span += (seq[-1].t_depart + back) - res.n_r

        if water_capacity:
            cap = _water_capacity(inst, res)
            if len(seq) > cap:
                viol.append(f"unidade {u}: {len(seq)} ataques > capacidade de "
                            f"água ({cap})")
                offenders += [(u, k) for k in range(cap, len(seq))]

    # ── 4-5. objetivos ────────────────────────────────────────────────────────
    if burn_rule == "legacy":
        blocked = {c for cells in cover.values() for c in cells}
        burned = legacy_burned(inst, blocked, horizon, b0)
    else:
        burned = {i for i in range(n) if tf[i] <= horizon}
        if not attacked_burns:
            for cells in cover.values():
                burned -= cells
    Z1 = float(sum(w[i] for i in burned))
    Z2 = len(burned) * hex_km2
    Z3 = float(sum(units[u].resource.c_r for u in plan.used_units))
    Z4 = float(route_span)
    pop = inst.get("node_pop")
    Zpop = (0.0 if pop is None
            else float(sum(float(pop[i]) for i in burned)))

    return EvalResult(Z1=Z1, Z2=Z2, Z3=Z3, Z4=Z4, Zpop=Zpop,
                      feasible=not viol, violations=viol,
                      offenders=sorted(set(offenders)), t_fire=tf,
                      burned=burned, n_attacks=len(plan.attacks), plan=plan)


def path_is_safe(inst: dict, res: Resource, p: int, q: int, t_start: float,
                 tf: np.ndarray) -> bool:
    """A unidade consegue ir de p a q sem ser alcançada pelo fogo no caminho?

    Versão booleana de `_safety_violations`, para quem só precisa decidir (o
    ambiente de RL testa isto a cada ação candidata)."""
    return not _safety_violations(inst, -1, res, p, q, t_start, tf)


def _safety_violations(inst: dict, u: int, res: Resource, p: int, q: int,
                       t_start: float, tf: np.ndarray) -> list[str]:
    """Restrição (14): em nó da rota que NÃO é posição de ataque, a unidade tem
    de partir antes de o fogo alcançar qualquer célula que torne aquele nó
    inseguro (raio s^r). Percorre o caminho de p a q sobre G^r acumulando o
    tempo, e compara com t^f das células no raio.

    Recursos aéreos não têm interação de segurança com o fogo ([EA], Seção 3).
    """
    if res.kind == "air" or res.s_r_m <= 0.0 or not has_res_net(inst):
        return []
    path = move_path(inst, p, q)
    out: list[str] = []
    t = t_start
    for a_node, b_node in zip(path, path[1:]):
        t += move_time(inst, a_node, b_node, res)
        if b_node == q:                      # o destino é posição de ataque
            break
        for cell in unsafe_cells(inst, b_node, res.s_r_m):
            if np.isfinite(tf[cell]) and t > tf[cell] + 1e-6:
                out.append(f"unidade {u}: passa pelo nó {b_node} em "
                           f"{t:.1f} min, com o fogo na célula {cell} desde "
                           f"{tf[cell]:.1f} min (segurança)")
                break
    return out


def chegada_segura(inst: dict, res: Resource, p: int, q: int, t_start: float,
                   tf: np.ndarray) -> tuple[float, list[int]]:
    """Chegada mais cedo de p a q por caminho SEGURO em G^r, e o caminho.

    O PROBLEMA
        Em [EA] a rota é decisão: as variáveis `w^{ru}_pq` escolhem os arcos, e
        a restrição (17) proíbe pisar nó que o fogo já tornou inseguro. O
        modelo pode, portanto, DESVIAR. Este avaliador fixava o caminho mínimo
        (`move_path`) e, se ele violasse (17), declarava a perna inviável —
        rejeitando planos que o modelo do capítulo aceita.

    A REGRA
        Cada nó v de G^r tem um prazo: min{t^f_i : v ∈ S^r_i}, o instante em
        que o fogo alcança a primeira célula que o torna inseguro. Um Dijkstra
        sobre o INSTANTE DE CHEGADA descarta todo nó que seria pisado depois
        do prazo. Como os tempos de arco são estáticos e não negativos, chegar
        mais cedo nunca prejudica: se o rótulo mínimo de um nó já estoura o
        prazo, nenhum caminho por ele serve. O resultado é exato para a
        viabilidade, não heurístico.

        Origem e destino ficam isentos, como em `_safety_violations` e na
        (17): são posições de ataque, e a relação delas com o fogo é regida
        pelas janelas (20)-(23).

    O QUE NÃO É
        Não é a rota que [EA] escolheria. O capítulo minimiza a duração total
        das rotas, objetivo (26), depois de Z1 e Z3; aqui se toma a chegada
        mais cedo perna a perna. Para viabilidade as duas coincidem; para Z4
        podem diferir. É aproximação mais próxima da literatura, não
        equivalência.

    Devolve (instante de chegada, caminho); (INF, []) se não há caminho seguro.
    """
    p, q = int(p), int(q)
    adj = _res_adj(inst)
    escala = max(res.speed_mult, 1e-6)
    prazo: dict[int, float] = {}

    def prazo_de(v: int) -> float:
        d = prazo.get(v)
        if d is None:
            d = INF
            for cell in unsafe_cells(inst, v, res.s_r_m):
                if tf[cell] < d:
                    d = float(tf[cell])
            prazo[v] = d
        return d

    melhor = {p: float(t_start)}
    pai = {p: -1}
    heap = [(float(t_start), p)]
    while heap:
        t, u = heapq.heappop(heap)
        if t > melhor.get(u, INF):
            continue
        if u == q:
            caminho = [q]
            while pai[caminho[-1]] >= 0:
                caminho.append(pai[caminho[-1]])
            return t, caminho[::-1]
        for v, w in adj[u]:
            tv = t + w / escala
            if v != q and tv > prazo_de(v) + 1e-6:
                continue                     # o fogo chegou antes da unidade
            if tv < melhor.get(v, INF):
                melhor[v] = tv
                pai[v] = u
                heapq.heappush(heap, (tv, v))
    return INF, []


def unsafe_cells(inst: dict, pos: int, radius_m: float) -> np.ndarray:
    """Células de fogo cujo incêndio torna a posição `pos` insegura — é o mesmo
    conjunto de `covered_cells`, com o raio de segurança em vez do de ataque."""
    return covered_cells(inst, pos, radius_m)


def _window_violations(u: int, k: int, a: Attack, res: Resource,
                       cells: set[int], tf: np.ndarray,
                       horizon: float, tipo: str | None = None) -> list[str]:
    """Janelas de ataque direto (20)-(21) e indireto (22)-(23) + horizonte.

    `tipo` sobrepõe `res.attack` quando o tipo é derivado da geometria."""
    tipo = tipo or res.attack
    out: list[str] = []
    tag = f"unidade {u}, ataque {k} em {a.pos}"
    if a.t_arrive > horizon:
        out.append(f"{tag}: chega em {a.t_arrive:.1f} > horizonte {horizon:.0f}")
    for c in cells:
        if not np.isfinite(tf[c]):
            continue                      # o fogo nunca chega: nada a respeitar
        if tipo == "direct":
            if a.t_arrive > tf[c] + 1e-6:                       # (20)
                out.append(f"{tag}: chega depois do fogo em {c} "
                           f"({a.t_arrive:.1f} > {tf[c]:.1f})")
        else:
            if a.t_arrive + res.d_r > tf[c] + 1e-6:             # (22)
                out.append(f"{tag}: não conclui a obra antes do fogo em {c}")
            if a.t_depart > tf[c] + 1e-6:                       # (23)
                out.append(f"{tag}: não se retira antes do fogo em {c}")
    return out


def _water_capacity(inst: dict, res: Resource) -> int:
    """Nº de engajamentos por tanque — mesma conta do simulador e do MIP."""
    P = inst["params"]
    try:
        return max(1, int(P["water_tank_l"] /
                          max(P["water_use_lpm"] * res.d_r, 1e-6)))
    except KeyError:
        return res.g_r


# ══════════════════════════════════════════════════════════════════════════════
# Conveniências
# ══════════════════════════════════════════════════════════════════════════════
# Razão entre raio de ataque e espaçamento da grade de fogo em [EA]: a Tab. 2
# dá a^r = 1000 m e a Tab. 1 dá resolução de fogo de 2000 m. É a RAZÃO que
# define a geometria da cobertura, não o valor absoluto.
RAZAO_RAIO_EA = 0.5


def raio_ataque(inst: dict) -> float:
    """a^r derivado da geometria da grade — medido, não cravado.

    POR QUE NÃO COPIAR OS 1000 m DE [EA]
        Copiamos o valor absoluto e herdamos outra geometria: a grade deste
        projeto tem 3471 m entre centros de célula, contra 2000 m em [EA], de
        modo que a mesma circunferência cobre menos da paisagem.

        MEDIDO com a^r = 1000 m fixo, sobre TODAS as posições de G^r em três
        instâncias: 66% a 71% delas não cobriam célula nenhuma, e nenhuma
        cobria mais de uma. O F^r_i de [EA] havia degenerado para algo PIOR
        que `identity_cover` — dois terços da malha viária eram posições de
        ataque que não atacavam nada.

        Com a razão de [EA] preservada (a^r = 1735 m a 2 km de resolução):
        11% cobrem zero, 87% cobrem uma, 1% cobrem duas.

    Mesma lógica de `tipo_do_ataque`: parâmetro que depende da geometria é
    derivado dela, senão troca de significado a cada resolução.
    """
    return RAZAO_RAIO_EA * espacamento_celulas(inst)


def make_units(inst: dict, n_direct: int = 3, n_indirect: int = 0,
               direct: Resource = BARRIER_DIRECT,
               indirect: Resource = EA_INDIRECT,
               raio_derivado: bool = True) -> list[Unit]:
    """Unidades lotadas nos postos mais próximos da instância, na ordem dada.

    `raio_derivado` (padrão) ajusta a^r à geometria da grade por
    `raio_ataque`. Desligue-o apenas para reproduzir números anteriores a
    26/09/2026, quando a^r ficava cravado em 1000 m.
    """
    if raio_derivado:
        a_r = raio_ataque(inst)
        direct = replace(direct, a_r_m=a_r)
        indirect = replace(indirect, a_r_m=a_r)
    stations = list(inst["stations"])
    need = n_direct + n_indirect
    if len(stations) < need:
        raise ValueError(f"instância tem {len(stations)} postos, "
                         f"insuficientes para {need} unidades")
    units = [Unit(idx=i, resource=direct, station_id=stations[i])
             for i in range(n_direct)]
    units += [Unit(idx=n_direct + i, resource=indirect,
                   station_id=stations[n_direct + i])
              for i in range(n_indirect)]
    return units


@dataclass(frozen=True)
class Prioridade:
    """Quanto pesa cada objetivo de WUI na decisão. Soma 1.

    area     — conter área, qualquer área
    protecao — poupar célula protegida (cidade, TI, UC)
    pessoas  — poupar gente (grade populacional do IBGE)
    """
    area: float = 0.0
    protecao: float = 1.0
    pessoas: float = 0.0

    def __post_init__(self) -> None:
        soma = self.area + self.protecao + self.pessoas
        if soma <= 0:
            raise ValueError("ao menos um objetivo precisa de peso > 0")
        if abs(soma - 1.0) > 1e-6:
            raise ValueError(f"as prioridades devem somar 1 (somam {soma:.4f})")

    @property
    def rotulo(self) -> str:
        return (f"a{self.area:.2f}_p{self.protecao:.2f}_g{self.pessoas:.2f}")


def pesos_por_prioridade(inst: dict, horizon: float,
                         prio: Prioridade) -> np.ndarray:
    """Escreve `node_weight` a partir de uma priorização entre os objetivos.

    POR QUE ISTO SUBSTITUI O omega = 50
        O artigo fixava omega = 50 para célula protegida e 1 para as demais.
        MEDIDO: como nenhuma instância tem mais de 43 células comuns ameaçadas,
        UMA protegida valia mais que TODAS as comuns juntas em 50 de 50
        instâncias — isto é, a ponderação reproduzia exatamente a ordem
        lexicográfica que o texto dizia substituir, e variar omega de 1 a 200
        não mudava uma única célula.

        Aqui a prioridade é explícita, some o número mágico, e a varredura
        produz a fronteira de compromisso que o pré-projeto promete.

    A NORMALIZAÇÃO É O QUE TORNA OS TRÊS COMPARÁVEIS
        As escalas são incomensuráveis: área conta 1 por célula, proteção é
        indicador, população chega a 117 mil numa célula e tem mediana 25.
        Somar cru faria população dominar tudo, sempre, para qualquer
        prioridade.

        Cada objetivo é normalizado pelo TOTAL EM RISCO naquela instância, de
        modo que a contribuição de cada um é a FRAÇÃO daquilo que se perde:

            w_i = p_area·(1/A) + p_prot·(prot_i/P) + p_pop·(pop_i/G)

        com A = nº de células ameaçadas, P = nº de protegidas ameaçadas e
        G = população ameaçada. Assim Z1 = Σ w_i·y_i é a média ponderada das
        três frações perdidas, vive em [0, 1] e é comparável entre prioridades
        e entre instâncias.

        Objetivo cujo total em risco é zero (instância sem área protegida, por
        exemplo) tem seu termo anulado — não há o que perder ali, e dividir por
        zero inventaria prioridade.
    """
    n = inst["n_nodes"]
    b0 = free_arrival(inst)
    ameacada = np.asarray(b0, dtype=float) <= horizon
    prot = np.asarray(inst.get("protected", np.zeros(n)), dtype=bool)
    pop = np.asarray(inst.get("node_pop", np.zeros(n)), dtype=float)

    A = float(ameacada.sum())
    P = float((prot & ameacada).sum())
    G = float(pop[ameacada].sum())

    w = np.zeros(n, dtype=float)
    if prio.area > 0 and A > 0:
        w += prio.area / A
    if prio.protecao > 0 and P > 0:
        w += prio.protecao * prot.astype(float) / P
    if prio.pessoas > 0 and G > 0:
        w += prio.pessoas * pop / G
    if not w.any():
        # nenhuma dimensão tem o que perder: cai na contagem de células, para
        # que a instância ainda seja resolvível em vez de ter objetivo nulo
        w[:] = 1.0 / max(A, 1.0)
    inst["node_weight"] = w
    return w


def burned_weight(inst: dict, burned: Iterable[int]) -> float:
    w = np.asarray(inst["node_weight"], dtype=float)
    return float(sum(w[i] for i in burned))


if __name__ == "__main__":
    print("ea_model: núcleo do ataque estendido (T1/T2). "
          "Avaliador único: evaluate(inst, plan, horizon).")
