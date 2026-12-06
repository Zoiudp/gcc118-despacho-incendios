#!/usr/bin/env python3
"""
mip_dpr.py — Modelo MIP (Fase 2) para Despacho, Posicionamento e Roteamento de
recursos no ataque inicial a incêndios, sobre a INSTÂNCIA hexagonal extraída por
dpr_instance.build_instance (Fase 0). Resolvido com Gurobi (preferencial, requer
licença) OU SCIP via PySCIPOpt (open source, Apache 2.0 — sem licença).

Em relação a Alvelos et al. (2025) — mesma base (rede de fogo via MTT + objetivo
lexicográfico) — este modelo ACRESCENTA quatro extensões:
  (1) Reaproveitamento de guarnições: cada recurso ataca uma SEQUÊNCIA de nós
      (roteamento/ordenação no tempo).
  (2) Logística de água: o tanque limita o nº de engajamentos por recurso
      (capacidade), com reabastecimento opcional.
  (3) Prioridade de áreas protegidas: peso alto (node_weight) p/ cidades/TIs/UCs
      no objetivo de área queimada.
  (4) Grade hexagonal isotrópica: herdada da instância (6 vizinhos por célula).

ACOPLAMENTO supressão→fogo (a lacuna preenchida): um nó "controlado" (recurso o
ataca a tempo, antes da chegada livre do fogo) BLOQUEIA a propagação a partir
dele. A área queimada é a parte alcançável da rede de fogo evitando os nós
controlados — portanto, DEPENDENTE DA DECISÃO.

Formulação (tempo contínuo, big-M; DAG pela ordem de chegada livre b0):
  Variáveis: burn[i], ctrl[i], z[r,i], a[i] (instante de controle), ord[r,i,j],
             used[r], ref[r] (refis, opcional).
  Núcleo de fogo:  burn[s]=1 (focos);  burn[i]+ctrl[i] ≤ 1;
                   burn[j] ≥ burn[i] − ctrl[i] − ctrl[j]   ∀ arco (i→j) no DAG.
  Controle:        ctrl[i] = Σ_r z[r,i];   a[i] ≤ b0[i]  (atacar antes do fogo).
  Roteamento/reuso: a[j] ≥ a[i] + viagem(i,j) + engaje − M(1−ord[r,i,j]);
                   1ª tarefa da rota: a[i] ≥ viagem(posto_r,i) + engaje
                   − M(1−z) − M·Σ_j ord[r,j,i]  (a cota rodoviária só vale se
                   i não tem predecessor — mesma semântica do simulador).
  Água:            Σ_i z[r,i] ≤ N_eng·(1+ref[r]).
  Objetivo lexicográfico: (1) min Σ w_i·burn[i]; (2) min Σ used[r];
                          (3) min Σ a[i].
  No Gurobi, via setObjectiveN (multiobjetivo nativo). No SCIP, por resoluções
  SEQUENCIAIS: minimiza o objetivo k, fixa "obj_k ≤ ótimo_k + tol" e passa ao
  k+1 — mesmo ótimo lexicográfico, procedimento explícito.

Backends: solver="auto" (padrão) tenta Gurobi e, se indisponível — inclusive
falha de LICENÇA em runtime, não só de import —, cai para o SCIP; "gurobi" e
"scip" forçam. O gap reportado (mip_gap) refere-se sempre ao objetivo PRIMÁRIO
(área ponderada).

Uso:
    from wildfire.databridge.dpr_instance import build_instance
    from wildfire.optimize.mip_dpr import solve_dpr_mip
    inst = build_instance(app, bbox, app._ignition_idxs)
    res  = solve_dpr_mip(inst, n_resources=4, horizon=90, time_limit=300)
"""
from __future__ import annotations
import heapq
import numpy as np

try:
    import gurobipy as gp
    from gurobipy import GRB
    _HAS_GUROBI = True
except Exception:                       # pragma: no cover
    _HAS_GUROBI = False

try:
    import pyscipopt
    _HAS_SCIP = True
except Exception:                       # pragma: no cover
    _HAS_SCIP = False

HAS_SOLVER = _HAS_GUROBI or _HAS_SCIP

import wildfire.core.simulador_hexagonal as S

# Ataque direto a um nó (engajar/segurar a frente naquela célula). Independe do
# tamanho da célula — representa o knock-down direto (estilo Alvelos), não a
# construção de linha através da célula inteira.
ENGAGE_MIN = 15.0


def _free_fire_arrival(n: int, arcs, foci) -> np.ndarray:
    """Dijkstra multi-fonte na rede de fogo da instância → chegada livre b0[i]."""
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i, j, t in arcs:
        adj[i].append((j, t))
    b0 = np.full(n, np.inf)
    heap = []
    for s in foci:
        if b0[s] > 0:
            b0[s] = 0.0
            heapq.heappush(heap, (0.0, s))
    while heap:
        d, u = heapq.heappop(heap)
        if d > b0[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < b0[v]:
                b0[v] = nd
                heapq.heappush(heap, (nd, v))
    return b0


# ── Preparação comum aos backends ───────────────────────────────────────────────
def _prepare(inst: dict, n_resources: int, horizon: float, engage_min: float,
             max_candidates: int, flame_length_max: float | None = None) -> dict:
    """Deriva da instância tudo que a formulação usa (independe do solver).

    flame_length_max: se dado, células com comprimento de chama acima do limiar
    (inseguras) são excluídas dos candidatos a controle (segurança, recursos
    terrestres — o MIP atual é terrestre)."""
    n      = inst["n_nodes"]
    arcs   = inst["fire_arcs"]
    foci   = list(inst["foci"])
    w      = np.asarray(inst["node_weight"], dtype=float)
    lons   = np.asarray(inst["lons"]); lats = np.asarray(inst["lats"])
    flame  = np.asarray(inst.get("node_flame", np.zeros(n)), dtype=float)
    stations = inst["stations"]
    travel = inst["travel"]              # (station_id, node_local) -> min
    P      = inst["params"]

    # Chegada livre do fogo e conjunto alcançável dentro do horizonte
    b0 = _free_fire_arrival(n, arcs, foci)
    R  = [i for i in range(n) if b0[i] <= horizon]
    Rset = set(R)
    foci = [s for s in foci if s in Rset]
    # DAG: fogo flui do menor para o maior b0
    dag = [(i, j, t) for (i, j, t) in arcs
           if i in Rset and j in Rset and b0[i] < b0[j]]

    # Candidatos a controle = alcançáveis não-focos, priorizando chegada cedo;
    # células inseguras (chama alta) removidas quando há limiar de segurança
    unsafe = (set(i for i in range(n) if flame[i] > flame_length_max)
              if flame_length_max is not None else set())
    cand = [i for i in R if i not in foci and i not in unsafe]
    cand.sort(key=lambda i: b0[i])
    C = cand[:max_candidates]
    Cset = set(C)

    res_ids = list(stations[:n_resources])
    if not res_ids:
        raise ValueError("Instância sem postos para despacho.")

    # Água: nº de engajamentos por tanque
    n_eng = max(1, int(P["water_tank_l"] /
                       max(P["water_use_lpm"] * engage_min, 1e-6)))

    def tnode(i: int, j: int) -> float:
        dlat = (lats[j] - lats[i]) * S.m_per_lat
        dlon = (lons[j] - lons[i]) * S.m_per_lon
        return float(np.hypot(dlat, dlon) / S.SPEED_OFFROAD_BASE)

    return dict(
        R=R, Cset=Cset, C=C, dag=dag, foci=foci, b0=b0, w=w, P=P,
        res_ids=res_ids, travel=travel, tnode=tnode, n_eng=n_eng,
        horizon=horizon, engage_min=engage_min,
        M=horizon + 10.0 * 60.0,         # big-M generoso (min)
    )


def _pack_result(prep: dict, status, gap, runtime_s: float, sol: dict | None,
                 solver_name: str, dual_bound: float | None = None) -> dict:
    """Monta o dict de resultado (mesmas chaves nos dois backends).

    sol=None → sem solução incumbente (equivale a SolCount==0).
    dual_bound → limite inferior CERTIFICADO da área ponderada (objetivo
    primário); com ele, mede-se a otimalidade da incumbente mesmo quando o MIP
    não prova o ótimo dentro do tempo. None se indisponível."""
    R, C, w, P = prep["R"], prep["C"], prep["w"], prep["P"]
    if sol is not None:
        burned_nodes = [i for i in R if sol["burn"][i] > 0.5]
        ctrl_nodes   = [i for i in R if sol["ctrl"][i] > 0.5]
        obj_w = float(sum(w[i] * sol["burn"][i] for i in R))
        assign = {}
        for r in prep["res_ids"]:
            seq = sorted([i for i in C if sol["z"][(r, i)] > 0.5],
                         key=lambda i: sol["a"][i])
            if seq:
                assign[r] = [(int(i), round(float(sol["a"][i]), 1)) for i in seq]
    else:
        burned_nodes, ctrl_nodes, obj_w, assign = [], [], None, {}
    area_km2  = len(burned_nodes) * P["hex_area_km2"]
    free_area = len(R) * P["hex_area_km2"]              # tudo arde sem ação
    return {
        "status":        status,
        "solver":        solver_name,
        "n_nodes_reach": len(R),
        "n_candidates":  len(C),
        "n_resources":   len(prep["res_ids"]),
        "burned_nodes":  burned_nodes,
        "controlled":    ctrl_nodes,
        "area_burned_km2": area_km2,
        "area_free_km2":   free_area,
        "area_avoided_km2": max(free_area - area_km2, 0.0),
        "obj_burned_weighted": obj_w,
        "mip_gap":       gap,
        "dual_bound":    dual_bound,
        "runtime_s":     runtime_s,
        "assignments":   assign,
    }


# ── Backend Gurobi (multiobjetivo nativo) ───────────────────────────────────────
def _solve_gurobi(prep: dict, allow_refill: bool, time_limit: float,
                  mip_gap: float, verbose: bool) -> dict:
    R, C, Cset = prep["R"], prep["C"], prep["Cset"]
    foci, dag, b0, w = prep["foci"], prep["dag"], prep["b0"], prep["w"]
    res_ids, travel, tnode = prep["res_ids"], prep["travel"], prep["tnode"]
    n_eng, M = prep["n_eng"], prep["M"]
    horizon, engage_min = prep["horizon"], prep["engage_min"]

    m = gp.Model("DPR")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit  = time_limit
    if mip_gap > 0:
        m.Params.MIPGap = mip_gap

    burn = m.addVars(R, vtype=GRB.BINARY, name="burn")
    ctrl = m.addVars(R, vtype=GRB.BINARY, name="ctrl")
    z    = m.addVars(res_ids, C, vtype=GRB.BINARY, name="z")
    a    = m.addVars(C, lb=0.0, ub=horizon, name="a")
    used = m.addVars(res_ids, vtype=GRB.BINARY, name="used")
    ordv = m.addVars([(r, i, j) for r in res_ids
                      for i in C for j in C if i != j],
                     vtype=GRB.BINARY, name="ord")
    if allow_refill:
        ref = m.addVars(res_ids, lb=0, ub=3, vtype=GRB.INTEGER, name="ref")

    # ── Núcleo do fogo (acoplamento com bloqueio) ──────────────────────────────
    for s in foci:
        m.addConstr(burn[s] == 1)
        if s in ctrl:
            m.addConstr(ctrl[s] == 0)
    for i in R:
        m.addConstr(burn[i] + ctrl[i] <= 1)
        if i not in Cset:
            m.addConstr(ctrl[i] == 0)        # só nós candidatos podem ser controlados
    for (i, j, _t) in dag:
        ci = ctrl[i] if i in ctrl else 0
        cj = ctrl[j] if j in ctrl else 0
        m.addConstr(burn[j] >= burn[i] - ci - cj)

    # ── Controle ↔ recursos ────────────────────────────────────────────────────
    for i in C:
        m.addConstr(ctrl[i] == gp.quicksum(z[r, i] for r in res_ids))
        m.addConstr(a[i] <= b0[i] + M * (1 - ctrl[i]))   # atacar antes do fogo

    # ── Roteamento / reuso / água ──────────────────────────────────────────────
    for r in res_ids:
        for i in C:
            m.addConstr(used[r] >= z[r, i])
            t1 = travel[(r, i)]               # tempo posto r → nó i (rodoviário)
            # cota rodoviária SÓ vale p/ a 1ª tarefa da rota: se i tem
            # predecessor (Σ ord[r,j,i] ≥ 1), quem manda é o encadeamento
            # off-road abaixo — mesma semântica do simulador/DispatchEnv
            m.addConstr(a[i] >= t1 + engage_min - M * (1 - z[r, i])
                        - M * gp.quicksum(ordv[r, j, i]
                                          for j in C if j != i))
        cap = n_eng * (1 + (ref[r] if allow_refill else 0))
        m.addConstr(gp.quicksum(z[r, i] for i in C) <= cap)
        for i in C:
            for j in C:
                if i == j:
                    continue
                m.addConstr(ordv[r, i, j] <= z[r, i])
                m.addConstr(ordv[r, i, j] <= z[r, j])
                m.addConstr(a[j] >= a[i] + tnode(i, j) + engage_min
                            - M * (1 - ordv[r, i, j]))
        for i in C:
            for j in C:
                if i < j:
                    m.addConstr(ordv[r, i, j] + ordv[r, j, i]
                                >= z[r, i] + z[r, j] - 1)

    # ── Objetivo lexicográfico (Gurobi multiobjetivo) ──────────────────────────
    m.ModelSense = GRB.MINIMIZE
    m.setObjectiveN(gp.quicksum(w[i] * burn[i] for i in R), index=0,
                    priority=3, name="area_ponderada")
    m.setObjectiveN(gp.quicksum(used[r] for r in res_ids), index=1,
                    priority=2, name="custo_despacho")
    m.setObjectiveN(gp.quicksum(a[i] for i in C), index=2,
                    priority=1, name="duracao_rotas")

    m.optimize()

    try:                                    # MIPGap não existe em multiobjetivo
        gap = m.MIPGap if m.SolCount else None
    except Exception:
        gap = None
    try:                                    # limite dual do objetivo primário
        db = float(m.ObjBound) if m.SolCount else None
    except Exception:                       # multiobjetivo nem sempre expõe bound
        db = None
    sol = None
    if m.SolCount:
        sol = {
            "burn": {i: burn[i].X for i in R},
            "ctrl": {i: ctrl[i].X for i in R},
            "a":    {i: a[i].X for i in C},
            "z":    {(r, i): z[r, i].X for r in res_ids for i in C},
        }
    return _pack_result(prep, int(m.Status), gap, m.Runtime, sol, "gurobi",
                        dual_bound=db)


# ── Backend SCIP (lexicográfico por resoluções sequenciais) ─────────────────────
def _solve_scip(prep: dict, allow_refill: bool, time_limit: float,
                mip_gap: float, verbose: bool) -> dict:
    from pyscipopt import Model, quicksum

    R, C, Cset = prep["R"], prep["C"], prep["Cset"]
    foci, dag, b0, w = prep["foci"], prep["dag"], prep["b0"], prep["w"]
    res_ids, travel, tnode = prep["res_ids"], prep["travel"], prep["tnode"]
    n_eng, M = prep["n_eng"], prep["M"]
    horizon, engage_min = prep["horizon"], prep["engage_min"]

    m = Model("DPR")
    if not verbose:
        m.hideOutput()

    def _set_limits():
        m.setParam("limits/time", float(time_limit))
        if mip_gap > 0:
            m.setParam("limits/gap", float(mip_gap))

    _set_limits()

    burn = {i: m.addVar(vtype="B", name=f"burn[{i}]") for i in R}
    ctrl = {i: m.addVar(vtype="B", name=f"ctrl[{i}]") for i in R}
    z    = {(r, i): m.addVar(vtype="B", name=f"z[{r},{i}]")
            for r in res_ids for i in C}
    a    = {i: m.addVar(vtype="C", lb=0.0, ub=horizon, name=f"a[{i}]")
            for i in C}
    used = {r: m.addVar(vtype="B", name=f"used[{r}]") for r in res_ids}
    ordv = {(r, i, j): m.addVar(vtype="B", name=f"ord[{r},{i},{j}]")
            for r in res_ids for i in C for j in C if i != j}
    if allow_refill:
        ref = {r: m.addVar(vtype="I", lb=0, ub=3, name=f"ref[{r}]")
               for r in res_ids}

    # ── Núcleo do fogo (acoplamento com bloqueio) ──────────────────────────────
    for s in foci:
        m.addCons(burn[s] == 1)
        m.addCons(ctrl[s] == 0)
    for i in R:
        m.addCons(burn[i] + ctrl[i] <= 1)
        if i not in Cset:
            m.addCons(ctrl[i] == 0)          # só nós candidatos podem ser controlados
    for (i, j, _t) in dag:
        m.addCons(burn[j] >= burn[i] - ctrl[i] - ctrl[j])

    # ── Controle ↔ recursos ────────────────────────────────────────────────────
    for i in C:
        m.addCons(ctrl[i] == quicksum(z[r, i] for r in res_ids))
        m.addCons(a[i] <= b0[i] + M * (1 - ctrl[i]))     # atacar antes do fogo

    # ── Roteamento / reuso / água ──────────────────────────────────────────────
    for r in res_ids:
        for i in C:
            m.addCons(used[r] >= z[r, i])
            t1 = travel[(r, i)]               # tempo posto r → nó i (rodoviário)
            # cota rodoviária só p/ a 1ª tarefa da rota (v. backend Gurobi)
            m.addCons(a[i] >= t1 + engage_min - M * (1 - z[r, i])
                      - M * quicksum(ordv[r, j, i] for j in C if j != i))
        cap = n_eng * (1 + (ref[r] if allow_refill else 0))
        m.addCons(quicksum(z[r, i] for i in C) <= cap)
        for i in C:
            for j in C:
                if i == j:
                    continue
                m.addCons(ordv[r, i, j] <= z[r, i])
                m.addCons(ordv[r, i, j] <= z[r, j])
                m.addCons(a[j] >= a[i] + tnode(i, j) + engage_min
                          - M * (1 - ordv[r, i, j]))
        for i in C:
            for j in C:
                if i < j:
                    m.addCons(ordv[r, i, j] + ordv[r, j, i]
                              >= z[r, i] + z[r, j] - 1)

    def _extract():
        return {
            "burn": {i: m.getVal(burn[i]) for i in R},
            "ctrl": {i: m.getVal(ctrl[i]) for i in R},
            "a":    {i: m.getVal(a[i]) for i in C},
            "z":    {(r, i): m.getVal(z[r, i]) for r in res_ids for i in C},
        }

    # ── Objetivo lexicográfico: 3 estágios sequenciais ─────────────────────────
    obj1 = quicksum(w[i] * burn[i] for i in R)
    obj2 = quicksum(used[r] for r in res_ids)
    obj3 = quicksum(a[i] for i in C)

    # Estágio 1: área ponderada (objetivo primário — gap reportado daqui)
    m.setObjective(obj1, "minimize")
    m.optimize()
    t_total = m.getSolvingTime()
    status  = m.getStatus()
    if m.getNSols() == 0:
        return _pack_result(prep, status, None, t_total, None, "scip")
    z1  = m.getObjVal()
    gap = m.getGap()
    if not np.isfinite(gap) or gap > 1e19:   # sem limite dual → gap indefinido
        gap = None
    db = m.getDualbound()                     # LB certificado de Σ w·burn (obj. 1)
    if not np.isfinite(db) or abs(db) > 1e19:
        db = None
    sol = _extract()                          # antes do freeTransform (apaga sols)

    # Estágios 2 e 3: fixa o objetivo anterior (± tol) e minimiza o próximo.
    # Falha aqui NÃO invalida o resultado: mantém a solução do estágio anterior
    # (ótima no objetivo primário).
    try:
        m.freeTransform()
        m.addCons(obj1 <= z1 + 1e-6 * max(1.0, abs(z1)))
        m.setObjective(obj2, "minimize")
        _set_limits()
        m.optimize()
        t_total += m.getSolvingTime()
        if m.getNSols():
            z2  = m.getObjVal()
            sol = _extract()
            m.freeTransform()
            m.addCons(obj2 <= z2 + 1e-6 * max(1.0, abs(z2)))
            m.setObjective(obj3, "minimize")
            _set_limits()
            m.optimize()
            t_total += m.getSolvingTime()
            if m.getNSols():
                sol = _extract()
    except Exception as exc:                  # pragma: no cover
        if verbose:
            print(f"[mip_dpr/scip] estágios secundários falharam ({exc}); "
                  "mantendo a solução ótima do objetivo primário.")

    return _pack_result(prep, status, gap, t_total, sol, "scip", dual_bound=db)


def solve_dpr_mip(
    inst: dict,
    n_resources: int = 4,
    horizon: float = 90.0,
    engage_min: float = ENGAGE_MIN,
    allow_refill: bool = False,
    max_candidates: int = 25,
    time_limit: float = 300.0,
    mip_gap: float = 0.0,
    verbose: bool = True,
    solver: str = "auto",
    flame_length_max: float | None = None,
) -> dict:
    """Resolve o MIP do DPR para a instância. Devolve dict com solução/limites.

    solver: "auto" (Gurobi se disponível, senão SCIP — inclusive quando o
    Gurobi falha em runtime por licença), "gurobi" ou "scip".
    flame_length_max: limiar de segurança (chama [m]); células inseguras são
    excluídas dos candidatos (opt-in; None = sem restrição, comportamento antigo)."""
    if solver not in ("auto", "gurobi", "scip"):
        raise ValueError(f"solver desconhecido: {solver!r}")
    if not HAS_SOLVER:
        raise RuntimeError(
            "Nenhum solver MIP encontrado. Instale 'pip install pyscipopt' "
            "(SCIP, open source) ou o Gurobi (licença acadêmica) + "
            "'pip install gurobipy'.")

    prep = _prepare(inst, n_resources, horizon, engage_min, max_candidates,
                    flame_length_max=flame_length_max)

    if solver == "gurobi" or (solver == "auto" and _HAS_GUROBI):
        if not _HAS_GUROBI:
            raise RuntimeError("gurobipy não encontrado (solver='gurobi').")
        try:
            return _solve_gurobi(prep, allow_refill, time_limit, mip_gap,
                                 verbose)
        except Exception as exc:
            # Falha típica: licença indisponível fora da rede da universidade.
            if solver == "gurobi" or not _HAS_SCIP:
                raise
            print(f"[mip_dpr] Gurobi indisponível em runtime ({exc}); "
                  "caindo para o SCIP.")

    if not _HAS_SCIP:
        raise RuntimeError("pyscipopt não encontrado (solver='scip'). "
                           "Instale com 'pip install pyscipopt'.")
    return _solve_scip(prep, allow_refill, time_limit, mip_gap, verbose)


if __name__ == "__main__":
    print("mip_dpr: Fase 2. Requer uma instância de dpr_instance e um solver. "
          f"Gurobi: {_HAS_GUROBI} | SCIP: {_HAS_SCIP}")
