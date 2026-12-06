#!/usr/bin/env python3
"""
dpr_benchmark.py — Fase 3: benchmark heurística × MIP exato.

Para um conjunto de INSTÂNCIAS PEQUENAS (recortes da grade), compara, no MESMO
grafo de fogo:
  • o ótimo (ou melhor limite) do MIP (mip_dpr.solve_dpr_mip), e
  • uma heurística gulosa que reproduz a política do simulador (postos mais
    próximos, atacar antes do fogo, reuso e limite de água),
medindo o GAP de otimalidade da heurística (área queimada heur. vs. ótima) e os
tempos. Sustenta a afirmação do artigo: a heurística fica a X% do ótimo em
instâncias pequenas e escala onde o MIP é intratável.

Constrói a grade de forma HEADLESS (sem GUI): instancia o HexFireSimApp por
__new__, injeta um root falso (after no-op) e chama _load_sources/_build_grid.
Reaproveita dpr_instance.build_instance (Fase 0) e o núcleo de barreira (Fase 1).

Uso:
    python dpr_benchmark.py            # resolução grossa, 6 instâncias
A parte MIP requer um solver — Gurobi (licenciado) ou SCIP (pyscipopt, open
source); a heurística roda sem qualquer solver.
"""
from __future__ import annotations
import csv, heapq, time, types
from pathlib import Path
import numpy as np

import wildfire.core.simulador_hexagonal as S
from wildfire.databridge.dpr_instance import build_instance
try:
    from wildfire.optimize.mip_dpr import solve_dpr_mip, HAS_SOLVER
except Exception:
    HAS_SOLVER = False


# ── Grade headless ──────────────────────────────────────────────────────────────
def build_app_headless(resolution_label: str = "Grossa (~8 km)",
                       skip_wind: bool = True,
                       wind_ms: float = 0.0, wind_from_deg: float = 90.0):
    """Carrega as fontes e constrói a grade SEM abrir a GUI.

    skip_wind=True evita o download do vento (ECMWF) — usa campo nulo,
    determinístico/offline. wind_ms>0 INJETA um campo de vento uniforme (m/s,
    vindo de wind_from_deg) — necessário p/ o fogo se espalhar de fato sem rede,
    dando à contenção o que conter."""
    S.set_hex_resolution(S.RESOLUTIONS[resolution_label])
    _orig_from_source = getattr(S.earthkit.data, "from_source", None)
    if skip_wind:
        try:    # faz o bloco de vento de _load_sources cair no except (campo nulo)
            S.earthkit.data.from_source = lambda *a, **k: (_ for _ in ()).throw(
                RuntimeError("vento desativado no benchmark"))
        except Exception:
            pass
    app = S.HexFireSimApp.__new__(S.HexFireSimApp)
    app.root = types.SimpleNamespace(after=lambda *a, **k: None)
    app._territorios = []
    app._set_status = lambda msg: None         # silencia status (sem GUI)
    try:
        app._load_sources()
    finally:
        # restaura o from_source ORIGINAL: o monkeypatch deve valer só durante
        # _load_sources (pular o vento na grade); quem vier depois — p.ex. o
        # fetch_wind_fresh do IncidentSampler — precisa do download real.
        if skip_wind and _orig_from_source is not None:
            S.earthkit.data.from_source = _orig_from_source
    app._build_grid()
    if wind_ms > 0:                            # campo de vento uniforme sintético
        mid = 0.4 * 196.85                     # m/s → ft/min midflame (igual ao app)
        rad = np.radians(wind_from_deg)
        u = -wind_ms * np.sin(rad); v = -wind_ms * np.cos(rad)
        app._U_fpm = np.full(app._N, u * mid)
        app._V_fpm = np.full(app._N, v * mid)
    return app


# ── Reachability com barreira no grafo da instância ─────────────────────────────
def _free_arrival(n, arcs, foci):
    adj = [[] for _ in range(n)]
    for i, j, t in arcs:
        adj[i].append((j, t))
    b0 = np.full(n, np.inf)
    h = []
    for s in foci:
        if b0[s] > 0:
            b0[s] = 0.0; heapq.heappush(h, (0.0, s))
    while h:
        d, u = heapq.heappop(h)
        if d > b0[u]:
            continue
        for v, w in adj[u]:
            if d + w < b0[v]:
                b0[v] = d + w; heapq.heappush(h, (d + w, v))
    return b0


def _burned_with_control(n, arcs, foci, horizon, controlled: set, b0):
    """Conjunto queimado: alcançável dos focos no DAG (ordem b0) evitando os nós
    controlados (que bloqueiam a transmissão a partir de si)."""
    reach = [i for i in range(n) if b0[i] <= horizon]
    order = sorted(reach, key=lambda i: b0[i])
    out = [(i, j) for (i, j, _t) in arcs if b0[i] < b0[j]]
    adj = {i: [] for i in reach}
    rset = set(reach)
    for i, j in out:
        if i in rset and j in rset:
            adj[i].append(j)
    burned = set(s for s in foci if s not in controlled)
    for i in order:                         # topológico por b0
        if i in burned and i not in controlled:
            for j in adj[i]:
                if j not in controlled:
                    burned.add(j)
    return burned


# ── Heurística gulosa (política do simulador) sobre a instância ────────────────
def greedy_heuristic(inst, n_resources, horizon, engage_min):
    n = inst["n_nodes"]; arcs = inst["fire_arcs"]; foci = list(inst["foci"])
    lons = np.asarray(inst["lons"]); lats = np.asarray(inst["lats"])
    travel = inst["travel"]; P = inst["params"]
    stations = inst["stations"][:n_resources]
    b0 = _free_arrival(n, arcs, foci)
    n_eng = max(1, int(P["water_tank_l"] /
                       max(P["water_use_lpm"] * engage_min, 1e-6)))

    def tnode(i, j):
        dlat = (lats[j] - lats[i]) * S.m_per_lat
        dlon = (lons[j] - lons[i]) * S.m_per_lon
        return float(np.hypot(dlat, dlon) / S.SPEED_OFFROAD_BASE)

    cand = [i for i in range(n) if b0[i] <= horizon and i not in foci]
    controlled: set = set()
    crews = [{"pos": None, "sid": s, "t": 0.0, "used": 0} for s in stations]
    # alterna entre guarnições, cada uma ataca o nó atacável de chegada mais cedo
    progress = True
    while progress:
        progress = False
        for c in crews:
            if c["used"] >= n_eng:
                continue
            best = None
            for i in cand:
                if i in controlled:
                    continue
                trav = travel[(c["sid"], i)] if c["pos"] is None else tnode(c["pos"], i)
                a = c["t"] + trav + engage_min
                if a <= b0[i] and (best is None or a < best[1]):
                    best = (i, a)
            if best is not None:
                i, a = best
                controlled.add(i); c["pos"] = i; c["t"] = a; c["used"] += 1
                progress = True
    burned = _burned_with_control(n, arcs, foci, horizon, controlled, b0)
    return {
        "controlled": sorted(controlled),
        "n_controlled": len(controlled),
        "area_burned_km2": len(burned) * P["hex_area_km2"],
        "area_free_km2":   int((b0 <= horizon).sum()) * P["hex_area_km2"],
    }


# ── Campanha de benchmark ───────────────────────────────────────────────────────
def run_benchmark(app, n_instances=6, half_deg=0.6, n_resources=3,
                  horizon=90.0, engage_min=15.0, time_limit=120.0, seed=0,
                  ros_mult=2.0, max_candidates=10, out_csv="dpr_benchmark.csv"):
    rng = np.random.default_rng(seed)
    comb = np.where(app._fuel_ids > 0)[0]
    rows = []
    for k in range(n_instances):
        g = int(comb[rng.integers(len(comb))])
        cx, cy = float(app._lons[g]), float(app._lats[g])
        bbox = (cx - half_deg, cy - half_deg, cx + half_deg, cy + half_deg)
        in_box = [int(i) for i in comb
                  if bbox[0] <= app._lons[i] <= bbox[2]
                  and bbox[1] <= app._lats[i] <= bbox[3]]
        foci = [int(rng.choice(in_box))]
        inst = build_instance(app, bbox, foci, n_stations=max(n_resources, 6),
                              ros_mult=ros_mult)

        t0 = time.time()
        heur = greedy_heuristic(inst, n_resources, horizon, engage_min)
        t_heur = time.time() - t0

        mip = None
        if HAS_SOLVER:
            try:
                mip = solve_dpr_mip(inst, n_resources=n_resources, horizon=horizon,
                                    engage_min=engage_min, max_candidates=max_candidates,
                                    time_limit=time_limit, verbose=False)
            except Exception as exc:
                print(f"inst {k}: MIP falhou ({exc}) — seguindo só com a heurística")

        a_h = heur["area_burned_km2"]
        a_m = mip["area_burned_km2"] if mip else None
        gap = (100.0 * (a_h - a_m) / a_m) if (a_m and a_m > 0) else None
        solver_gap = mip["mip_gap"] if (mip and mip["mip_gap"] is not None) else None
        row = {
            "inst": k, "n_nodes": inst["n_nodes"],
            "heur_area_km2": round(a_h, 2),
            "heur_controlled": heur["n_controlled"],
            "heur_time_s": round(t_heur, 3),
            "mip_area_km2": round(a_m, 2) if a_m is not None else "",
            "mip_controlled": (len(mip["controlled"]) if mip else ""),
            "mip_gap_solver": round(solver_gap, 4) if solver_gap is not None else "",
            "mip_time_s": round(mip["runtime_s"], 1) if mip else "",
            "heur_vs_opt_gap_pct": round(gap, 1) if gap is not None else "",
            "area_free_km2": round(heur["area_free_km2"], 2),
        }
        rows.append(row)
        if mip:
            sg = f"{solver_gap*100:.1f}%" if solver_gap is not None else "n/d"
            gp = f"{gap:.1f}%" if gap is not None else "n/d"
            print(f"inst {k}: n={inst['n_nodes']:4d}  heur={a_h:8.1f}km2 "
                  f"(ctrl {heur['n_controlled']})  opt={a_m:8.1f}km2 "
                  f"(ctrl {len(mip['controlled'])})  gap={gp}  "
                  f"solverGap={sg}  T={mip['runtime_s']:.1f}s")
        else:
            print(f"inst {k}: n={inst['n_nodes']:4d}  heur={a_h:8.1f}km2 "
                  f"(ctrl {heur['n_controlled']})  MIP indisponível (sem solver)")

    if rows:
        p = Path(out_csv)
        with open(p, "w", newline="", encoding="utf-8") as f:
            wri = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wri.writeheader(); wri.writerows(rows)
        print(f"\nResultados -> {p.resolve()}")
    return rows


if __name__ == "__main__":
    # Vento sintético forte → o fogo se espalha (sem rede); instâncias pequenas
    # cabem na licença restrita do Gurobi. Com a licença ACADÊMICA ativa, suba
    # a resolução (ex.: "Detalhada (~2 km)") e max_candidates p/ gaps não-triviais.
    print("Construindo grade (headless, grossa, vento sintetico)...")
    app = build_app_headless("Grossa (~8 km)", skip_wind=True,
                             wind_ms=12.0, wind_from_deg=90.0)
    print(f"Grade pronta: {app._N} hexagonos. Solver MIP: {HAS_SOLVER}")
    run_benchmark(app, n_instances=6, half_deg=0.35, n_resources=2,
                  horizon=180.0, engage_min=15.0, max_candidates=8,
                  time_limit=60.0, seed=7)
