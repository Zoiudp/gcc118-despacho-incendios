#!/usr/bin/env python3
"""
run_c1.py — a campanha de comparação entre métodos do artigo.

Substitui `run_paper` e `run_gr`, que testavam subconjuntos diferentes sobre
conjuntos de instâncias diferentes e por isso não cruzavam. Ver
`docs/PLANO_ARTIGO.md`.

CAMADA B — o problema completo, sem restrição de posições
    É esta campanha. Todos os métodos veem TODAS as candidatas, que é o
    problema que uma central de comando enfrenta. O MIP não entra: medido em
    26/09, com `max_pos` irrestrito ele monta modelos de até 65.798 variáveis e
    382.880 restrições, estoura o limite e devolve incumbente PIOR que a de uma
    gulosa 60× mais barata (435 contra 326; 43 contra 31). Como referência de
    otimalidade ele não serve nesse porte.

    A referência de otimalidade vem da CAMADA A, que roda à parte em
    `max_pos = 16`, onde o exato fecha em 7 de 8 instâncias.

O QUE SE VARIA, E O QUE NÃO
    Um fator: o teto `g^r`. `g^r = 1` É o ataque inicial (DPR); `g^r = 3` é o
    estendido, onde a saturação foi medida. Instância, foco, horizonte, frota,
    postos e orçamento são os MESMOS nos dois — a comparação é pareada.

POR QUE 3 SEMENTES EM GRASP E ALNS
    São estocásticos. Com uma semente, o número de um método estocástico é uma
    execução, não um resultado. Feixe, gulosa e PRH são determinísticos e
    rodam uma vez.

    ATENÇÃO NA ANÁLISE: a unidade é a INSTÂNCIA, nunca o par (instância,
    semente). Agregue as sementes antes de testar. Tratar cada semente como
    bloco é pseudo-replicação, e já inverteu um resultado neste projeto —
    13 de 15 pares significativos viraram 2 de 15.

DOIS TEMPOS, QUE NÃO SÃO A MESMA COISA
    `t_decisao_s`  quanto o solver leva para produzir o plano — segundo de CPU.
                   Para feixe, GRASP e ALNS ele é ENTRADA (o orçamento), não
                   resposta: eles param porque o relógio acabou.
    `t_resposta_min` quando a primeira guarnição chega ao primeiro alvo —
                   minuto de incêndio. É o que o pré-projeto chama de tempo de
                   resposta operacional.

Uso:
    python -u -m wildfire.experiments.run_c1 --n-inst 50 --budget 20
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from wildfire.core.ea_model import (EA_DIRECT, EA_INDIRECT, Plan, evaluate,
                                    make_units)
from wildfire.databridge.dpr_instance import build_instance
from wildfire.experiments.run_gr import (HALF, HORIZONTE, N_DIRETAS,
                                         N_INDIRETAS, N_POSTOS, RESOLUCAO,
                                         ROS_MULT)
from wildfire.heuristics import prh as PRH
from wildfire.heuristics.ea import alns, beam, grasp
from wildfire.heuristics.ea.construct import candidatas, greedy_regret
from wildfire.paths import RL_DATA

KW = dict(water_capacity=False)
GS = (1, 3)
COLUNAS = ["inst", "foco", "g_r", "metodo", "semente", "n_cand", "n_celulas",
           "ameacadas", "base_Z1", "Z1", "Z2_km2", "Z3", "Z4_min", "Zpop",
           "n_ataques", "viavel", "t_decisao_s", "t_resposta_min"]

# determinístico -> 1 semente; estocástico -> `n_sementes`
METODOS = {
    "prh":    (False, lambda i, u, h, b, s: PRH.solve_prh(i, u, h, **KW)[1]),
    "gulosa": (False, lambda i, u, h, b, s: greedy_regret(i, u, h, **KW).res),
    "feixe":  (False, lambda i, u, h, b, s: beam.solve(i, u, h, b, 0, **KW).res),
    "grasp":  (True,  lambda i, u, h, b, s: grasp.solve(i, u, h, b, s, **KW).res),
    "alns":   (True,  lambda i, u, h, b, s: alns.solve(i, u, h, b, s, **KW).res),
}


def _unidades(inst, g_r: int):
    """Frota da Tab. 2 de [EA]. O raio de ataque é derivado por `make_units`."""
    return make_units(inst, n_direct=N_DIRETAS, n_indirect=N_INDIRETAS,
                      direct=replace(EA_DIRECT, g_r=g_r),
                      indirect=replace(EA_INDIRECT, g_r=g_r))


def roda(n_inst: int, budget_s: float, n_sementes: int, out_csv: Path,
         seed: int = 20260918, pular: int = 0) -> None:
    from wildfire.experiments.bancada import carrega_app

    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0)
    comb = np.where(app._fuel_ids > 0)[0]
    rng = np.random.default_rng(seed)
    d0, i0 = EA_DIRECT, EA_INDIRECT
    print(f"grade: {app._N} hexágonos | g^r = {GS} | orçamento {budget_s:g}s "
          f"| {n_sementes} sementes nos estocásticos", flush=True)
    print(f"regime: t^fr direto={d0.t_fr:g} indireto={i0.t_fr:g} min "
          f"(Tab. 2 de [EA]) | raio de ataque derivado da grade\n", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    f = open(out_csv, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLUNAS)
    w.writeheader()

    k = tent = aceitas = 0
    t_ini = time.perf_counter()
    while k < n_inst and tent < (n_inst + pular) * 8:
        tent += 1
        g = int(comb[rng.integers(len(comb))])
        cx, cy = float(app._lons[g]), float(app._lats[g])
        inst = build_instance(app, (cx-HALF, cy-HALF, cx+HALF, cy+HALF), [g],
                              n_stations=N_POSTOS, ros_mult=ROS_MULT)
        cand = candidatas(inst, HORIZONTE)
        if len(cand) < 2:
            continue
        aceitas += 1
        if aceitas <= pular:
            continue          # ja coberta pela campanha anterior
        k += 1
        b0 = evaluate(inst, Plan(_unidades(inst, 1), {}), HORIZONTE, **KW)
        ameacadas = len(b0.burned)
        resumo = []
        for g_r in GS:
            u = _unidades(inst, g_r)
            for nome, (estoc, fn) in METODOS.items():
                for s in range(n_sementes if estoc else 1):
                    t0 = time.perf_counter()
                    r = fn(inst, u, HORIZONTE, budget_s, s)
                    dt = time.perf_counter() - t0
                    tr = r.t_primeiro_ataque
                    w.writerow(dict(
                        inst=k, foco=g, g_r=g_r, metodo=nome,
                        semente=(s if estoc else ""), n_cand=len(cand),
                        n_celulas=inst["n_nodes"], ameacadas=ameacadas,
                        base_Z1=round(b0.Z1, 2), Z1=round(r.Z1, 2),
                        Z2_km2=round(r.Z2, 3), Z3=round(r.Z3, 2),
                        Z4_min=round(r.Z4, 1), Zpop=round(r.Zpop, 1),
                        n_ataques=r.n_attacks, viavel=int(r.feasible),
                        t_decisao_s=round(dt, 3),
                        t_resposta_min=("" if math.isinf(tr) else round(tr, 1))))
                    f.flush()          # linha a linha: não perde tudo se cair
                if nome == "feixe":
                    resumo.append(f"g={g_r}:{r.Z1:.0f}")
        falta = (time.perf_counter() - t_ini) / k * (n_inst - k)
        print(f"  inst {k}/{n_inst} (foco {g}): |C|={len(cand)} "
              f"base={b0.Z1:.0f}  " + "  ".join(resumo)
              + f"   [~{falta/60:.0f} min restantes]", flush=True)
    f.close()
    print(f"\n-> {out_csv}  ({time.perf_counter()-t_ini:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-inst", type=int, default=50)
    ap.add_argument("--pular", type=int, default=0,
                    help="salta as N primeiras instancias do MESMO "
                         "fluxo, para estender sem repetir")
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--sementes", type=int, default=3)
    ap.add_argument("--out", type=Path, default=RL_DATA / "c1_metodos.csv")
    a = ap.parse_args()
    roda(a.n_inst, a.budget, a.sementes, a.out, pular=a.pular)


if __name__ == "__main__":
    main()
