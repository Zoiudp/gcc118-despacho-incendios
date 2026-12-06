# -*- coding: utf-8 -*-
"""Fase 4 de GCC118: o exato com o modelo fiel ao avaliador, no regime A.

O PROBLEMA
    Na Fase 3, o plano ótimo do SCIP foi rejeitado pelo avaliador em 2 de 8
    instâncias. Em 01/12/2026, `mip_ea.solve_ea_mip(fiel=True)` passou a
    escrever as cinco diferenças entre o modelo e o avaliador (ver o docstring
    de `solve_ea_mip`). Falta medir se o modelo novo e o avaliador definem, de
    fato, o mesmo conjunto de planos.
A REGRA: três conferências por instância, todas com asserção
    1. INVARIÂNCIA. Com `fiel=False`, o modelo tem o mesmo número de
       variáveis e de restrições da campanha da Fase 3 (fase3.csv) e dá o
       mesmo Z1. A chave desligada não muda nada.
    2. MECANISMO. Com `fiel=True` e status ótimo, o plano do solver passa no
       avaliador e o objetivo do MIP é igual ao Z1 que o avaliador calcula.
    3. CONFERÊNCIA INVERSA. Todo plano que o avaliador aceita (construtiva,
       busca local, GRASP e o plano reparado do exato antigo), cravado no
       modelo fiel por `fix_seqs`, é viável e tem o mesmo Z1. Junto com a 2,
       é o que diz que os dois conjuntos são o mesmo, nestes planos.
    Se a 2 e a 3 passam e o SCIP prova otimalidade, o valor é o ótimo do
    problema real SOBRE AS 16 POSIÇÕES, e não só um limite.
O QUE NÃO É
    Não prova a igualdade dos conjuntos em geral: a conferência inversa
    cobre os planos testados. Não diz nada sobre o problema com todas as
    candidatas.

USO
    python -m wildfire.experiments.fase4_exato_fiel [--limite 60]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime

import numpy as np

from wildfire.experiments.run_fase3 import (FOCOS_FASE2, G_R, LIMITE_MIP,
                                            MAX_POS, SAIDA as FASE3_CSV,
                                            SOLVER, _commit)
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO, ROS_MULT
from wildfire.experiments.run_mip_cenarios import _monta, _unidades
from wildfire.heuristics.ea import grasp
from wildfire.heuristics.ea.construct import (candidatas_por_ganho,
                                              greedy_regret)
from wildfire.heuristics.ea.solution import decode
from wildfire.optimize.mip_ea import solve_ea_mip
from wildfire.paths import RL_DATA

SAIDA = RL_DATA / "fase4_exato_fiel.csv"
CAMPOS = ["run_id", "commit", "foco", "tipo", "metodo", "status", "gap",
          "dual_bound", "obj", "Z1_aval", "viavel", "n_vars", "n_cons",
          "tempo_s", "n_ataques", "seqs", "limite_s"]
TOL = 1e-6


def _fase3_exato() -> dict[int, dict]:
    with open(FASE3_CSV, encoding="utf-8") as f:
        return {int(r["foco"]): r for r in csv.DictReader(f)
                if r["regime"] == "A" and r["metodo"] == "exato"}


def _seqs(plan) -> dict[int, list[int]]:
    return {int(u): [int(a.pos) for a in s] for u, s in plan.routes.items() if s}


def _planos_aceitos(inst, units, pool, r_legado) -> dict[str, dict]:
    """Planos que o avaliador aceita, sobre as 16 posições, por método."""
    kw = dict(KW, pool=list(pool))
    out = {}
    g = greedy_regret(inst, units, HORIZONTE, **kw)
    out["construtiva"] = g
    for s in (0, 1, 2):
        out["busca_local_200_s%d" % s] = grasp.busca_local(
            inst, units, HORIZONTE, g, list(pool), np.random.default_rng(s),
            time.perf_counter() + 10.0, tentativas_por_viz=200, **KW)
    out["grasp_3s_s0"] = grasp.solve(inst, units, HORIZONTE, 3.0, 0, **kw)
    out["exato_antigo_reparado"] = decode(inst, units, _seqs(r_legado["plan"]),
                                          HORIZONTE, **KW)
    for nome, d in out.items():
        assert d.res.feasible, "plano %s inviável no avaliador" % nome
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limite", type=float, default=LIMITE_MIP)
    a = ap.parse_args()
    from wildfire.experiments.bancada import carrega_app
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)
    ref = _fase3_exato()
    cab = dict(run_id=datetime.now().strftime("%Y%m%d-%H%M%S"), commit=_commit(),
               limite_s=a.limite)
    tmp = SAIDA.with_suffix(".parcial.csv")
    f = open(tmp, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=CAMPOS)
    w.writeheader()
    falhas: list[str] = []

    def grava(**kw):
        w.writerow(dict(cab, **kw))
        f.flush()

    for g in FOCOS_FASE2:
        inst = _monta(app, g, ROS_MULT)
        units = _unidades(inst, G_R)
        pool = candidatas_por_ganho(inst, units, HORIZONTE, MAX_POS,
                                    units[0].resource.a_r_m, **KW)

        # 1. invariância: chave desligada = campanha da Fase 3
        t = time.perf_counter()
        r0 = solve_ea_mip(inst, units, HORIZONTE, max_pos=MAX_POS,
                          pos_fixas=list(pool), time_limit=LIMITE_MIP,
                          solver=SOLVER, **KW)
        dt0 = time.perf_counter() - t
        e = ref[g]
        grava(foco=g, tipo="legado", metodo="exato", status=r0["status"],
              gap=r0["gap"], dual_bound=r0["dual_bound"], obj=r0["obj"],
              Z1_aval=r0["res"].Z1, viavel=int(r0["res"].feasible),
              n_vars=r0["n_vars"], n_cons=r0["n_cons"], tempo_s=round(dt0, 3),
              n_ataques=r0["res"].n_attacks, seqs=json.dumps(_seqs(r0["plan"])))
        if (r0["n_vars"], r0["n_cons"]) != (int(e["n_vars"]), int(e["n_cons"])):
            falhas.append("foco %d: modelo legado mudou de porte" % g)
        if abs(r0["res"].Z1 - float(e["Z1"])) > TOL:
            falhas.append("foco %d: Z1 legado %.2f != fase3 %s"
                          % (g, r0["res"].Z1, e["Z1"]))

        # 2. mecanismo: modelo fiel
        t = time.perf_counter()
        r1 = solve_ea_mip(inst, units, HORIZONTE, max_pos=MAX_POS,
                          pos_fixas=list(pool), time_limit=a.limite,
                          solver=SOLVER, fiel=True, **KW)
        dt1 = time.perf_counter() - t
        grava(foco=g, tipo="fiel", metodo="exato", status=r1["status"],
              gap=r1["gap"], dual_bound=r1["dual_bound"], obj=r1["obj"],
              Z1_aval=r1["res"].Z1, viavel=int(r1["res"].feasible),
              n_vars=r1["n_vars"], n_cons=r1["n_cons"], tempo_s=round(dt1, 3),
              n_ataques=r1["res"].n_attacks, seqs=json.dumps(_seqs(r1["plan"])))
        if r1["obj"] is not None:
            if not r1["res"].feasible:
                falhas.append("foco %d: plano do modelo fiel rejeitado: %s"
                              % (g, r1["res"].violations[:2]))
            if abs(r1["obj"] - r1["res"].Z1) > 1e-4:
                falhas.append("foco %d: obj fiel %.4f != Z1 avaliador %.4f"
                              % (g, r1["obj"], r1["res"].Z1))
        print("foco %5d | legado %s Z1=%.0f viavel=%d %.1fs | fiel %s obj=%s "
              "Z1=%.0f viavel=%d db=%s %.1fs | vars %s->%s cons %s->%s"
              % (g, r0["status"], r0["res"].Z1, r0["res"].feasible, dt0,
                 r1["status"], r1["obj"], r1["res"].Z1, r1["res"].feasible,
                 r1["dual_bound"], dt1, r0["n_vars"], r1["n_vars"],
                 r0["n_cons"], r1["n_cons"]), flush=True)

        # 3. conferência inversa: planos aceitos cravados no modelo fiel
        for nome, d in _planos_aceitos(inst, units, pool, r0).items():
            t = time.perf_counter()
            rf = solve_ea_mip(inst, units, HORIZONTE, max_pos=MAX_POS,
                              pos_fixas=list(pool), time_limit=a.limite,
                              solver=SOLVER, fiel=True, fix_seqs=d.seqs, **KW)
            dtf = time.perf_counter() - t
            grava(foco=g, tipo="fixo", metodo=nome, status=rf["status"],
                  gap=rf["gap"], dual_bound=rf["dual_bound"], obj=rf["obj"],
                  Z1_aval=d.Z1, viavel=1, n_vars=rf["n_vars"],
                  n_cons=rf["n_cons"], tempo_s=round(dtf, 3),
                  n_ataques=d.res.n_attacks, seqs=json.dumps(d.seqs))
            if rf["obj"] is None:
                falhas.append("foco %d: plano %s (Z1=%.0f) inviável no modelo "
                              "fiel (status %s)" % (g, nome, d.Z1, rf["status"]))
            elif abs(rf["obj"] - d.Z1) > 1e-4:
                falhas.append("foco %d: plano %s obj=%.4f != Z1=%.4f"
                              % (g, nome, rf["obj"], d.Z1))
            if (r1["status"] == "optimal" and r1["obj"] is not None
                    and d.Z1 < r1["obj"] - TOL):
                falhas.append("foco %d: plano %s (%.0f) abaixo do ótimo fiel "
                              "(%.0f)" % (g, nome, d.Z1, r1["obj"]))

    f.close()
    os.replace(tmp, SAIDA)
    print("-> %s" % SAIDA)
    print("FALHAS: %d" % len(falhas))
    for x in falhas:
        print("  " + x)
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
