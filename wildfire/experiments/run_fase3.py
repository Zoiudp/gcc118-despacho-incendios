# -*- coding: utf-8 -*-
"""Fase 3 do trabalho de GCC118: heuristicas contra o exato.

O PROBLEMA
    O enunciado pede heuristica construtiva, busca local ou meta-heuristica, e
    comparacao com o exato. A Fase 2 mostrou que o modelo exato so fecha sobre
    um subconjunto de posicoes de ataque, de modo que "comparar com o exato"
    tem DUAS leituras legitimas e uma ilegitima:

    REGIME A -- onde o exato fecha.
        O MIP recebe as 16 posicoes de maior ganho isolado (o degrau em que
        provou otimalidade em 8 de 8 instancias na Fase 2). Cada heuristica
        recebe EXATAMENTE as mesmas 16 posicoes. O conjunto viavel e o mesmo,
        e ai "a heuristica fica a x% do otimo" e frase verdadeira -- do otimo
        SOBRE ESSAS POSICOES, nao do problema.

    REGIME B -- porte real.
        As heuristicas recebem todas as candidatas (dezenas a mais de cem). O
        exato nao fecha ai; comparam-se as heuristicas entre si.

    ILEGITIMO: comparar heuristica sobre todas as candidatas com exato sobre
    16. Sao conjuntos viaveis diferentes; a diferenca mede o recorte.

OS METODOS
    gulosa      construtiva: insercao por arrependimento (regret-2)
    gulosa+bl   a mesma, seguida de busca local VND ate nao haver melhora
    grasp       construcao aleatorizada + VND, repetida ate o orcamento
    alns        destruicao e reconstrucao adaptativas, ate o orcamento
    feixe       busca em feixe iterada, ate o orcamento
    exato       MIP no SCIP (so no regime A)

    As tres ultimas heuristicas param por RELOGIO. O tempo delas e o orcamento
    que receberam, nao o custo de convergir: no regime A o orcamento e variado
    (1, 3 e 10 s) justamente para ver quanto a qualidade depende dele.

O QUE FICA FIXO
    Instancias (semente 20260918, as mesmas da Fase 2), frota (2 diretas + 1
    indireta, g^r = 3), horizonte, cenario, avaliador. No regime A, o conjunto
    de posicoes: e calculado uma vez por instancia e entregue a todos.

AS VERIFICACOES QUE DIRIAM QUE A MEDIDA ESTA ERRADA
    1. No regime A, com o exato em status `optimal`, NENHUMA heuristica pode
       ter Z1 menor que o dele. Se tiver, o modelo do solver e o avaliador nao
       definem o mesmo conjunto viavel, e o exato nao serve de regua.
    2. No regime A, todo plano de heuristica usa so posicoes do subconjunto.
    3. A busca local nunca piora a construtiva de que parte.
    As tres sao gravadas por linha; `resume` conta as violacoes.

USO
    python -m wildfire.experiments.run_fase3            # campanha completa
    python -m wildfire.experiments.run_fase3 --rapido   # 2 instancias, teste
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

from wildfire.core.ea_model import Plan, evaluate
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO, ROS_MULT
from wildfire.experiments.run_mip_cenarios import (_monta, _unidades,
                                                   escolhe_focos)
from wildfire.heuristics.ea import alns, beam, grasp
from wildfire.heuristics.ea.construct import (candidatas,
                                              candidatas_por_ganho,
                                              greedy_regret)
from wildfire.heuristics.ea.solution import positions_used
from wildfire.optimize.mip_ea import solve_ea_mip
from wildfire.paths import PROJECT_ROOT, RL_DATA

SEMENTE_INST = 20260918
FOCOS_FASE2 = [45587, 57295, 50932, 5147, 46412, 53462, 7290, 55553]
G_R = 3
MAX_POS = 16                  # degrau em que o exato provou 8/8 na Fase 2
LIMITE_MIP = 60.0
ORC_A = (1.0, 3.0, 10.0)      # orcamentos das meta-heuristicas no regime A
# (orcamento, sementes) no regime B. MEDIDO no teste rapido: com 129
# candidatas a gulosa sozinha leva 3,3 s, de modo que em 5 s o GRASP faz uma
# ou duas iteracoes e sai PIOR que a gulosa (34 e 36 contra 32). Cinco
# segundos medem o orcamento, nao o metodo. A comparacao principal usa 20 s,
# o orcamento do artigo; os 5 s ficam como ponto da curva qualidade x tempo.
ORC_B = ((5.0, (0,)), (20.0, (0, 1, 2)))
SEMENTES_BL = (0, 1, 2)
N_INST_B = 16
PRAZO_BL = 10.0               # teto da busca local; ela para sozinha antes
SOLVER = "scip"

SAIDA = RL_DATA / "fase3.csv"
COLUNAS = ["run_id", "inicio", "commit", "regime", "inst", "foco", "n_cand",
           "n_pool", "metodo", "orcamento_s", "semente", "Z1", "base_Z1",
           "n_ataques", "viavel", "tempo_s", "status", "gap_solver",
           "dual_bound", "n_vars", "n_cons", "solver", "dentro_do_pool"]


def _commit() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                           cwd=PROJECT_ROOT, capture_output=True, text=True,
                           timeout=20).stdout.strip()
        sujo = subprocess.run(["git", "status", "--porcelain", "--", "wildfire"],
                              cwd=PROJECT_ROOT, capture_output=True, text=True,
                              timeout=20).stdout.strip()
        return h + ("+sujo" if sujo else "")
    except Exception:
        return "?"


def _linha(base, **kw):
    d = dict.fromkeys(COLUNAS, "")
    d.update(base)
    d.update(kw)
    return d


def _heuristicas(inst, units, pool, orcamentos, sementes_bl):
    """Gera (metodo, orcamento, semente, Decoded, tempo) para um conjunto de
    posicoes. `pool=None` significa todas as candidatas."""
    kw = dict(KW) if pool is None else dict(KW, pool=list(pool))
    livres = list(candidatas(inst, HORIZONTE) if pool is None else pool)

    t = time.perf_counter()
    g = greedy_regret(inst, units, HORIZONTE, **kw)
    tg = time.perf_counter() - t
    yield "gulosa", "", "", g, tg

    for s in sementes_bl:
        rng = np.random.default_rng(s)
        t = time.perf_counter()
        bl = grasp.busca_local(inst, units, HORIZONTE, g, livres, rng,
                               time.perf_counter() + PRAZO_BL, **KW)
        # o tempo da gulosa+bl inclui a construcao de que ela parte
        yield "gulosa+bl", "", s, bl, tg + (time.perf_counter() - t)

    for orc, sementes in orcamentos:
        for s in sementes:
            for nome, mod in (("grasp", grasp), ("alns", alns),
                              ("feixe", beam)):
                t = time.perf_counter()
                d = mod.solve(inst, units, HORIZONTE, orc, s, **kw)
                yield nome, orc, s, d, time.perf_counter() - t


def roda(focos_a, focos_b, saida, cab) -> None:
    from wildfire.experiments.bancada import carrega_app
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)

    tmp = saida.with_suffix(".parcial.csv")
    f = open(tmp, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLUNAS)
    w.writeheader()

    def grava(linha):
        w.writerow(linha)
        f.flush()

    todos = list(dict.fromkeys(list(focos_a) + list(focos_b)))
    for k, g in enumerate(todos, start=1):
        inst = _monta(app, g, ROS_MULT)
        units = _unidades(inst, G_R)
        base = evaluate(inst, Plan(units, {}), HORIZONTE, **KW).Z1
        cand = list(candidatas(inst, HORIZONTE))
        # aquece os caches da instancia FORA do relogio: sem isto o primeiro
        # metodo cronometrado paga a cobertura e os caminhos minimos de todos
        greedy_regret(inst, units, HORIZONTE, **KW)
        comum = dict(cab, inst=k, foco=g, n_cand=len(cand),
                     base_Z1=round(base, 2))
        print("inst %d/%d foco %d |C|=%d base=%.0f"
              % (k, len(todos), g, len(cand), base), flush=True)

        if g in focos_a:
            pool = candidatas_por_ganho(inst, units, HORIZONTE, MAX_POS,
                                        units[0].resource.a_r_m, **KW)
            ca = dict(comum, regime="A", n_pool=len(pool))
            t = time.perf_counter()
            try:
                r = solve_ea_mip(inst, units, HORIZONTE, max_pos=MAX_POS,
                                 pos_fixas=list(pool), time_limit=LIMITE_MIP,
                                 solver=SOLVER, **KW)
                res = r["res"]
                usadas = {int(a.pos) for a in r["plan"].attacks}
                # o solver recebeu as posicoes que as heuristicas recebem?
                assert list(r.get("pos", pool)) == list(pool), "subconjunto difere"
                grava(_linha(
                    ca, metodo="exato", orcamento_s=LIMITE_MIP,
                    Z1=round(res.Z1, 2), n_ataques=res.n_attacks,
                    viavel=int(res.feasible),
                    tempo_s=round(time.perf_counter() - t, 3),
                    status=r.get("status"),
                    gap_solver=("" if r.get("gap") is None
                                else round(float(r["gap"]), 6)),
                    dual_bound=("" if r.get("dual_bound") is None
                                else round(float(r["dual_bound"]), 2)),
                    n_vars=r.get("n_vars"), n_cons=r.get("n_cons"),
                    solver=SOLVER,
                    dentro_do_pool=int(usadas <= set(pool))))
                print("   A exato Z1=%.0f %s %.1fs"
                      % (res.Z1, r.get("status"), time.perf_counter() - t),
                      flush=True)
            except Exception as e:
                grava(_linha(ca, metodo="exato", status="erro: %s"
                             % type(e).__name__, solver=SOLVER,
                             tempo_s=round(time.perf_counter() - t, 3)))
                print("   A exato ERRO %s" % type(e).__name__, flush=True)

            for nome, orc, s, d, dt in _heuristicas(
                    inst, units, pool, [(o, (0,)) for o in ORC_A], (0,)):
                grava(_linha(
                    ca, metodo=nome, orcamento_s=orc, semente=s,
                    Z1=round(d.res.Z1, 2), n_ataques=len(d.plan.attacks),
                    viavel=int(d.res.feasible), tempo_s=round(dt, 3),
                    dentro_do_pool=int(positions_used(d.seqs) <= set(pool))))

        if g in focos_b:
            cb = dict(comum, regime="B", n_pool=len(cand))
            for nome, orc, s, d, dt in _heuristicas(inst, units, None,
                                                    ORC_B, SEMENTES_BL):
                grava(_linha(
                    cb, metodo=nome, orcamento_s=orc, semente=s,
                    Z1=round(d.res.Z1, 2), n_ataques=len(d.plan.attacks),
                    viavel=int(d.res.feasible), tempo_s=round(dt, 3),
                    dentro_do_pool=1))

    f.close()
    os.replace(tmp, saida)          # nome definitivo = execucao concluida
    print("-> %s" % saida, flush=True)


def resume(saida) -> int:
    """Conta as violacoes das tres verificacoes. Zero em todas, ou a campanha
    nao serve de evidencia."""
    L = list(csv.DictReader(open(saida, encoding="utf-8")))
    v1 = v2 = v3 = 0
    for g in sorted({x["foco"] for x in L}):
        A = [x for x in L if x["foco"] == g and x["regime"] == "A"]
        ex = [x for x in A if x["metodo"] == "exato"]
        if ex and ex[0]["status"] == "optimal":
            z = float(ex[0]["Z1"])
            v1 += sum(1 for x in A if x["metodo"] != "exato"
                      and float(x["Z1"]) < z - 1e-6)
        v2 += sum(1 for x in A if x["dentro_do_pool"] == "0")
        for reg in ("A", "B"):
            R = [x for x in L if x["foco"] == g and x["regime"] == reg]
            gul = [float(x["Z1"]) for x in R if x["metodo"] == "gulosa"]
            if gul:
                v3 += sum(1 for x in R if x["metodo"] == "gulosa+bl"
                          and float(x["Z1"]) > gul[0] + 1e-6)
    # Verificacao 4, acrescentada DEPOIS da primeira campanha: o plano do exato
    # e viavel pelo avaliador? A coluna era gravada e ninguem a conferia. Em
    # 15/11/2026 ela acusou 2 de 8: o modelo do solver relaxa a seguranca da
    # primeira perna e deixa folga no instante do fogo. O valor do exato e,
    # por isso, LIMITE INFERIOR; o plano viavel sai de `fase3_exato_reparo`.
    # Nao entra na soma abaixo porque nao invalida a campanha -- muda a
    # leitura do exato, e a analise ja a faz.
    v4 = sum(1 for x in L if x["metodo"] == "exato" and x["viavel"] == "0")
    print("linhas: %d" % len(L))
    print("verificacao 4 (plano do exato INVIAVEL pelo avaliador): %d  "
          "<- o valor do exato e limite inferior" % v4)
    print("verificacao 1 (heuristica abaixo do exato otimo): %d" % v1)
    print("verificacao 2 (posicao fora do subconjunto):      %d" % v2)
    print("verificacao 3 (busca local piorou a gulosa):      %d" % v3)
    return v1 + v2 + v3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--so-resumo", action="store_true")
    a = ap.parse_args()
    saida = SAIDA.with_name("fase3_rapido.csv") if a.rapido else SAIDA
    if a.so_resumo:
        return 1 if resume(saida) else 0

    n_b = 2 if a.rapido else N_INST_B
    focos = escolhe_focos(max(n_b, 8), SEMENTE_INST)
    assert focos[:8] == FOCOS_FASE2, (
        "as oito primeiras instancias deixaram de ser as da Fase 2: %s" % focos[:8])
    focos_a = focos[:2] if a.rapido else focos[:8]
    focos_b = focos[:n_b]
    cab = dict(run_id=datetime.now().strftime("%Y%m%d-%H%M%S"),
               inicio=datetime.now().isoformat(timespec="seconds"),
               commit=_commit())
    print("run_id %s | commit %s | A: %d inst | B: %d inst"
          % (cab["run_id"], cab["commit"], len(focos_a), len(focos_b)),
          flush=True)
    roda(focos_a, focos_b, saida, cab)
    return 1 if resume(saida) else 0


if __name__ == "__main__":
    sys.exit(main())
