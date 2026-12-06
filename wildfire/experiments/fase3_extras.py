# -*- coding: utf-8 -*-
"""Fase 3 de GCC118: a busca local com amostragem suficiente, e a leitura por
instancia.

O QUE A CAMPANHA PRINCIPAL DEIXOU EM ABERTO
    Em `run_fase3`, a "gulosa + busca local" empatou com a gulosa em todas as
    16 instancias (mediana das sementes). A leitura tentadora era "a gulosa ja
    e otimo local". Ela esta errada, e o motivo e mecanico: `grasp.busca_local`
    nao enumera a vizinhanca -- SORTEIA `tentativas_por_viz` vizinhos, 12 por
    padrao. Zero melhoras em 12 sorteios nao e otimo local.

    MEDIDO em 15/11/2026, 16 instancias, 3 sementes, porte real. Instancias em
    que Z1 melhora sobre a gulosa:
                      em alguma semente   na mediana das sementes   em todas
        12 sorteios           2                      0                  0
        200 sorteios          7                      6                  3
    A amostragem e que era curta. Num caso (foco 45587) a busca local com 200
    sorteios chegou a Z1 = 30, abaixo do melhor valor de GRASP, ALNS e feixe
    com 20 s e tres sementes (32). Os tempos estao na tabela de `fig_fase3`.

O QUE ESTE SCRIPT FAZ
    1. Roda "gulosa + busca local com 200 sorteios" nos DOIS regimes da
       campanha, com as mesmas instancias, frota, subconjunto e avaliador, e
       grava no MESMO esquema de `fase3.csv`, em `fase3_bl200.csv`. A figura e
       as tabelas leem os dois arquivos.
    2. Imprime a leitura por instancia nas 8 em que ha exato.

    Os 12 sorteios continuam na campanha principal como estavam: sao o valor
    padrao do codigo, e a diferenca entre 12 e 200 e resultado, nao acerto.

AS VERIFICACOES
    As mesmas da campanha: no regime A nenhum valor abaixo do exato otimo, e
    nenhuma posicao fora do subconjunto; a busca local nunca piora a gulosa.
    Mais uma, que so existe aqui: o conjunto viavel do regime B contem o do A,
    logo o melhor valor conhecido em B nao pode ser pior que o otimo de A.

USO
    python -m wildfire.experiments.fase3_extras
"""
from __future__ import annotations

import csv
import os
import statistics as st
import sys
import time

import numpy as np

from wildfire.core.ea_model import Plan, evaluate
from wildfire.experiments.run_fase3 import (COLUNAS, FOCOS_FASE2, G_R,
                                            MAX_POS, N_INST_B, SAIDA,
                                            SEMENTE_INST, _commit)
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO, ROS_MULT
from wildfire.experiments.run_mip_cenarios import (_monta, _unidades,
                                                   escolhe_focos)
from wildfire.heuristics.ea import grasp
from wildfire.heuristics.ea.construct import (candidatas,
                                              candidatas_por_ganho,
                                              greedy_regret)
from wildfire.heuristics.ea.solution import positions_used

SAIDA_BL = SAIDA.with_name("fase3_bl200.csv")
SORTEIOS = 200
SEMENTES = (0, 1, 2)
METODO = "gulosa+bl200"


def roda_bl200() -> None:
    from datetime import datetime

    from wildfire.experiments.bancada import carrega_app
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)
    focos = escolhe_focos(N_INST_B, SEMENTE_INST)
    assert focos[:8] == FOCOS_FASE2
    cab = dict(run_id=datetime.now().strftime("%Y%m%d-%H%M%S"),
               inicio=datetime.now().isoformat(timespec="seconds"),
               commit=_commit())

    tmp = SAIDA_BL.with_suffix(".parcial.csv")
    f = open(tmp, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLUNAS)
    w.writeheader()
    for k, g in enumerate(focos, start=1):
        inst = _monta(app, g, ROS_MULT)
        units = _unidades(inst, G_R)
        base = evaluate(inst, Plan(units, {}), HORIZONTE, **KW).Z1
        cand = list(candidatas(inst, HORIZONTE))
        greedy_regret(inst, units, HORIZONTE, **KW)        # aquece os caches
        regimes = [("B", None)]
        if g in FOCOS_FASE2:
            regimes.insert(0, ("A", candidatas_por_ganho(
                inst, units, HORIZONTE, MAX_POS, units[0].resource.a_r_m,
                **KW)))
        for reg, pool in regimes:
            kw = dict(KW) if pool is None else dict(KW, pool=list(pool))
            livres = cand if pool is None else list(pool)
            t = time.perf_counter()
            gul = greedy_regret(inst, units, HORIZONTE, **kw)
            tg = time.perf_counter() - t
            for s in SEMENTES:
                t = time.perf_counter()
                d = grasp.busca_local(
                    inst, units, HORIZONTE, gul, livres,
                    np.random.default_rng(s), time.perf_counter() + 120.0,
                    tentativas_por_viz=SORTEIOS, **KW)
                assert d.Z1 <= gul.Z1 + 1e-9, "a busca local piorou a gulosa"
                linha = dict.fromkeys(COLUNAS, "")
                linha.update(cab, regime=reg, inst=k, foco=g,
                             n_cand=len(cand), n_pool=len(livres),
                             metodo=METODO, semente=s, Z1=round(d.Z1, 2),
                             base_Z1=round(base, 2),
                             n_ataques=len(d.plan.attacks),
                             viavel=int(d.res.feasible),
                             tempo_s=round(tg + time.perf_counter() - t, 3),
                             dentro_do_pool=int(
                                 pool is None
                                 or positions_used(d.seqs) <= set(pool)))
                w.writerow(linha)
                f.flush()
        print("inst %d/%d foco %d" % (k, len(focos), g), flush=True)
    f.close()
    os.replace(tmp, SAIDA_BL)
    print("-> %s" % SAIDA_BL)


def por_instancia() -> int:
    L = list(csv.DictReader(open(SAIDA, encoding="utf-8")))
    L += list(csv.DictReader(open(SAIDA_BL, encoding="utf-8")))
    print("\n=== por instancia, nas 8 com exato (Z1: menor e melhor) ===")
    print("%-7s %5s %6s | %6s | %5s %6s %6s %6s %6s | %7s"
          % ("foco", "|C|", "base", "otimoA", "gulA", "bl200A", "graspA",
             "alnsA", "feixeA", "melhorB"))
    viol = 0
    ev_a, ev_b = [], []
    for g in [str(x) for x in FOCOS_FASE2]:
        A = [x for x in L if x["foco"] == g and x["regime"] == "A"]
        B = [x for x in L if x["foco"] == g and x["regime"] == "B"]
        ex = next(x for x in A if x["metodo"] == "exato")
        zo, base = float(ex["Z1"]), float(ex["base_Z1"])

        def za(m):
            return min(float(x["Z1"]) for x in A if x["metodo"] == m
                       and x["orcamento_s"] in ("", "10.0"))
        melhor_b = min(float(x["Z1"]) for x in B)
        # verificacoes: nada abaixo do otimo em A; B nunca pior que o otimo de A
        viol += sum(1 for x in A if x["metodo"] != "exato"
                    and float(x["Z1"]) < zo - 1e-6)
        viol += sum(1 for x in A if x["dentro_do_pool"] == "0")
        viol += int(melhor_b > zo + 1e-6)
        ev_a.append(100 * (base - zo) / base)
        ev_b.append(100 * (base - melhor_b) / base)
        print("%-7s %5s %6.0f | %6.0f | %5.0f %6.0f %6.0f %6.0f %6.0f | %7.0f"
              % (g, ex["n_cand"], base, zo, za("gulosa"), za(METODO),
                 za("grasp"), za("alns"), za("feixe"), melhor_b))
    d = np.array(ev_b) - np.array(ev_a)
    print("violacoes das verificacoes: %d" % viol)
    print("fogo evitado nas 8: otimo sobre 16 posicoes, mediana %.2f%% | "
          "melhor conhecido com todas, mediana %.2f%%"
          % (st.median(ev_a), st.median(ev_b)))
    print("diferenca pareada (todas - 16): mediana %+.2f p.p.; maior em %d, "
          "igual em %d, menor em %d"
          % (float(np.median(d)), int((d > 1e-9).sum()),
             int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())))
    return viol


def main() -> int:
    if "--so-tabela" not in sys.argv:
        roda_bl200()
    return 1 if por_instancia() else 0


if __name__ == "__main__":
    sys.exit(main())
