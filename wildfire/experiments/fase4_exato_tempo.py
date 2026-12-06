# -*- coding: utf-8 -*-
"""Fase 4 de GCC118: a curva qualidade x tempo do exato, no regime A.

O PROBLEMA
    O enunciado exige o gráfico de qualidade da solução contra tempo, com
    heurísticas e exato juntos. As heurísticas do regime A têm um ponto por
    orçamento (fase3.csv). O exato só tinha o ponto final.
A REGRA
    O modelo fiel (`solve_ea_mip(fiel=True)`) roda sobre as mesmas 16
    posições com limites de tempo crescentes. Cada limite é uma resolução nova
    (o SCIP não é retomado), e grava a melhor solução encontrada, o limite
    dual, os nós de Branch & Bound e os cortes aplicados. Uma última rodada
    desliga os separadores de planos de corte, para medir o que eles fazem.
O QUE NÃO É
    Não é o perfil de uma única execução: cada ponto é uma execução própria,
    e o presolve se repete em cada uma.

USO
    python -m wildfire.experiments.fase4_exato_tempo
"""
from __future__ import annotations

import csv
import os
import time

from wildfire.experiments.run_fase3 import FOCOS_FASE2, G_R, MAX_POS, _commit
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO, ROS_MULT
from wildfire.experiments.run_mip_cenarios import _monta, _unidades
from wildfire.heuristics.ea.construct import candidatas_por_ganho
from wildfire.optimize.mip_ea import solve_ea_mip
from wildfire.paths import RL_DATA

LIMITES = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 60.0)
SAIDA = RL_DATA / "fase4_exato_tempo.csv"
CAMPOS = ["commit", "foco", "cortes", "limite_s", "status", "obj", "Z1_aval",
          "viavel", "dual_bound", "gap", "nos", "cortes_aplicados", "raiz_dual",
          "tempo_s"]


def main() -> int:
    from wildfire.experiments.bancada import carrega_app
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)
    commit = _commit()
    tmp = SAIDA.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        for g in FOCOS_FASE2:
            inst = _monta(app, g, ROS_MULT)
            units = _unidades(inst, G_R)
            pool = candidatas_por_ganho(inst, units, HORIZONTE, MAX_POS,
                                        units[0].resource.a_r_m, **KW)
            rodadas = [(True, lim) for lim in LIMITES] + [(False, 60.0)]
            for cortes, lim in rodadas:
                t = time.perf_counter()
                r = solve_ea_mip(inst, units, HORIZONTE, max_pos=MAX_POS,
                                 pos_fixas=list(pool), time_limit=lim,
                                 solver="scip", fiel=True,
                                 sem_cortes=not cortes, **KW)
                tem = r["obj"] is not None
                w.writerow(dict(
                    commit=commit, foco=g, cortes=int(cortes), limite_s=lim,
                    status=r["status"], obj=r["obj"] if tem else "",
                    Z1_aval=r["res"].Z1 if tem else "",
                    viavel=int(r["res"].feasible) if tem else "",
                    dual_bound=r["dual_bound"], gap=r["gap"],
                    nos=r.get("nos"), cortes_aplicados=r.get("cortes_aplicados"),
                    raiz_dual=r.get("raiz_dual"),
                    tempo_s=round(time.perf_counter() - t, 3)))
                f.flush()
            print("foco %d feito" % g, flush=True)
    os.replace(tmp, SAIDA)
    print("-> %s" % SAIDA)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
