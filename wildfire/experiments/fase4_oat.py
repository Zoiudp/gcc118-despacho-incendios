# -*- coding: utf-8 -*-
"""Fase 4 de GCC118: sensibilidade do plano nominal, um fator por vez.

O PROBLEMA
    Em `fase4_incerteza` os três fatores (vento, direção, atraso) variam
    juntos, e metade dos cenários de teste não deixa decisão: nem a busca
    local com informação perfeita ataca. Medido em 01/12/2026, a causa é a
    direção: com vento de 60 ou 120 graus o fogo chega à borda do recorte em
    cerca de 1 h e as 24 células queimáveis queimam antes de qualquer
    guarnição chegar. Falta separar o efeito de cada fator.
A REGRA
    A partir do nominal (12 m/s, de 90 graus, sem atraso), varia UM fator:
        vento     8, 10, 14, 16 m/s
        direção   60, 75, 85, 95, 105, 120 graus
        atraso    10, 20, 30 min
    Os planos são os do cenário nominal gravados por `fase4_incerteza`
    (bl@N e grasp@N), avaliados como foram feitos e reparados. Em cada
    cenário, a busca local roda com informação perfeita (ws_bl).
AS VERIFICAÇÕES
    Mesma malha em todo cenário; o plano bl@N avaliado no nominal reproduz o
    Z1 gravado por `fase4_incerteza`.

USO
    python -m wildfire.experiments.fase4_oat
"""
from __future__ import annotations

import csv
import json
import os
import time

from wildfire.core.ea_model import Plan, evaluate
from wildfire.experiments.bancada import carrega_app
from wildfire.experiments.fase4_incerteza import (SAIDA as INCERTEZA, _bl,
                                                  _mesma_malha, _monta_cenario)
from wildfire.experiments.run_fase3 import _commit
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO
from wildfire.heuristics.ea.construct import candidatas
from wildfire.heuristics.ea.solution import decode
from wildfire.paths import RL_DATA

SAIDA = RL_DATA / "fase4_oat.csv"
NOMINAL = dict(vento_ms=12.0, vento_de=90.0, atraso_min=0.0)
FATORES = ([("vento", dict(NOMINAL, vento_ms=v)) for v in (8.0, 10.0, 14.0, 16.0)]
           + [("direcao", dict(NOMINAL, vento_de=d))
              for d in (60.0, 75.0, 85.0, 95.0, 105.0, 120.0)]
           + [("atraso", dict(NOMINAL, atraso_min=a)) for a in (10.0, 20.0, 30.0)]
           + [("nominal", dict(NOMINAL))])
CAMPOS = ["commit", "inst", "foco", "fator", "vento_ms", "vento_de", "atraso_min",
          "plano", "base_Z1", "n_cand", "Z1_bruto", "viavel_bruto", "Z1_rep",
          "removidos", "n_ataques", "t_s"]


def _planos_nominais() -> dict[int, dict]:
    out: dict[int, dict] = {}
    with open(INCERTEZA, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["plano"] in ("bl@N", "grasp@N") and r["cen"] == "N":
                d = out.setdefault(int(r["foco"]), dict(inst=int(r["inst"])))
                d[r["plano"]] = {int(k): v for k, v in json.loads(r["seqs"]).items()}
                d["Z1_" + r["plano"]] = float(r["Z1_rep"])
    return out


def main() -> int:
    planos = _planos_nominais()
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)
    commit = _commit()
    tmp = SAIDA.with_suffix(".parcial.csv")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        for g, P in sorted(planos.items(), key=lambda kv: kv[1]["inst"]):
            iN, _ = _monta_cenario(app, g, NOMINAL)
            for fator, c in FATORES:
                inst, units = _monta_cenario(app, g, c)
                assert _mesma_malha(iN, inst), (g, c)
                base = evaluate(inst, Plan(units, {}), HORIZONTE, **KW).Z1
                ncand = len(candidatas(inst, HORIZONTE))
                t = time.perf_counter()
                ws = _bl(inst, units)
                t_ws = time.perf_counter() - t
                for nome, seqs, tt in (("bl@N", P["bl@N"], ""),
                                       ("grasp@N", P["grasp@N"], ""),
                                       ("ws_bl", ws.seqs, round(t_ws, 3))):
                    r = evaluate(inst, Plan.from_sequences(units, seqs), HORIZONTE, **KW)
                    d = decode(inst, units, seqs, HORIZONTE, **KW)
                    if fator == "nominal" and nome != "ws_bl":
                        assert abs(d.Z1 - P["Z1_" + nome]) < 1e-6, (g, nome, d.Z1)
                    w.writerow(dict(commit=commit, inst=P["inst"], foco=g,
                                    fator=fator, plano=nome, base_Z1=round(base, 2),
                                    n_cand=ncand, Z1_bruto=round(r.Z1, 2),
                                    viavel_bruto=int(r.feasible),
                                    Z1_rep=round(d.Z1, 2), removidos=len(d.dropped),
                                    n_ataques=len(d.plan.attacks), t_s=tt, **c))
                f.flush()
            print("inst %2d foco %5d feito" % (P["inst"], g), flush=True)
    os.replace(tmp, SAIDA)
    print("-> %s" % SAIDA)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
