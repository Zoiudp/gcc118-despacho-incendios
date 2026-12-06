# -*- coding: utf-8 -*-
"""Características das 16 instâncias da Fase 3 de GCC118, para a tabela do relatório.

O PROBLEMA
    O parecer da Fase 3 (01/12/2026) pediu uma tabela com as características
    das instâncias antes dos resultados. `fase3.csv` só guarda o número de
    candidatas e o Z1 sem despacho; o tamanho das redes não foi gravado.
A REGRA
    Reconstrói cada instância pelo MESMO caminho de `run_fase3.roda`
    (carrega_app com vento de 12 m/s de leste, `_monta` com ROS_MULT) e lê o
    tamanho das redes do próprio objeto. Antes de gravar, confere contra
    `fase3.csv` o número de candidatas e o Z1 sem despacho: se algum diferir,
    a instância reconstruída não é a da campanha, e o script para.
O QUE NÃO É
    Não roda método nenhum. As colunas de tamanho do MIP (variáveis e
    restrições) vêm de `fase3.csv`, gravadas pelo próprio exato.

USO
    python -m wildfire.experiments.fase3_instancias
"""
from __future__ import annotations

import csv
import os

import numpy as np

from wildfire.core.ea_model import Plan, evaluate
from wildfire.experiments.run_fase3 import FOCOS_FASE2, SAIDA as FASE3_CSV
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO, ROS_MULT
from wildfire.experiments.run_mip_cenarios import _monta, _unidades
from wildfire.heuristics.ea.construct import candidatas
from wildfire.paths import RL_DATA

SAIDA = RL_DATA / "fase3_instancias.csv"
CAMPOS = ["inst", "foco", "regimes", "N_f", "A_f", "N_r", "A_r", "postos",
          "n_cand", "queimam_sem_despacho", "protegidas_queimam", "base_Z1",
          "mip_vars", "mip_cons"]


def _campanha() -> dict[int, dict]:
    """Por foco: inst, n_cand, base_Z1, regimes e tamanho do MIP, de fase3.csv."""
    out: dict[int, dict] = {}
    with open(FASE3_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            g = int(r["foco"])
            d = out.setdefault(g, dict(inst=int(r["inst"]), n_cand=int(r["n_cand"]),
                                       base_Z1=float(r["base_Z1"]), regimes=set(),
                                       mip_vars="", mip_cons=""))
            d["regimes"].add(r["regime"])
            if r["regime"] == "B":
                d["inst"] = int(r["inst"])
            if r["metodo"] == "exato" and r["n_vars"]:
                d["mip_vars"], d["mip_cons"] = int(r["n_vars"]), int(r["n_cons"])
    return out


def main() -> int:
    from wildfire.experiments.bancada import carrega_app
    camp = _campanha()
    assert len(camp) == 16, "esperava 16 focos em fase3.csv, achei %d" % len(camp)
    assert all(g in camp for g in FOCOS_FASE2)
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)

    linhas = []
    for g, c in sorted(camp.items(), key=lambda kv: kv[1]["inst"]):
        inst = _monta(app, g, ROS_MULT)
        units = _unidades(inst, 3)
        res = evaluate(inst, Plan(units, {}), HORIZONTE, **KW)
        n_cand = len(candidatas(inst, HORIZONTE))
        queimam = sorted(res.burned)
        peso = float(np.asarray(inst["node_weight"])[queimam].sum())
        prot = int(np.asarray(inst["protected"], dtype=bool)[queimam].sum())
        # verificação de invariância: a instância é a da campanha?
        assert n_cand == c["n_cand"], (g, n_cand, c["n_cand"])
        assert abs(res.Z1 - c["base_Z1"]) < 1e-6, (g, res.Z1, c["base_Z1"])
        # verificação de mecanismo: Z1 sem despacho é a soma dos pesos queimados
        assert abs(peso - res.Z1) < 1e-6, (g, peso, res.Z1)
        s = inst["sizes"]
        linhas.append(dict(inst=c["inst"], foco=g,
                           regimes=" e ".join(sorted(c["regimes"])),
                           N_f=s["N_f"], A_f=s["A_f"], N_r=s["N_r"], A_r=s["A_r"],
                           postos=len(inst["stations"]), n_cand=n_cand,
                           queimam_sem_despacho=len(queimam),
                           protegidas_queimam=prot, base_Z1=round(res.Z1, 2),
                           mip_vars=c["mip_vars"], mip_cons=c["mip_cons"]))
        print("foco %5d  N_f=%4d N_r=%5d cand=%3d queimam=%3d prot=%d Z1=%.0f"
              % (g, s["N_f"], s["N_r"], n_cand, len(queimam), prot, res.Z1),
              flush=True)

    tmp = SAIDA.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        w.writerows(linhas)
    os.replace(tmp, SAIDA)
    print("-> %s" % SAIDA)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
