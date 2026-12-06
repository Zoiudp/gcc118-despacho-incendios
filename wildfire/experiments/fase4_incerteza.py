# -*- coding: utf-8 -*-
"""Fase 4 de GCC118: planos escolhidos em uns cenários, avaliados em outros.

O PROBLEMA
    Todas as fases anteriores resolvem o despacho para UM cenário: vento de
    12 m/s de leste e guarnições que saem do posto assim que prontas. Na
    prática, o vento e o atraso de saída são incertos no momento da decisão.
    A pergunta da Fase 4: um plano escolhido para o cenário previsto continua
    bom, e seguro, quando o cenário real é outro? Escolher olhando vários
    cenários ajuda?
O DESENHO
    Três fontes de incerteza, sorteadas juntas com semente fixa:
        vento        U[8, 16] m/s     (nominal 12)
        direção      U[60, 120] graus de onde sopra   (nominal 90, de leste)
        atraso       U[0, 30] min na saída do posto, todas as unidades (nominal 0)
    Cenários: o nominal, 6 de TREINO e 14 de TESTE (12 sorteados e 2 cantos
    desfavoráveis: 16 m/s, 30 min, de 60 e de 120 graus). Treino e teste não
    se misturam: os planos são escolhidos olhando só o treino.
    Métodos, os dois da comparação da Fase 3:
        bl     construtiva + busca local com 200 sorteios (semente 0)
        grasp  GRASP calibrado pelo SMAC3, 20 s, semente 0
    Cada método gera um plano no cenário nominal e um em cada cenário de
    treino. TODO plano é avaliado em TODO cenário, de dois modos:
        bruto     como foi feito; inviável = mandaria a guarnição por caminho
                  inseguro, ou chegaria tarde
        reparado  pelo decodificador, que retira os ataques que deixaram de
                  ser possíveis (o que a guarnição faria em campo)
    Em cada cenário de teste, a busca local roda com informação perfeita
    (`ws_bl`), para medir o arrependimento. A ESCOLHA do plano (nominal, melhor
    média no treino, melhor pior caso no treino) é feita depois, por
    `fase4_analise`, sobre este arquivo.
O QUE FICA FIXO
    Instâncias (as 16 da Fase 3, todas as candidatas), frota, g^r = 3,
    horizonte, taxa de propagação x2, avaliador.
AS VERIFICAÇÕES (a campanha para se falharem)
    1. Invariância: no cenário nominal, Z1 sem despacho, número de
       candidatas e Z1 da construtiva são os da Fase 3.
    2. Mesma malha: em todo cenário, a rede de recursos, os postos e os
       tempos posto -> posição são idênticos aos do nominal; senão um plano
       não pode ser levado de um cenário a outro.
    3. Mecanismo: no primeiro foco, o cenário mais forte muda o campo de fogo.
    4. Estado velho: no primeiro foco, refazer o nominal depois de visitar os
       outros ventos dá os mesmos arcos de fogo.

USO
    python -m wildfire.experiments.fase4_incerteza [--retoma] [--n-inst 16]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import replace
from datetime import datetime

import numpy as np

from wildfire.core.ea_model import Plan, evaluate
from wildfire.experiments import calibra_smac as CS
from wildfire.experiments.bancada import _aplica_vento_sintetico, carrega_app
from wildfire.experiments.run_fase3 import G_R, PRAZO_BL, _commit
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO, ROS_MULT
from wildfire.experiments.run_mip_cenarios import _monta, _unidades
from wildfire.heuristics.ea import grasp
from wildfire.heuristics.ea.construct import candidatas, greedy_regret
from wildfire.heuristics.ea.solution import decode
from wildfire.paths import RL_DATA

SEMENTE_CEN = 20261201
N_TREINO, N_TESTE = 6, 12
CANTOS = [(16.0, 60.0, 30.0), (16.0, 120.0, 30.0)]
NOMINAL = dict(cen="N", tipo="nominal", vento_ms=12.0, vento_de=90.0,
               atraso_min=0.0)
ORC_GRASP = 20.0
SORTEIOS_BL = 200
INSTANCIAS = RL_DATA / "fase3_instancias.csv"
FASE3 = RL_DATA / "fase3.csv"
SAIDA = RL_DATA / "fase4_incerteza.csv"
COLUNAS = ["run_id", "commit", "inst", "foco", "plano", "metodo", "origem",
           "cen", "tipo", "vento_ms", "vento_de", "atraso_min", "base_Z1",
           "n_cand", "Z1_bruto", "viavel_bruto", "Z1_rep", "removidos",
           "n_ataques", "t_plano_s", "seqs"]


def cenarios() -> list[dict]:
    rng = np.random.default_rng(SEMENTE_CEN)

    def sorteia(prefixo, tipo, n):
        return [dict(cen="%s%d" % (prefixo, k + 1), tipo=tipo,
                     vento_ms=round(float(rng.uniform(8, 16)), 1),
                     vento_de=round(float(rng.uniform(60, 120)), 1),
                     atraso_min=round(float(rng.uniform(0, 30)), 1))
                for k in range(n)]
    treino = sorteia("T", "treino", N_TREINO)
    teste = sorteia("V", "teste", N_TESTE)
    teste += [dict(cen="X%d" % (k + 1), tipo="teste", vento_ms=v, vento_de=d,
                   atraso_min=a) for k, (v, d, a) in enumerate(CANTOS)]
    return [dict(NOMINAL)] + treino + teste


def _unidades_com_atraso(inst, atraso: float):
    return [replace(u, resource=replace(u.resource, n_r=u.resource.n_r + atraso))
            for u in _unidades(inst, G_R)]


def _monta_cenario(app, foco: int, c: dict):
    _aplica_vento_sintetico(app, c["vento_ms"], c["vento_de"])
    inst = _monta(app, foco, ROS_MULT)
    return inst, _unidades_com_atraso(inst, c["atraso_min"])


def _mesma_malha(a: dict, b: dict) -> bool:
    ra, rb = a["res_net"], b["res_net"]
    return (np.array_equal(ra["lons"], rb["lons"])
            and np.array_equal(ra["lats"], rb["lats"])
            and list(ra["arcs"]) == list(rb["arcs"])
            and list(a["stations"]) == list(b["stations"])
            and a["travel_pos"] == b["travel_pos"]
            and a.get("station_pos") == b.get("station_pos"))


def _referencia_fase3() -> dict[int, dict]:
    ref = {}
    with open(INSTANCIAS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ref[int(r["foco"])] = dict(inst=int(r["inst"]), n_cand=int(r["n_cand"]),
                                       base_Z1=float(r["base_Z1"]))
    with open(FASE3, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["regime"] == "B" and r["metodo"] == "gulosa":
                ref[int(r["foco"])]["gulosa_Z1"] = float(r["Z1"])
    return ref


def _bl(inst, units):
    g = greedy_regret(inst, units, HORIZONTE, **KW)
    return grasp.busca_local(inst, units, HORIZONTE, g,
                             list(candidatas(inst, HORIZONTE)),
                             np.random.default_rng(0),
                             time.perf_counter() + PRAZO_BL,
                             tentativas_por_viz=SORTEIOS_BL, **KW)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retoma", action="store_true")
    ap.add_argument("--n-inst", type=int, default=16)
    a = ap.parse_args()

    cfg = json.load(open(CS.PASTA / "incumbente_grasp.json",
                         encoding="utf-8"))["incumbente"]
    metodos = {
        "bl": _bl,
        "grasp": lambda i, u: grasp.solve(i, u, HORIZONTE, ORC_GRASP, 0,
                                          **cfg, **KW),
    }
    cens = cenarios()
    ref = _referencia_fase3()
    focos = sorted(ref, key=lambda g: ref[g]["inst"])[:a.n_inst]

    tmp = SAIDA.with_suffix(".parcial.csv")
    feitos: set[int] = set()
    if a.retoma and tmp.exists():
        with open(tmp, encoding="utf-8") as f:
            feitos = {int(r["foco"]) for r in csv.DictReader(f)
                      if r["plano"] == "FIM"}
    modo = "a" if (a.retoma and tmp.exists()) else "w"
    f = open(tmp, modo, newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLUNAS)
    if modo == "w":
        w.writeheader()
    cab = dict(run_id=datetime.now().strftime("%Y%m%d-%H%M%S"), commit=_commit())
    print("run_id %s | %d focos (%d feitos) | %d cenarios | grasp %s"
          % (cab["run_id"], len(focos), len(feitos), len(cens), cfg), flush=True)

    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)
    for k, g in enumerate(focos):
        if g in feitos:
            continue
        t_inst = time.perf_counter()
        insts = {}
        for c in cens:
            insts[c["cen"]] = _monta_cenario(app, g, c)
        iN, uN = insts["N"]

        # 1. invariância com a Fase 3
        baseN = evaluate(iN, Plan(uN, {}), HORIZONTE, **KW).Z1
        assert abs(baseN - ref[g]["base_Z1"]) < 1e-6, (g, baseN, ref[g])
        assert len(candidatas(iN, HORIZONTE)) == ref[g]["n_cand"], g
        gz = greedy_regret(iN, uN, HORIZONTE, **KW).Z1
        assert abs(gz - ref[g]["gulosa_Z1"]) < 1e-6, (g, gz, ref[g]["gulosa_Z1"])
        # 2. mesma malha em todo cenário
        for c in cens:
            assert _mesma_malha(iN, insts[c["cen"]][0]), (g, c["cen"])
        if k == 0:
            # 3. mecanismo: o cenário de canto muda o fogo
            iX = insts["X1"][0]
            assert iX["fire_arcs"] != iN["fire_arcs"], "vento não mudou o fogo"
            # 4. estado velho: o nominal refeito depois dos outros é o mesmo
            iN2, _ = _monta_cenario(app, g, cens[0])
            assert iN2["fire_arcs"] == iN["fire_arcs"], "estado velho no app"

        base = {c["cen"]: evaluate(insts[c["cen"]][0], Plan(insts[c["cen"]][1], {}),
                                   HORIZONTE, **KW).Z1 for c in cens}
        ncand = {c["cen"]: len(candidatas(insts[c["cen"]][0], HORIZONTE))
                 for c in cens}
        t_monta = time.perf_counter() - t_inst

        # planos: cada método no nominal e em cada treino; ws_bl em cada teste
        planos = []
        for metodo, fn in metodos.items():
            for c in cens:
                if c["tipo"] == "teste":
                    continue
                i, u = insts[c["cen"]]
                t = time.perf_counter()
                d = fn(i, u)
                planos.append(dict(plano="%s@%s" % (metodo, c["cen"]),
                                   metodo=metodo, origem=c["cen"], seqs=d.seqs,
                                   t=time.perf_counter() - t))
        for c in cens:
            if c["tipo"] != "teste":
                continue
            i, u = insts[c["cen"]]
            t = time.perf_counter()
            d = _bl(i, u)
            planos.append(dict(plano="ws_bl@%s" % c["cen"], metodo="ws_bl",
                               origem=c["cen"], seqs=d.seqs,
                               t=time.perf_counter() - t))

        # avaliação: candidatos em todo cenário; ws só no próprio
        for p in planos:
            alvo = ([c for c in cens if c["cen"] == p["origem"]]
                    if p["metodo"] == "ws_bl" else cens)
            for c in alvo:
                i, u = insts[c["cen"]]
                r = evaluate(i, Plan.from_sequences(u, p["seqs"]), HORIZONTE, **KW)
                d = decode(i, u, p["seqs"], HORIZONTE, **KW)
                no_origem = c["cen"] == p["origem"]
                w.writerow(dict(
                    cab, inst=ref[g]["inst"], foco=g, plano=p["plano"],
                    metodo=p["metodo"], origem=p["origem"], cen=c["cen"],
                    tipo=c["tipo"], vento_ms=c["vento_ms"], vento_de=c["vento_de"],
                    atraso_min=c["atraso_min"], base_Z1=round(base[c["cen"]], 2),
                    n_cand=ncand[c["cen"]], Z1_bruto=round(r.Z1, 2),
                    viavel_bruto=int(r.feasible), Z1_rep=round(d.Z1, 2),
                    removidos=len(d.dropped), n_ataques=len(d.plan.attacks),
                    t_plano_s=round(p["t"], 3) if no_origem else "",
                    seqs=json.dumps(p["seqs"]) if no_origem else ""))
        w.writerow(dict(cab, inst=ref[g]["inst"], foco=g, plano="FIM",
                        t_plano_s=round(t_monta, 1)))
        f.flush()
        print("inst %2d foco %5d | montagem %.0fs | total %.0fs"
              % (ref[g]["inst"], g, t_monta, time.perf_counter() - t_inst),
              flush=True)

    f.close()
    with open(tmp, encoding="utf-8") as fh:
        fim = sum(1 for r in csv.DictReader(fh) if r["plano"] == "FIM")
    if fim == len(focos):
        os.replace(tmp, SAIDA)
        print("-> %s" % SAIDA)
    else:
        print("incompleto: %d de %d focos" % (fim, len(focos)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
