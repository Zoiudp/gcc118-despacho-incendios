# -*- coding: utf-8 -*-
"""O plano que o exato devolve e viavel? E o que muda se nao for.

O PROBLEMA
    A campanha da Fase 3 gravou, para o exato, a coluna `viavel` -- e ninguem a
    conferiu ate o relatorio ser escrito. Em 2 das 8 instancias o plano do
    solver, com status `optimal`, e INVIAVEL pelo avaliador comum. Na escada da
    Fase 2, ja entregue, sao 11 de 56 linhas.

    O modelo do solver e o avaliador nao definem o mesmo conjunto viavel. Dois
    mecanismos, medidos:

    1. SEGURANCA DO TRAJETO. O avaliador confere a seguranca em cada no da
       estrada entre dois ataques, e do posto ao primeiro. O modelo nao
       representa os nos intermediarios do caminho. (Foco 46412: a unidade
       cruza nos junto a celula de ignicao 40 min depois do fogo.)

    2. FOLGA NO INSTANTE DO FOGO. No modelo, a chegada do fogo a uma celula e
       uma variavel limitada POR CIMA pelo caminho minimo; nada a obriga a
       valer o caminho minimo. O solver pode declarar o fogo mais cedo ou mais
       tarde do que ele chega, conforme convenha as janelas. O avaliador
       recalcula a chegada verdadeira. (Foco 7290: a unidade chega ao segundo
       ataque aos 120,5 min, com o fogo la desde os 102,5.) O artigo de ataque
       inicial dos autores do modelo registra o mesmo fenomeno e recalcula as
       chegadas depois de resolver.

A LEITURA CORRETA DO NUMERO DO EXATO
    Os dois mecanismos tornam o modelo do solver uma RELAXACAO do problema que
    o avaliador define: todo plano que o avaliador aceita, o solver aceita. O
    valor otimo do solver e, entao, um LIMITE INFERIOR para o problema
    verdadeiro sobre as mesmas posicoes -- nao necessariamente o valor de um
    plano realizavel.

        ISTO E HIPOTESE SUSTENTADA, NAO DEMONSTRADA. A demonstracao exigiria
        conferir restricao a restricao que o modelo nao e mais restritivo que o
        avaliador em nenhum ponto. A evidencia disponivel e empirica: em
        nenhuma das 8 instancias alguma heuristica, com plano viavel, ficou
        abaixo do valor do solver.

    Para obter um PLANO do exato, passa-se o plano do solver pelo decodificador,
    que remove os ataques que violam. O resultado e viavel e pode ser pior que
    o limite.

    "Otimo provado" passa a exigir as duas coisas: o limite inferior do solver
    E um plano viavel -- do proprio exato ou de uma heuristica -- com o mesmo
    valor.

O QUE ESTE SCRIPT FAZ
    1. Para as 8 instancias do regime A: limite, viabilidade do plano bruto,
       tipo de violacao, valor do plano reparado. Grava `fase3_exato_reparo.csv`.
    2. Para a escada da Fase 2: refaz as linhas com plano inviavel, repara, e
       recalcula a coluna "fogo evitado" da tabela entregue.

USO
    python -m wildfire.experiments.fase3_exato_reparo
"""
from __future__ import annotations

import csv
import statistics as st
import sys
import time

from wildfire.experiments.run_fase3 import (FOCOS_FASE2, G_R, LIMITE_MIP,
                                            MAX_POS, SAIDA, SOLVER)
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO, ROS_MULT
from wildfire.experiments.run_mip_cenarios import _monta, _unidades
from wildfire.heuristics.ea.construct import candidatas_por_ganho
from wildfire.heuristics.ea.solution import decode
from wildfire.optimize.mip_ea import solve_ea_mip
from wildfire.paths import RL_DATA

SAIDA_REP = SAIDA.with_name("fase3_exato_reparo.csv")
ESCADA = RL_DATA / "mip_escada.csv"
SAIDA_ESC = RL_DATA / "mip_escada_reparada.csv"


def _tipo(violacoes) -> str:
    t = set()
    for v in violacoes:
        if "segurança" in v:
            t.add("seguranca do trajeto")
        elif "depois do fogo" in v or "antes" in v or "janela" in v:
            t.add("janela de ataque")
        else:
            t.add("outra")
    return "; ".join(sorted(t))


def _resolve(inst, units, max_pos, pos_fixas=None, limite=LIMITE_MIP):
    t = time.perf_counter()
    r = solve_ea_mip(inst, units, HORIZONTE, max_pos=max_pos,
                     pos_fixas=pos_fixas, time_limit=limite, solver=SOLVER,
                     **KW)
    res = r["res"]
    seqs = {u: [int(a.pos) for a in seq]
            for u, seq in r["plan"].routes.items()}
    d = decode(inst, units, seqs, HORIZONTE, **KW)
    assert d.res.feasible, "o decodificador devolveu plano inviavel"
    return dict(status=r.get("status"), dual_bound=r.get("dual_bound"),
                Z1_bruto=res.Z1, viavel_bruto=int(res.feasible),
                violacao=_tipo(res.violations), Z1_reparado=d.Z1,
                removidos=len(d.dropped),
                tempo_s=round(time.perf_counter() - t, 3))


def regime_a(app) -> None:
    print("=== regime A: o plano do exato e viavel? ===")
    linhas = []
    for g in FOCOS_FASE2:
        inst = _monta(app, g, ROS_MULT)
        units = _unidades(inst, G_R)
        pool = candidatas_por_ganho(inst, units, HORIZONTE, MAX_POS,
                                    units[0].resource.a_r_m, **KW)
        x = _resolve(inst, units, MAX_POS, list(pool))
        x.update(foco=g)
        linhas.append(x)
        print("  foco %-6d %-8s limite %6.1f | bruto %6.0f viavel=%d %-22s | "
              "reparado %6.0f (removidos %d)"
              % (g, x["status"], x["dual_bound"], x["Z1_bruto"],
                 x["viavel_bruto"], x["violacao"] or "-", x["Z1_reparado"],
                 x["removidos"]), flush=True)
    with open(SAIDA_REP, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    print("plano bruto viavel em %d de %d | -> %s"
          % (sum(x["viavel_bruto"] for x in linhas), len(linhas), SAIDA_REP))


def escada_fase2(app) -> None:
    print("\n=== Fase 2: a escada, com os planos inviaveis reparados ===")
    L = list(csv.DictReader(open(ESCADA, encoding="utf-8")))
    ruins = [x for x in L if x["viavel"] not in ("1", "1.0") and x["Z1"]]
    print("linhas: %d | plano inviavel: %d, em %d instancias"
          % (len(L), len(ruins), len({x["foco"] for x in ruins})))
    insts = {}
    rep = {}
    for x in ruins:
        g, mp = int(x["foco"]), int(x["max_pos"])
        if g not in insts:
            inst = _monta(app, g, ROS_MULT)
            insts[g] = (inst, _unidades(inst, G_R))
        inst, units = insts[g]
        r = _resolve(inst, units, mp)
        # a resolucao refeita reproduz a linha gravada?
        igual = abs(r["Z1_bruto"] - float(x["Z1"])) < 1e-6
        rep[(x["foco"], x["max_pos"])] = r["Z1_reparado"]
        print("  foco %-6d max_pos %2d | gravado %6.0f refeito %6.0f %s | "
              "%-22s | reparado %6.0f"
              % (g, mp, float(x["Z1"]), r["Z1_bruto"],
                 "ok" if igual else "DIFERE", r["violacao"],
                 r["Z1_reparado"]), flush=True)

    for x in L:
        x["Z1_reparado"] = rep.get((x["foco"], x["max_pos"]), x["Z1"])
    with open(SAIDA_ESC, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(L[0].keys()))
        w.writeheader()
        w.writerows(L)

    print("\nfogo evitado [%], mediana por instancia, por degrau:")
    print("%8s | %10s | %10s | %s" % ("posicoes", "entregue", "reparado",
                                      "planos inviaveis no degrau"))
    for mp in sorted({int(x["max_pos"]) for x in L}):
        R = [x for x in L if int(x["max_pos"]) == mp and x["Z1"]]
        a = [100 * (float(x["base_Z1"]) - float(x["Z1"])) / float(x["base_Z1"])
             for x in R]
        b = [100 * (float(x["base_Z1"]) - float(x["Z1_reparado"]))
             / float(x["base_Z1"]) for x in R]
        n = sum(1 for x in R if x["viavel"] not in ("1", "1.0"))
        print("%8d | %9.2f%% | %9.2f%% | %d de %d"
              % (mp, st.median(a), st.median(b), n, len(R)))
    print("-> %s" % SAIDA_ESC)


def main() -> int:
    from wildfire.experiments.bancada import carrega_app
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)
    regime_a(app)
    escada_fase2(app)
    return 0


if __name__ == "__main__":
    sys.exit(main())
