#!/usr/bin/env python3
"""
run_mip_escada.py — até onde o modelo EXATO chega.

Entregável da Fase 2 do GCC118 ("formulação exata + testes em solver: tempo,
gap, nº de variáveis/restrições") e base do gráfico obrigatório da Fase 5
(qualidade da solução × tempo, heurística × exato).

A PERGUNTA
    O MIP de [EA] resolve o problema sobre um SUBCONJUNTO das posições de
    ataque — as `max_pos` mais urgentes. Subindo `max_pos`, o modelo cresce e o
    espaço de decisão se aproxima do que as heurísticas já usam. A campanha
    mede em que degrau o solver deixa de fechar o gap dentro do orçamento, e
    qual o porte do modelo nesse ponto.

    SÓ SCIP. Ver a nota em `SOLVER`: o Gurobi sob licença restrita recusa a
    partir do degrau 12 e não informa nada sobre o problema.

POR QUE ISTO IMPORTA ALÉM DA DISCIPLINA
    Medido em 25/09/2026: o MIP recebia 12 posições enquanto as heurísticas
    recebiam todas (mediana 29, máximo 59, mais de 12 em 45 das 50 instâncias).
    A comparação "heurística × exato" feita assim é enviesada CONTRA o exato, e
    foi sobre ela que o MIP deixou de ser referência de otimalidade. Igualar o
    conjunto de posições é o que torna a comparação legítima.

    E a restrição morde: no foco 2584 o mesmo MIP devolve Z1 = 121 com 4
    posições, 118 com 8 e 115 com 12, sempre com gap 0,00%. "Ótimo" sem dizer
    sobre quantas posições não é ótimo de nada.

DESENHO
    Mesma semente de `run_gr` (20260918), logo as MESMAS instâncias das demais
    campanhas — é o que permite cruzar este resultado com os outros. Para cada
    instância e cada degrau de `max_pos`, tenta-se Gurobi e SCIP, registrando
    tempo, gap, limite dual, porte do modelo e status.

    O CSV é gravado LINHA A LINHA. Campanha longa que só escreve no fim perde
    tudo se quebrar no degrau 29.

Uso:
    python -u -m wildfire.experiments.run_mip_escada --n-inst 5 --limite 60
"""
from __future__ import annotations

import argparse
import csv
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
from wildfire.heuristics.ea.construct import candidatas
from wildfire.optimize.mip_ea import solve_ea_mip
from wildfire.paths import RL_DATA

KW = dict(water_capacity=False)

# SCIP em tudo. O Gurobi disponivel aqui esta sob licenca RESTRITA, que recusa
# modelos acima de 2000 variaveis ou 2000 restricoes -- medido: no foco 45587 o
# degrau 12 ja tem 2537 restricoes e e recusado, enquanto o SCIP o resolve em
# 0,4 s com gap 0%. Um solver que nao roda metade dos degraus nao entra na
# tabela: ele nao informa nada sobre o PROBLEMA, so sobre a licenca. O SCIP e
# livre, sem teto, e torna a campanha reproduzivel por quem ler o artigo.
SOLVER = "scip"
G_R = 3
DEGRAUS = (4, 8, 12, 16, 20, 25, 30)
COLUNAS = ["inst", "foco", "n_cand", "max_pos", "n_pos", "solver", "Z1",
           "base_Z1", "gap", "dual_bound", "n_vars", "n_cons", "n_ataques",
           "viavel", "tempo_s", "status", "erro"]


def _unidades(inst):
    """Frota fixa da campanha, com os atributos da Tab. 2 de [EA]."""
    return make_units(inst, n_direct=N_DIRETAS, n_indirect=N_INDIRETAS,
                      direct=replace(EA_DIRECT, g_r=G_R),
                      indirect=replace(EA_INDIRECT, g_r=G_R))


def _um_degrau(inst, units, base, max_pos: int, solver: str,
               limite: float) -> dict:
    """Resolve um degrau e devolve a linha do CSV — sem levantar exceção.

    A recusa por licença é um RESULTADO desta campanha, não um acidente: ela
    marca onde o solver comercial restrito deixa de ser opção. Por isso é
    capturada e registrada em vez de interromper a escada.
    """
    linha = dict.fromkeys(COLUNAS)
    linha.update(max_pos=max_pos, solver=solver, base_Z1=round(base.Z1, 2))
    t = time.perf_counter()
    try:
        r = solve_ea_mip(inst, units, HORIZONTE, max_pos=max_pos,
                         time_limit=limite, solver=solver, **KW)
        res = r["res"]
        linha.update(
            n_pos=r.get("n_pos"), Z1=round(res.Z1, 2),
            gap=(None if r.get("gap") is None else round(float(r["gap"]), 6)),
            dual_bound=(None if r.get("dual_bound") is None
                        else round(float(r["dual_bound"]), 2)),
            n_vars=r.get("n_vars"), n_cons=r.get("n_cons"),
            n_ataques=res.n_attacks, viavel=int(res.feasible),
            status=r.get("status"), erro="")
    except Exception as e:                       # licença, memória, o que for
        linha.update(status="erro", erro=f"{type(e).__name__}: {str(e)[:80]}")
    linha["tempo_s"] = round(time.perf_counter() - t, 2)
    return linha


def roda(n_inst: int, limite: float, degraus, out_csv: Path,
         seed: int = 20260918) -> None:
    from wildfire.experiments.bancada import carrega_app

    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0)
    comb = np.where(app._fuel_ids > 0)[0]
    rng = np.random.default_rng(seed)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    f = open(out_csv, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLUNAS)
    w.writeheader()

    k = tent = 0
    while k < n_inst and tent < n_inst * 8:
        tent += 1
        g = int(comb[rng.integers(len(comb))])
        cx, cy = float(app._lons[g]), float(app._lats[g])
        inst = build_instance(app, (cx-HALF, cy-HALF, cx+HALF, cy+HALF), [g],
                              n_stations=N_POSTOS, ros_mult=ROS_MULT)
        cand = candidatas(inst, HORIZONTE)
        if len(cand) < 2:
            continue
        k += 1
        units = _unidades(inst)
        base = evaluate(inst, Plan(units, {}), HORIZONTE, **KW)
        print(f"\ninst {k}/{n_inst} (foco {g}): |C|={len(cand)}, "
              f"base Z1={base.Z1:.0f}", flush=True)

        for mp in degraus:
            linha = _um_degrau(inst, units, base, mp, SOLVER, limite)
            linha.update(inst=k, foco=g, n_cand=len(cand))
            w.writerow(linha)
            f.flush()                           # linha a linha: não perde tudo
            gap = linha["gap"]
            gtxt = "  --  " if gap is None else f"{100*gap:5.1f}%"
            porte = f"{linha['n_vars'] or '?'}v/{linha['n_cons'] or '?'}c"
            alvo = " (sem restrição: max_pos >= |C|)" if mp >= len(cand) else ""
            print(f"  max_pos={mp:>2}: Z1={str(linha['Z1'] or '-'):>7} "
                  f"gap={gtxt} {porte:>12} {linha['tempo_s']:>6.1f}s "
                  f"{linha['erro'] or linha['status']}{alvo}", flush=True)
            if mp >= len(cand):
                break                # passou de |C|: degraus maiores são iguais
    f.close()
    print(f"\n-> {out_csv}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-inst", type=int, default=5)
    ap.add_argument("--limite", type=float, default=60.0,
                    help="limite de tempo por resolução [s]")
    ap.add_argument("--degraus", default=",".join(str(d) for d in DEGRAUS))
    ap.add_argument("--out", type=Path, default=RL_DATA / "mip_escada.csv")
    a = ap.parse_args()
    roda(a.n_inst, a.limite, [int(x) for x in a.degraus.split(",")], a.out)


if __name__ == "__main__":
    main()
