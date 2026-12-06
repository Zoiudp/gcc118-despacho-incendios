#!/usr/bin/env python3
"""
run_mip_cenarios.py — o modelo exato sob CENÁRIOS diferentes.

A PERGUNTA
    `run_mip_escada` varia o tamanho do modelo e mantém o cenário fixo: vento
    de 12 m/s e taxa de propagação dobrada. Isso respondeu "até que porte o
    solver aguenta", e deixou aberta a pergunta complementar, que é a
    limitação nº 4 declarada no relatório da Fase 2: **o que acontece com o
    modelo quando o cenário muda?**

    Aqui o porte do modelo fica fixo (`MAX_POS`) e varia-se o cenário. Mede-se
    o que o entregável pede — tempo, gap, nº de variáveis e de restrições — mais
    o que dá sentido a esses números: quantas posições candidatas o cenário
    gera e se ainda há decisão de despacho a tomar.

OS DOIS EIXOS, SEPARADOS DE PROPÓSITO
    A sondagem anterior (`sonda_vento`) comparava "severo" com "brando"
    mudando DOIS fatores de uma vez — vento e taxa de propagação —, e ela
    própria declarava o confundimento. Aqui eles são separados:

        eixo do vento   4, 6, 8, 10, 12 m/s   com ros_mult = 2,0
        eixo da taxa    1,0 · 1,5 · 2,0       com vento = 12 m/s

    O ponto (12 m/s, 2,0) pertence aos dois eixos e é o cenário do artigo, de
    modo que as duas séries se encontram nele e podem ser lidas juntas.

    Cruza-se ainda com o teto de ataques: `g^r = 1` é o ataque inicial,
    `g^r = 3` o estendido.

OS FOCOS SÃO FIXOS, E ISSO É ESSENCIAL
    O sorteio de `run_mip_escada` descarta instância com menos de duas
    candidatas. Sob vento brando quase toda instância cai nesse filtro, e a
    campanha acabaria comparando cenários sobre focos DIFERENTES — o que não é
    comparação. Os focos são, portanto, sorteados UMA vez no cenário severo,
    com a mesma semente da escada, e reusados em todos os cenários.

PRÉ-VOO
    Antes de medir, confere-se que trocar o vento de fato muda o campo de fogo.
    Estado velho sobrevivendo a uma troca já custou uma campanha inteira neste
    projeto; aqui a verificação é uma asserção, não uma esperança.

Uso:
    python -u -m wildfire.experiments.run_mip_cenarios --n-inst 8 --limite 60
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
                                         N_INDIRETAS, N_POSTOS, RESOLUCAO)
from wildfire.heuristics.ea.construct import candidatas
from wildfire.optimize.mip_ea import solve_ea_mip
from wildfire.paths import RL_DATA

KW = dict(water_capacity=False)
SOLVER = "scip"          # ver a nota em run_mip_escada: a licença Gurobi aqui
MAX_POS = 16             # recusa modelos acima de 2000 variáveis
SEMENTE = 20260918       # a MESMA da escada e das campanhas C1-C3

# (rótulo, vento [m/s], ros_mult). O ponto do artigo aparece uma vez só.
#
# A LINHA DE ros 1.0 FOI ACRESCENTADA DEPOIS, e o motivo importa. A primeira
# versão varria o vento só com taxa ×2,0 e a taxa só com vento 12 — um desenho
# em cruz, que cobre os dois eixos e deixa de fora o CANTO em que ambos são
# brandos. Medido em 06/11/2026: com vento 4 e taxa ×2,0 ainda há 11 posições
# candidatas e o ataque evita 25,6%, de modo que o vento fraco sozinho NÃO
# torna o problema degenerado. A sondagem anterior do projeto concluiu que
# tornava — mas ela movia os dois fatores juntos. O canto brando é o único
# ponto que decide entre as duas leituras, e sem ele a cruz não responde.
CENARIOS = [
    ("vento 4",       4.0, 2.0),
    ("vento 6",       6.0, 2.0),
    ("vento 8",       8.0, 2.0),
    ("vento 10",     10.0, 2.0),
    ("artigo 12/2.0", 12.0, 2.0),
    ("ros 1.0",      12.0, 1.0),
    ("ros 1.5",      12.0, 1.5),
    ("brando 4/1.0",  4.0, 1.0),     # o canto: os dois fatores brandos
    ("brando 6/1.0",  6.0, 1.0),
    ("brando 8/1.0",  8.0, 1.0),
]
TETOS = (1, 3)

COLUNAS = ["cenario", "vento_ms", "ros_mult", "g_r", "inst", "foco", "n_cand",
           "max_pos", "n_pos", "Z1", "base_Z1", "evitado_pct", "gap",
           "dual_bound", "n_vars", "n_cons", "n_ataques", "viavel", "tempo_s",
           "status", "erro"]


def _unidades(inst, g_r: int):
    return make_units(inst, n_direct=N_DIRETAS, n_indirect=N_INDIRETAS,
                      direct=replace(EA_DIRECT, g_r=g_r),
                      indirect=replace(EA_INDIRECT, g_r=g_r))


def _monta(app, foco: int, ros: float, **kw):
    """`kw` vai para `build_instance` (ex.: perfil_velocidade); sem ele, a
    instância das campanhas."""
    cx, cy = float(app._lons[foco]), float(app._lats[foco])
    return build_instance(app, (cx - HALF, cy - HALF, cx + HALF, cy + HALF),
                          [foco], n_stations=N_POSTOS, ros_mult=ros, **kw)


def escolhe_focos(n_inst: int, seed: int) -> list[int]:
    """Os mesmos focos da escada: sorteio no cenário do artigo.

    Repete a regra de `run_mip_escada.roda` — sorteia célula com combustível e
    exige ao menos duas candidatas — para que as duas campanhas falem das
    mesmas instâncias.
    """
    from wildfire.experiments.bancada import carrega_app
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0)
    comb = np.where(app._fuel_ids > 0)[0]
    rng = np.random.default_rng(seed)
    focos, tent = [], 0
    while len(focos) < n_inst and tent < n_inst * 8:
        tent += 1
        g = int(comb[rng.integers(len(comb))])
        if len(candidatas(_monta(app, g, 2.0), HORIZONTE)) >= 2:
            focos.append(g)
    return focos


def prevoo(focos: list[int]) -> None:
    """Trocar o vento muda mesmo o campo de fogo?"""
    from wildfire.experiments.bancada import carrega_app
    f = focos[0]
    medidas = {}
    for vento in (4.0, 12.0):
        app = carrega_app(RESOLUCAO, vento_ms=vento, vento_de=90.0, quieto=True)
        inst = _monta(app, f, 2.0)
        u = _unidades(inst, 3)
        medidas[vento] = (evaluate(inst, Plan(u, {}), HORIZONTE, **KW).Z1,
                          len(candidatas(inst, HORIZONTE)))
    assert medidas[4.0] != medidas[12.0], (
        "o campo de fogo NAO mudou com o vento — estado velho sobreviveu "
        f"a troca: {medidas}")
    print(f"pré-voo ok — foco {f}: vento 4 dá (Z1={medidas[4.0][0]:.0f}, "
          f"|C|={medidas[4.0][1]}); vento 12 dá (Z1={medidas[12.0][0]:.0f}, "
          f"|C|={medidas[12.0][1]})", flush=True)


def _uma(inst, units, base, g_r: int, limite: float) -> dict:
    linha = dict.fromkeys(COLUNAS)
    linha.update(max_pos=MAX_POS, g_r=g_r, base_Z1=round(base.Z1, 2))
    t = time.perf_counter()
    try:
        r = solve_ea_mip(inst, units, HORIZONTE, max_pos=MAX_POS,
                         time_limit=limite, solver=SOLVER, **KW)
        res = r["res"]
        evit = (100.0 * (base.Z1 - res.Z1) / base.Z1) if base.Z1 > 0 else 0.0
        linha.update(
            n_pos=r.get("n_pos"), Z1=round(res.Z1, 2),
            evitado_pct=round(evit, 2),
            gap=(None if r.get("gap") is None else round(float(r["gap"]), 6)),
            dual_bound=(None if r.get("dual_bound") is None
                        else round(float(r["dual_bound"]), 2)),
            n_vars=r.get("n_vars"), n_cons=r.get("n_cons"),
            n_ataques=res.n_attacks, viavel=int(res.feasible),
            status=r.get("status"), erro="")
    except Exception as e:
        linha.update(status="erro", erro=f"{type(e).__name__}: {str(e)[:80]}")
    linha["tempo_s"] = round(time.perf_counter() - t, 2)
    return linha


def roda(n_inst: int, limite: float, out_csv: Path, seed: int = SEMENTE) -> None:
    from wildfire.experiments.bancada import carrega_app

    focos = escolhe_focos(n_inst, seed)
    print(f"focos fixos ({len(focos)}): {focos}", flush=True)
    prevoo(focos)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    f = open(out_csv, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=COLUNAS)
    w.writeheader()

    for rot, vento, ros in CENARIOS:
        app = carrega_app(RESOLUCAO, vento_ms=vento, vento_de=90.0, quieto=True)
        print(f"\n=== {rot} (vento {vento:.0f} m/s, ros x{ros}) ===",
              flush=True)
        for k, foco in enumerate(focos, 1):
            inst = _monta(app, foco, ros)
            n_cand = len(candidatas(inst, HORIZONTE))
            for g_r in TETOS:
                units = _unidades(inst, g_r)
                base = evaluate(inst, Plan(units, {}), HORIZONTE, **KW)
                linha = _uma(inst, units, base, g_r, limite)
                linha.update(cenario=rot, vento_ms=vento, ros_mult=ros,
                             inst=k, foco=foco, n_cand=n_cand)
                w.writerow(linha)
                f.flush()            # linha a linha: campanha longa não perde
                gap = linha["gap"]
                gtxt = "  --  " if gap is None else f"{100*gap:5.1f}%"
                print(f"  inst {k} g={g_r}: |C|={n_cand:>3} "
                      f"base={linha['base_Z1']:>7} Z1={str(linha['Z1']):>7} "
                      f"evit={str(linha['evitado_pct']):>6}% gap={gtxt} "
                      f"{linha['n_vars'] or '?'}v/{linha['n_cons'] or '?'}c "
                      f"{linha['tempo_s']:>6.1f}s "
                      f"{linha['erro'] or linha['status']}", flush=True)
    f.close()
    print(f"\n-> {out_csv}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-inst", type=int, default=8)
    ap.add_argument("--limite", type=float, default=60.0)
    ap.add_argument("--out", type=Path, default=RL_DATA / "mip_cenarios.csv")
    a = ap.parse_args()
    roda(a.n_inst, a.limite, a.out)


if __name__ == "__main__":
    main()
