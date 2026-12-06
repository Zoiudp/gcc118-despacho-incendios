#!/usr/bin/env python3
"""
run_gr.py — o ganho do ATAQUE ESTENDIDO sobre o ataque INICIAL.

É o resultado próprio deste trabalho. O levantamento mais recente da área
(Delazeri et al., 2026, arXiv 2603.29865) não menciona ataque estendido, e o
modelo de [EA] é de 2026: nenhuma meta-heurística foi publicada para a variante
com teto g^r > 1, e o ganho do múltiplo ataque nunca foi medido.

DESENHO EXPERIMENTAL — o que muda e o que NÃO muda
    Varia-se EXCLUSIVAMENTE o teto g^r de ataques por guarnição. A instância, o
    foco, o horizonte, a frota, os postos e o orçamento de tempo são os MESMOS
    em todos os níveis de g^r. Cada instância é construída UMA vez e reutilizada.

    Isso importa: a campanha "C1" definida em run_paper.py muda o horizonte
    (90 min) e a frota junto com g^r, o que confundiria três efeitos num número
    só. Aqui g^r = 1 é o ataque inicial e g^r > 1 é o estendido, e a diferença
    entre eles não tem outra explicação possível.

REGIME DE RECURSO (mudou em 20/09/2026)
    O padrão passa a ser `--recursos ea`: a Tabela 2 do capítulo, com atraso do
    fogo de 180 min. Até esta data todas as campanhas usavam atraso INFINITO
    (barreira permanente), que não é um valor admissível do modelo — a
    restrição (18) define UB^{fr} = UB^f + Σ |U^r| t^{fr}, e com t^fr infinito o
    problema fica ilimitado. O regime antigo continua acessível em
    `--recursos barreira`, como análise de sensibilidade.

    MEDIDO (50 instâncias idênticas nos dois regimes, feixe, 20 s, pareado):
    sob 180 min arde de +7,8% a +13,8% mais, conforme o teto (p < 1e-5 em todos
    os tetos). A redução total sobre a base cai de 25,8% para 17,2%, e o ganho
    do ataque estendido (g=1 → g=4) cai de 8,5% para 5,2%.

    ATENÇÃO: o regime troca DOIS atributos de uma vez — t^fr (∞ → 180) e n^r do
    direto (0 → 30 min). Uma sonda isolando só t^fr (n=6) deu +9,4% de mediana,
    compatível com o atraso respondendo pela maior parte, mas não decide.

CORREÇÃO MONÓTONA — obrigatória ao ler `n_ataques`/`Z1` por teto
    O conjunto viável CRESCE com g^r: todo plano com ≤ g ataques continua viável
    com teto g+1. Logo o ótimo não pode piorar, e qualquer piora observada é
    limitação do solver sob orçamento fixo. Medido no regime barreira, o feixe
    piorou de g=2 para g=3 (-1,56 em média, p=0,037) — artefato, não problema.
    Corrija com `Z1[g] = min(Z1[g], Z1[g-1])` antes de qualquer leitura.

    Sem a correção, a saturação parecia estar em g^r=2. COM a correção, o ganho
    de 2→3 é real nos três métodos e nos dois regimes (5 das 6 comparações
    sobrevivem a Holm sobre 18 testes) e o de 3→4 não é em nenhuma.

    A violação é EXCLUSIVA do feixe — PRH e gulosa não têm nenhuma em 150
    passos — e foi medida como orçamento: no foco 22202 (|C|=59), o feixe com
    teto 3 devolve 232 com 20 s e 60 s, e 183 com 120 s, recuperando exatamente
    o valor do teto 2.

ONDE O TERCEIRO ATAQUE PAGA (exploratório, corte na mediana |C|=29)
    O ganho de 2→3 está TODO nos incêndios grandes:

        |C| <= 29 (n=25):  p = 0,109 / 0,317 / 0,180   (feixe / prh / gulosa)
        |C| >  29 (n=25):  p = 0,005 / 0,008 / 0,011

    Nos pequenos, dois ataques por guarnição já são tudo. O 4º não paga em
    lugar nenhum: nas instâncias pequenas, onde 20 s sobra, ele melhora em
    0 de 25 (feixe e PRH) — então a saturação NÃO é artefato de orçamento.

    ATENÇÃO: corte na mediana, decidido depois de ver os dados. É achado
    exploratório, coerente com o mecanismo medido à parte (|C| mediano 37 onde
    o múltiplo ataque ajuda contra 19 onde não ajuda), mas precisa de
    confirmação em instâncias novas com o limiar fixado antes.

MÉTODOS
    A pergunta é sobre o PROBLEMA, não sobre o método. Usa-se o melhor solver
    disponível (busca em feixe, que lidera a campanha de 50 instâncias e é
    determinístico na prática) mais a PRH como referência de literatura e a
    gulosa como piso. Não se gasta orçamento comparando meta-heurísticas de
    novo — isso já foi feito em ea_c2_n50.csv.

Uso:
    python -m wildfire.experiments.run_gr --n-inst 50 --budget 20
"""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import (BARRIER_DIRECT, EA_DIRECT, EA_INDIRECT,
                                    INF, Plan, evaluate, free_arrival,
                                    make_units)
from wildfire.databridge.dpr_instance import build_instance
from wildfire.heuristics import prh as PRH
from wildfire.heuristics.ea import beam
from wildfire.heuristics.ea.construct import candidatas, greedy_regret
from wildfire.paths import RL_DATA

KW = dict(water_capacity=False)

# Fixo em todos os níveis de g^r — é o que torna a comparação limpa.
HORIZONTE = 360.0
HALF = 0.15
N_DIRETAS, N_INDIRETAS = 2, 1
N_POSTOS, ROS_MULT = 8, 2.0
RESOLUCAO = "Detalhada (~2 km)"


# Regimes de recurso. "ea" é a Tabela 2 do capítulo (p. 84): atraso do fogo de
# 180 min nos dois tipos, preparação de 30 min no direto e 5 no indireto.
# "barreira" é a semântica legada deste projeto — atraso infinito e preparação
# zero no direto — que foi o que TODAS as campanhas usaram até 20/09/2026.
#
# Por que o infinito não é apenas outro valor do parâmetro: a restrição (18) de
# [EA] define UB^{fr} = UB^f + Σ_r |U^r| t^{fr}, o limite superior dos tempos de
# chegada do fogo com recursos. Com t^fr infinito esse limite é infinito e o
# modelo fica ilimitado — exatamente o que os limites (4)-(5) existem para
# impedir. A barreira fica disponível como análise de sensibilidade, não como
# regime principal.
REGIMES = {
    "ea":       (EA_DIRECT, EA_INDIRECT),
    "barreira": (BARRIER_DIRECT, replace(EA_INDIRECT, t_fr=INF)),
}


def _unidades(inst, g_r: int, regime: str = "ea"):
    direto, indireto = REGIMES[regime]
    return make_units(inst, n_direct=N_DIRETAS, n_indirect=N_INDIRETAS,
                      direct=replace(direto, g_r=g_r),
                      indirect=replace(indireto, g_r=g_r))


def _kw(inst: dict, por_distancia: bool) -> dict:
    """Argumentos do avaliador para o regime escolhido.

    `por_distancia` troca o TIPO do ataque (direto/indireto) do rótulo do
    recurso — como em [EA], onde R = D ∪ E — para a distância à frente de fogo
    no instante da chegada. O limiar é o espaçamento entre centros de célula,
    DERIVADO da geometria (3465 m a 2 km, 1733 m a 1 km), não cravado.

    A permanência (16) fica como na literatura nos dois regimes: decidido em
    20/09, ver docs/PLANO_ATAQUE_ESTENDIDO.md.
    """
    if not por_distancia:
        return dict(KW)
    return dict(KW, tipo_limiar_m=EA.espacamento_celulas(inst))


def metodos(budget_s: float, por_distancia: bool = False) -> dict:
    def _kwi(i):
        return _kw(i, por_distancia)
    return {
        "feixe":  lambda i, u, h: beam.solve(i, u, h, budget_s, 0,
                                             **_kwi(i)).res,
        "prh":    lambda i, u, h: PRH.solve_prh(i, u, h, **_kwi(i))[1],
        "gulosa": lambda i, u, h: greedy_regret(i, u, h, **_kwi(i)).res,
    }


def roda(n_inst: int, budget_s: float, gs: list[int], out_csv: Path,
         seed: int = 20260918, por_distancia: bool = False, pular: int = 0,
         regime: str = "ea") -> list[dict]:
    from wildfire.experiments.bancada import carrega_app

    d, i = REGIMES[regime]
    t0 = time.perf_counter()
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0)
    print(f"grade: {app._N} hexágonos ({time.perf_counter()-t0:.0f}s)")
    print(f"g^r testados: {gs}   |   tudo o mais constante: "
          f"T={HORIZONTE:g} min, {N_DIRETAS}+{N_INDIRETAS} unidades, "
          f"orçamento {budget_s:g}s")
    print(f"recursos '{regime}': t^fr direto={d.t_fr:g} indireto={i.t_fr:g} min"
          f" | n^r direto={d.n_r:g} indireto={i.n_r:g} min\n")

    comb = np.where(app._fuel_ids > 0)[0]
    rng = np.random.default_rng(seed)
    funcs = metodos(budget_s, por_distancia)
    linhas: list[dict] = []

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fcsv = open(out_csv, "w", newline="", encoding="utf-8")
    escritor: list = [None]        # DictWriter, criado na 1a linha
    k, tentativas, aceitas = 0, 0, 0
    while k < n_inst and tentativas < (n_inst + pular) * 8:
        tentativas += 1
        g = int(comb[rng.integers(len(comb))])
        cx, cy = float(app._lons[g]), float(app._lats[g])
        # UMA construção por instância; reutilizada em todos os g^r
        inst = build_instance(app, (cx - HALF, cy - HALF, cx + HALF, cy + HALF),
                              [g], n_stations=N_POSTOS, ros_mult=ROS_MULT)
        cand = candidatas(inst, HORIZONTE)
        if len(cand) < 2:
            continue
        aceitas += 1
        if aceitas <= pular:
            continue          # ja coberta pela campanha anterior

        sz = inst["sizes"]
        b0 = free_arrival(inst)
        ameacadas = int((b0 <= HORIZONTE).sum())
        base = evaluate(inst, Plan(_unidades(inst, 1, regime), {}),
                        HORIZONTE, **KW)

        resumo = []
        for g_r in gs:
            units = _unidades(inst, g_r, regime)
            for nome, fn in funcs.items():
                t1 = time.perf_counter()
                res = fn(inst, units, HORIZONTE)
                dt = time.perf_counter() - t1
                ganho = (100.0 * (base.Z1 - res.Z1) / base.Z1
                         if base.Z1 > 0 else 0.0)
                linhas.append(dict(
                    inst=k, foco=g, g_r=g_r, metodo=nome,
                    regime=("distancia" if por_distancia else "EA"),
                    recursos=regime,
                    N_f=sz["N_f"], A_f=sz["A_f"], N_r=sz["N_r"],
                    A_r=sz["A_r"], n_cand=len(cand), ameacadas=ameacadas,
                    base_Z1=round(base.Z1, 2), Z1=round(res.Z1, 2),
                    Z2_km2=round(res.Z2, 3), Z3=round(res.Z3, 2),
                    Z4_min=round(res.Z4, 1), ganho_pct=round(ganho, 2),
                    n_ataques=res.n_attacks, viavel=int(res.feasible),
                    t_metodo_s=round(dt, 3)))
                # linha a linha: nao perde a campanha se cair, e deixa
                # acompanhar o andamento pelo proprio CSV
                if escritor[0] is None:
                    escritor[0] = csv.DictWriter(
                        fcsv, fieldnames=list(linhas[-1].keys()))
                    escritor[0].writeheader()
                escritor[0].writerow(linhas[-1])
                fcsv.flush()
                if nome == "feixe":
                    resumo.append(f"g={g_r}:{res.Z1:.0f}({res.n_attacks}atq)")
        k += 1
        print(f"  inst {k}/{n_inst}: |C|={len(cand)} base={base.Z1:.0f}  "
              + "  ".join(resumo))

    fcsv.close()
    print(f"\n-> {out_csv}")
    return linhas


def resumo(linhas: list[dict], gs: list[int]) -> None:
    import collections
    print(f"\n{'método':>8} {'g^r':>4} {'Z1 médio':>9} {'ganho%':>8} "
          f"{'ataques':>8} {'ganho vs g=1':>13}")
    por = collections.defaultdict(list)
    for r in linhas:
        por[(r["metodo"], r["g_r"])].append(r)
    for m in ("feixe", "prh", "gulosa"):
        z1 = {g: np.mean([r["Z1"] for r in por[(m, g)]]) for g in gs}
        for g in gs:
            rs = por[(m, g)]
            extra = (100.0 * (z1[1] - z1[g]) / z1[1]) if z1.get(1) else 0.0
            print(f"{m:>8} {g:>4} {z1[g]:>9.1f} "
                  f"{np.mean([r['ganho_pct'] for r in rs]):>8.1f} "
                  f"{np.mean([r['n_ataques'] for r in rs]):>8.2f} "
                  f"{extra:>12.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-inst", type=int, default=50)
    ap.add_argument("--pular", type=int, default=0,
                    help="salta as N primeiras instancias do MESMO "
                         "fluxo, para estender sem repetir")
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--gs", default="1,2,3,4",
                    help="tetos g^r a testar, separados por vírgula")
    ap.add_argument("--por-distancia", action="store_true",
                    help="tipo do ataque pela distância à frente (em vez do "
                         "rótulo do recurso, como em [EA])")
    ap.add_argument("--recursos", choices=sorted(REGIMES), default="ea",
                    help="'ea' = Tab. 2 do capítulo (t^fr=180 min); "
                         "'barreira' = semântica legada (t^fr infinito)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    gs = [int(x) for x in a.gs.split(",")]
    out = a.out or RL_DATA / f"ea_gr_{a.recursos}.csv"
    linhas = roda(a.n_inst, a.budget, gs, out,
                  por_distancia=a.por_distancia, regime=a.recursos,
                  pular=a.pular)
    resumo(linhas, gs)


if __name__ == "__main__":
    main()
