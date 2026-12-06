#!/usr/bin/env python3
"""
prh.py — T8: Positioning and Routing Heuristic (PRH) de Alvelos et al. (Networks
86(1):80-102, 2025), adaptada ao regime de MÚLTIPLOS ATAQUES do ataque estendido
(Alvelos, Marto & Mendes, LNOR/Springer 2026).

É o método de REFERÊNCIA heurístico do trabalho: as meta-heurísticas da Fase 5 e
as políticas aprendidas são comparadas contra ela, e não apenas contra a gulosa
de menor viagem do simulador.

A PRH original decompõe o problema em duas etapas:

  1. POSICIONAMENTO — escolhe posições que interceptam os caminhos de propagação
     do fogo, sem ainda decidir quem vai a cada uma;
  2. ROTEAMENTO — designa unidades às posições escolhidas e ordena as visitas.

No ataque INICIAL, a etapa 2 é uma designação simples: cada unidade recebe uma
posição. No ataque ESTENDIDO, ela passa a construir SEQUÊNCIAS de até g^r
posições por unidade — concluído um ataque, a unidade segue para a próxima
posição que ainda alcance a tempo. É essa a adaptação; o resto da estrutura de
[IA] se mantém.

Critério de posicionamento
    Uma posição vale pelo que ela IMPEDE de arder. Ordena-se por ganho marginal
    — o peso queimado que deixa de sê-lo se aquela posição for atacada —, que é
    a tradução direta de "interceptar os caminhos de propagação" quando o
    avaliador já devolve a área queimada decisão-dependente.

Todo plano produzido aqui é pontuado pelo avaliador comum (`ea_model.evaluate`),
como o de qualquer outro método.

Uso:
    from wildfire.heuristics.prh import solve_prh
    plan, res = solve_prh(inst, units, horizon=360.0)
"""
from __future__ import annotations

import numpy as np

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import (EvalResult, Plan, Unit, evaluate,
                                    melhor_chave)


def _candidatas(inst: dict, horizon: float, a_r_m: float) -> dict[int, set[int]]:
    """Posições que cobrem alguma célula ameaçada no horizonte → cobertura.

    Posição que não cobre nada é passagem, não alvo — atacar de lá não muda o
    fogo. Sem G^r na instância, a posição é a própria célula."""
    b0 = EA.free_arrival(inst)
    ameacadas = {i for i in range(inst["n_nodes"]) if b0[i] <= horizon}
    out: dict[int, set[int]] = {}
    for p in range(EA.n_positions(inst)):
        cov = {int(c) for c in EA.covered_cells(inst, p, a_r_m)} & ameacadas
        if cov:
            out[p] = cov
    return out


def solve_prh(
    inst: dict,
    units: list[Unit],
    horizon: float = 360.0,
    *,
    a_r_m: float | None = None,
    n_pos_max: int | None = None,
    pool: list[int] | None = None,
    attacked_burns: bool = True,
    water_capacity: bool = False,
    **eval_kw,
) -> tuple[Plan, EvalResult]:
    """Resolve a instância pela PRH adaptada.

    n_pos_max: limita quantas posições a etapa 1 mantém (a PRH de [IA] trabalha
    sobre um conjunto reduzido de posições promissoras, não sobre a malha toda).

    `**eval_kw` é repassado ao avaliador, como nas meta-heurísticas: sem isso a
    PRH ficaria presa a um regime de avaliação enquanto as demais seguem o que a
    campanha pedir, e a comparação deixaria de ser entre métodos.
    """
    _av = dict(eval_kw, attacked_burns=attacked_burns,
               water_capacity=water_capacity)
    if a_r_m is None:
        a_r_m = float(inst["params"].get("ea_attack_radius_m", 1000.0))
    cobertura = _candidatas(inst, horizon, a_r_m)
    if pool is not None:
        # `pool` restringe a posições dadas de fora — usado quando a comparação
        # com o MIP exige que todos disputem o mesmo subconjunto tratável.
        # NÃO confundir com `n_pos_max`, que corta por GANHO depois da etapa 1;
        # este corta ANTES, e pelo critério de quem o forneceu.
        cobertura = {p: c for p, c in cobertura.items() if p in set(pool)}
    if not cobertura:
        plan = Plan(units, {})
        return plan, evaluate(inst, plan, horizon, **_av)

    def pontua(plan: Plan) -> float:
        return evaluate(inst, plan, horizon, **_av).Z1

    # ── Etapa 1: posicionamento ───────────────────────────────────────────────
    # Cada posição é avaliada isoladamente pelo peso que impede de arder. As
    # melhores formam o conjunto sobre o qual a etapa 2 roteia.
    vazio = Plan(units, {})
    aval_vazio = evaluate(inst, vazio, horizon, **_av)
    base = aval_vazio.Z1
    ganho: dict[int, float] = {}
    for p in cobertura:
        tent = Plan.from_sequences(units, {units[0].idx: [p]})
        ganho[p] = base - pontua(tent)
    promissoras = sorted(cobertura, key=lambda p: -ganho[p])
    if n_pos_max is not None:
        promissoras = promissoras[:n_pos_max]

    # ── Etapa 2: roteamento com múltiplos ataques ─────────────────────────────
    # Percorre-se as unidades em rodadas: em cada rodada, cada unidade estende
    # sua rota com a melhor posição ainda livre que ela alcance a tempo. A
    # viabilidade temporal é decidida pelo AVALIADOR — a heurística não mantém
    # relógio próprio, e portanto não pode divergir dele.
    rotas: dict[int, list[int]] = {u.idx: [] for u in units}
    usadas: set[int] = set()
    melhor_z = aval_vazio.chave
    progrediu = True
    while progrediu:
        progrediu = False
        for u in units:
            if len(rotas[u.idx]) >= u.resource.g_r:
                continue
            escolha = None
            for p in promissoras:
                if p in usadas:
                    continue
                tentativa = {k: list(v) for k, v in rotas.items()}
                tentativa[u.idx].append(p)
                plan = Plan.from_sequences(units, tentativa)
                r = evaluate(inst, plan, horizon, **_av)
                if not r.feasible:
                    continue
                # mesma ordem lexicográfica das meta-heurísticas (Z1->Z3->Z4):
                # estender a rota para salvar exatamente o mesmo custa Z4
                # (Z3 conta UNIDADES acionadas, não ataques, e não muda aqui)
                # e, por [EA], não é melhoria — é piora
                if escolha is None or melhor_chave(r.chave, escolha[0]):
                    escolha = (r.chave, p)
            if escolha is not None and melhor_chave(escolha[0], melhor_z):
                melhor_z, p = escolha
                rotas[u.idx].append(p)
                usadas.add(p)
                progrediu = True

    plan = Plan.from_sequences(units, {k: v for k, v in rotas.items() if v})
    return plan, evaluate(inst, plan, horizon, **_av)


if __name__ == "__main__":
    print("prh: heurística de referência (T8). "
          "solve_prh(inst, units, horizon) -> (Plan, EvalResult)")
