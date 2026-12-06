#!/usr/bin/env python3
"""
grasp.py — T12: GRASP (Greedy Randomized Adaptive Search Procedure) para o
ataque estendido.

Cada iteração faz duas coisas:
  1. CONSTRÓI uma solução pela gulosa-regret randomizada por lista restrita
     (construct.randomized, parâmetro alpha);
  2. MELHORA-A por busca local de descida sobre as vizinhanças de operators.py,
     em esquema VND — percorre as vizinhanças na ordem dada e, a cada melhora,
     recomeça da primeira.

Guarda-se a melhor solução encontrada. O critério de parada é ORÇAMENTO DE TEMPO
DE PAREDE, não número de iterações: a comparação do pré-projeto é sob a exigência
de resposta de uma central de comando, e só o orçamento de tempo torna
comparáveis métodos com custos por iteração tão diferentes.

Assinatura uniforme de todos os métodos da Fase 5:
    solve(inst, units, horizon, budget_s, seed) -> Decoded
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from wildfire.core.ea_model import Unit
from wildfire.heuristics.ea import operators as OP
from wildfire.heuristics.ea.construct import candidatas, randomized
from wildfire.heuristics.ea.solution import Decoded, decode, melhor_que

# Ordem de custo crescente: as baratas primeiro, como manda o VND
VND_ORDER = ["relocate_intra", "swap_inter", "relocate_inter", "two_opt",
             "shift_position", "remove", "insert"]


def busca_local(inst: dict, units: Sequence[Unit], horizon: float,
                partida: Decoded, livres: Sequence[int],
                rng: np.random.Generator, prazo: float,
                tentativas_por_viz: int = 12, trace: list | None = None,
                **eval_kw) -> Decoded:
    """Descida VND: aceita a primeira melhora e volta à primeira vizinhança.

    trace: se dada uma lista, recebe um registro por visita a uma vizinhança
    (nome, sorteios feitos, se melhorou, Z1 e plano depois). Só acrescenta à
    lista, para as figuras passo a passo; com e sem ela, o mesmo resultado.
    """
    melhor = partida
    i = 0
    while i < len(VND_ORDER) and time.perf_counter() < prazo:
        op = OP.NEIGHBORHOODS[VND_ORDER[i]]
        melhorou = False
        sorteios = 0
        for _ in range(tentativas_por_viz):
            if time.perf_counter() >= prazo:
                break
            sorteios += 1
            viz = op(melhor.seqs, rng, units, livres)
            if viz is None:
                continue
            d = decode(inst, units, viz, horizon, **eval_kw)
            if melhor_que(d, melhor):
                melhor, melhorou = d, True
                break
        if trace is not None:
            trace.append(dict(
                viz=VND_ORDER[i], sorteios=sorteios, melhorou=melhorou,
                Z1=float(melhor.Z1),
                seqs={a: list(b) for a, b in melhor.seqs.items()}))
        i = 0 if melhorou else i + 1
    return melhor


def solve(
    inst: dict,
    units: Sequence[Unit],
    horizon: float = 360.0,
    budget_s: float = 60.0,
    seed: int | None = None,
    *,
    alpha: float = 0.3,
    tentativas_por_viz: int = 12,
    pool: Sequence[int] | None = None,
    trace: list | None = None,
    **eval_kw,
) -> Decoded:
    """GRASP com orçamento de tempo de parede.

    trace : se dada uma lista, recebe um registro por iteração (instante, Z1
            da construção, Z1 depois da busca local, melhor até ali, e os dois
            planos). Só acrescenta à lista, para as figuras do relatório.

    alpha : largura da lista restrita da construção, em fração da faixa de
            arrependimentos. 0 é a gulosa; 1 é sorteio entre todas.
    tentativas_por_viz : vizinhos SORTEADOS por vizinhança na busca local antes
            de passar à seguinte. A vizinhança não é enumerada.

        Exposto em 20/11/2026 para a calibração com SMAC. O padrão, 12, é o de
        todas as campanhas anteriores. MEDIDO na Fase 3 de GCC118, na busca
        local isolada a partir da gulosa: 12 sorteios melhoram Z1 em 0 de 16
        instâncias (mediana das sementes), 200 em 6 de 16. O GRASP herda a
        mesma busca local, e não se sabe ainda quanto perde com 12.
    """
    rng = np.random.default_rng(seed)
    inicio = time.perf_counter()
    prazo = inicio + float(budget_s)
    livres = list(candidatas(inst, horizon) if pool is None else pool)

    melhor = decode(inst, units, {}, horizon, **eval_kw)
    if not livres:
        return melhor

    while time.perf_counter() < prazo:
        cand = randomized(inst, units, horizon, rng, alpha=alpha,
                          pool=livres, **eval_kw)
        construida = cand
        cand = busca_local(inst, units, horizon, cand, livres, rng, prazo,
                           tentativas_por_viz=tentativas_por_viz, **eval_kw)
        if melhor_que(cand, melhor):
            melhor = cand
        if trace is not None:
            trace.append(dict(
                t=time.perf_counter() - inicio,
                Z1_construcao=float(construida.Z1), Z1_busca=float(cand.Z1),
                Z1_melhor=float(melhor.Z1),
                seqs_construcao={a: list(b) for a, b in construida.seqs.items()},
                seqs_busca={a: list(b) for a, b in cand.seqs.items()}))
    return melhor


if __name__ == "__main__":
    print("grasp: T12 — solve(inst, units, horizon, budget_s, seed) -> Decoded")
