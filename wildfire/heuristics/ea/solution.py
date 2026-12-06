#!/usr/bin/env python3
"""
solution.py — T9: representação da solução, DECODIFICADOR e REPARO.

É a peça central da Fase 5. Sem ela, cada meta-heurística teria de reimplementar
as janelas temporais de [EA] — e, como já se viu neste projeto, quem mantém
relógio próprio acaba divergindo do avaliador e produzindo planos que parecem
bons e são inviáveis.

CONTRATO
    A solução é `{unidade: [posições, na ordem de ataque]}` — nada mais. Os
    operadores de vizinhança (operators.py) manipulam essas listas livremente,
    sem saber de tempo, fogo ou segurança. O decodificador é o único que sabe:

        decode(inst, units, seqs, horizon) -> Decoded(plan, res, dropped)

    Ele avalia o plano e, se houver violação, REMOVE os ataques culpados e
    reavalia, até restar um plano viável. Os operadores podem, portanto, ser
    "burros": toda saída do decodificador é viável por construção.

POR QUE O REPARO É NECESSÁRIO, E NÃO UM REMENDO
    O problema é simultâneo: os instantes de chegada do fogo dependem de TODOS
    os ataques do plano, inclusive dos que vêm depois na rota. Um ataque tardio
    pode atrasar o fogo numa célula coberta por um ataque anterior e, pela
    restrição (16), prender aquela guarnição até a supressão terminar ali — o
    que empurra as pernas seguintes para além do horizonte. Nenhuma construção
    sequencial consegue prever isso; medido em instâncias reais de Minas Gerais,
    acontece em cerca de 8% dos planos gulosos. O reparo é a forma correta de
    lidar: constrói-se livremente e deixa-se o avaliador podar.

ORDEM DE REMOÇÃO
    Remove-se o ataque culpado MAIS TARDIO de cada rota primeiro. Remover o mais
    cedo mudaria toda a cronologia a jusante e tenderia a descartar trabalho
    útil; o mais tardio é, por construção, o que menos compromete o resto.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from wildfire.core.ea_model import (EvalResult, Plan, Unit, evaluate,
                                    melhor_chave)

MAX_REPAIR_PASSES = 32


@dataclass
class Decoded:
    """Resultado da decodificação: plano viável, sua avaliação e o que caiu."""
    plan: Plan
    res: EvalResult
    seqs: dict[int, list[int]]
    dropped: list[tuple[int, int]]        # (unidade, posição removida)

    @property
    def Z1(self) -> float:
        return self.res.Z1

    @property
    def objectives(self) -> tuple[float, float, float, float]:
        return self.res.objectives

    @property
    def chave(self) -> tuple[float, float, float]:
        """Chave lexicográfica de [EA] (Z1 -> Z3 -> Z4), definida no avaliador.

        Motivação concreta: no foco 58494 o PRH gasta 8 ataques para o mesmo
        Z1=66 que o ALNS e o feixe obtêm com 7, e comparando só Z1 isso contava
        como empate — que [EA] não declararia.
        """
        return self.res.chave


def melhor_que(a, b, tol: float = 1e-9) -> bool:
    """`a` é estritamente melhor que `b` na ordem lexicográfica de [EA].

    Aceita qualquer objeto com `.chave` — `Decoded` ou `EvalResult` — para que
    o PRH e as meta-heurísticas usem literalmente o mesmo critério.
    """
    return melhor_chave(a.chave, b.chave, tol)


def normalize(seqs: Mapping[int, Sequence[int]]) -> dict[int, list[int]]:
    """Sequências saneadas: sem repetição de posição (na mesma rota ou entre
    rotas — uma posição atacada duas vezes não acrescenta nada) e sem rotas
    vazias."""
    vistas: set[int] = set()
    out: dict[int, list[int]] = {}
    for u in sorted(seqs):
        seq = []
        for p in seqs[u]:
            p = int(p)
            if p in vistas:
                continue
            vistas.add(p)
            seq.append(p)
        if seq:
            out[u] = seq
    return out


def decode(
    inst: dict,
    units: Sequence[Unit],
    seqs: Mapping[int, Sequence[int]],
    horizon: float,
    **eval_kw,
) -> Decoded:
    """Sequências → plano VIÁVEL, removendo os ataques que violam restrições."""
    atual = normalize(seqs)
    dropped: list[tuple[int, int]] = []

    for _ in range(MAX_REPAIR_PASSES):
        plan = Plan.from_sequences(units, atual)
        res = evaluate(inst, plan, horizon, **eval_kw)
        if res.feasible:
            return Decoded(plan=plan, res=res, seqs=atual, dropped=dropped)

        # um culpado por rota, o mais tardio (ver cabeçalho)
        por_rota: dict[int, int] = {}
        for u, k in res.offenders:
            if u not in por_rota or k > por_rota[u]:
                por_rota[u] = k
        if not por_rota:                  # violação sem culpado identificável
            break
        for u, k in por_rota.items():
            if u in atual and k < len(atual[u]):
                dropped.append((u, atual[u][k]))
                del atual[u][k]
        atual = {u: s for u, s in atual.items() if s}

    plan = Plan.from_sequences(units, atual)
    res = evaluate(inst, plan, horizon, **eval_kw)
    return Decoded(plan=plan, res=res, seqs=atual, dropped=dropped)


def seqs_of(plan: Plan) -> dict[int, list[int]]:
    """Caminho inverso: plano → sequências, para os operadores trabalharem."""
    return {u: [a.pos for a in seq] for u, seq in plan.routes.items() if seq}


def positions_used(seqs: Mapping[int, Sequence[int]]) -> set[int]:
    return {int(p) for seq in seqs.values() for p in seq}


if __name__ == "__main__":
    print("solution: decodificador e reparo (T9). "
          "decode(inst, units, seqs, horizon) -> Decoded")
