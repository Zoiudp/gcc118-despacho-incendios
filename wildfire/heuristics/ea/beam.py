#!/usr/bin/env python3
"""
beam.py — T14: busca em feixe iterada (iterated beam search) para o ataque
estendido, na linha de Delazeri & Ritt, "Iterated Beam Search for Wildland Fire
Suppression" (UFRGS, 2025) — referência [2] do pré-projeto.

A árvore de decisões é a da construção: um NÍVEL acrescenta um ataque a alguma
rota; um NÓ é uma solução parcial `{unidade: [posições]}`. Em cada nível
expandem-se todos os nós do feixe, avaliam-se os filhos e mantêm-se os `W`
melhores — é uma busca em largura truncada, que examina W alternativas em
paralelo em vez de uma só, como faz a gulosa.

O "iterada" do nome: terminado um feixe, recomeça-se com largura maior e com
desempate aleatório, até esgotar o orçamento. Assim o método usa todo o tempo
disponível e não fica preso à ordem de uma única execução.

DUAS DECISÕES DE PROJETO QUE O PROBLEMA IMPÕE
  1. O guia do feixe é o objetivo JÁ DECODIFICADO (Z1 do plano reparado), e não
     uma estimativa: aqui, um ataque pode ser desfeito pelo reparo, e ordenar
     por estimativa colocaria no feixe nós que não existem como solução.
  2. Filhos duplicados são podados por assinatura da solução — rotas diferentes
     na ordem de geração levam à mesma solução com frequência, e sem a poda o
     feixe enche de cópias.
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from wildfire.core.ea_model import Unit
from wildfire.heuristics.ea.construct import candidatas
from wildfire.heuristics.ea.solution import Decoded, decode, melhor_que

Seqs = dict[int, list[int]]


def _assinatura(seqs: Seqs) -> tuple:
    """Identidade da solução para poda de duplicados."""
    return tuple(sorted((u, tuple(s)) for u, s in seqs.items() if s))


def _filhos(seqs: Seqs, units: Sequence[Unit], livres: Sequence[int]) -> list[Seqs]:
    """Um filho por (unidade com folga, posição ainda livre), acrescentada ao
    fim da rota — a ordem interna é explorada pelas reordenações das demais
    meta-heurísticas, não aqui."""
    usadas = {p for s in seqs.values() for p in s}
    out: list[Seqs] = []
    for u in units:
        seq = seqs.get(u.idx, [])
        if len(seq) >= u.resource.g_r:
            continue
        for p in livres:
            if p in usadas:
                continue
            novo = {a: list(b) for a, b in seqs.items()}
            novo.setdefault(u.idx, []).append(int(p))
            out.append(novo)
    return out


def _um_feixe(inst: dict, units: Sequence[Unit], horizon: float,
              livres: Sequence[int], largura: int, rng, prazo: float,
              **eval_kw) -> Decoded:
    """Uma execução de feixe com a largura dada."""
    raiz = decode(inst, units, {}, horizon, **eval_kw)
    melhor = raiz
    feixe: list[Decoded] = [raiz]
    vistos: set[tuple] = {_assinatura(raiz.seqs)}

    while feixe and time.perf_counter() < prazo:
        candidatos: list[Decoded] = []
        for no in feixe:
            for filho in _filhos(no.seqs, units, livres):
                if time.perf_counter() >= prazo:
                    break
                d = decode(inst, units, filho, horizon, **eval_kw)
                assin = _assinatura(d.seqs)
                if assin in vistos:
                    continue
                vistos.add(assin)
                candidatos.append(d)
                if melhor_que(d, melhor):
                    melhor = d
        if not candidatos:
            break
        # desempate aleatório: sem ele, execuções sucessivas repetiriam o
        # mesmo feixe e a iteração não acrescentaria nada
        # o feixe é podado pela MESMA ordem lexicográfica que decide o
        # vencedor; ordenar só por Z1 deixaria sobreviver o nó que gasta
        # uma perna a mais para salvar o mesmo
        chaves = [(*c.chave, float(rng.random())) for c in candidatos]
        ordem = sorted(range(len(candidatos)), key=lambda i: chaves[i])
        feixe = [candidatos[i] for i in ordem[:largura]]
    return melhor


def solve(
    inst: dict,
    units: Sequence[Unit],
    horizon: float = 360.0,
    budget_s: float = 60.0,
    seed: int | None = None,
    *,
    largura_inicial: int = 4,
    fator: float = 2.0,
    largura_max: int = 256,
    pool: Sequence[int] | None = None,
    **eval_kw,
) -> Decoded:
    """Busca em feixe iterada, com orçamento de tempo de parede."""
    rng = np.random.default_rng(seed)
    prazo = time.perf_counter() + float(budget_s)
    livres = list(candidatas(inst, horizon) if pool is None else pool)

    melhor = decode(inst, units, {}, horizon, **eval_kw)
    if not livres:
        return melhor

    largura = max(1, int(largura_inicial))
    while time.perf_counter() < prazo:
        d = _um_feixe(inst, units, horizon, livres, largura, rng, prazo,
                      **eval_kw)
        if melhor_que(d, melhor):
            melhor = d
        largura = min(int(largura * fator), largura_max)
    return melhor


if __name__ == "__main__":
    print("beam: T14 — busca em feixe iterada. "
          "solve(inst, units, horizon, budget_s, seed) -> Decoded")
