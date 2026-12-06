#!/usr/bin/env python3
"""
operators.py — T10: biblioteca de vizinhanças sobre rotas com sequências de
ataques.

Os operadores manipulam apenas `{unidade: [posições]}` e NÃO conhecem tempo,
fogo ou segurança: quem repara o que sai daqui é o decodificador (solution.py).
É o que permite que sejam simples e que qualquer meta-heurística os reaproveite.

Cobre o que o pré-projeto enumera — "inserção, remoção, reordenação e troca de
posições de ataque entre unidades, bem como a escolha entre ataque direto e
indireto" — mais a ruína/recriação de que a ALNS precisa:

    insert            insere uma posição livre numa rota
    remove            retira um ataque
    relocate_intra    move um ataque dentro da mesma rota
    relocate_inter    passa um ataque de uma rota para outra
    swap_inter        troca um ataque entre duas rotas
    two_opt           inverte um trecho de uma rota
    shift_position    troca a posição por outra que cubra a mesma célula
    ruin              remove um bloco de ataques (ALNS)
    recreate          recompõe gulosamente a partir de um conjunto de candidatas

Cada operador devolve NOVAS sequências (não altera as recebidas) ou `None`
quando não se aplica ao estado atual.
"""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np

from wildfire.core import ea_model as EA

Seqs = dict[int, list[int]]


def _copy(seqs: Mapping[int, Sequence[int]]) -> Seqs:
    return {u: list(s) for u, s in seqs.items()}


def _rotas_com_ataque(seqs: Seqs) -> list[int]:
    return [u for u, s in seqs.items() if s]


def _cap(units, u: int) -> int:
    for un in units:
        if un.idx == u:
            return un.resource.g_r
    return 1


# ── inserção e remoção ────────────────────────────────────────────────────────
def insert(seqs: Seqs, rng, units, livres: Sequence[int]) -> Seqs | None:
    """Insere uma posição livre em ponto aleatório de uma rota com folga."""
    livres = [p for p in livres
              if p not in {q for s in seqs.values() for q in s}]
    if not livres:
        return None
    candidatas = [u.idx for u in units
                  if len(seqs.get(u.idx, [])) < u.resource.g_r]
    if not candidatas:
        return None
    novo = _copy(seqs)
    u = int(rng.choice(candidatas))
    seq = novo.setdefault(u, [])
    seq.insert(int(rng.integers(len(seq) + 1)), int(rng.choice(livres)))
    return novo


def remove(seqs: Seqs, rng, units=None, livres=None) -> Seqs | None:
    """Retira um ataque ao acaso."""
    rotas = _rotas_com_ataque(seqs)
    if not rotas:
        return None
    novo = _copy(seqs)
    u = int(rng.choice(rotas))
    del novo[u][int(rng.integers(len(novo[u])))]
    if not novo[u]:
        del novo[u]
    return novo


# ── reordenação e troca ───────────────────────────────────────────────────────
def relocate_intra(seqs: Seqs, rng, units=None, livres=None) -> Seqs | None:
    """Move um ataque para outra posição da MESMA rota (reordenação)."""
    rotas = [u for u, s in seqs.items() if len(s) >= 2]
    if not rotas:
        return None
    novo = _copy(seqs)
    u = int(rng.choice(rotas))
    seq = novo[u]
    i = int(rng.integers(len(seq)))
    p = seq.pop(i)
    j = int(rng.integers(len(seq) + 1))
    seq.insert(j, p)
    return novo if seq != seqs[u] else None


def relocate_inter(seqs: Seqs, rng, units, livres=None) -> Seqs | None:
    """Passa um ataque de uma rota para outra que tenha folga."""
    origens = _rotas_com_ataque(seqs)
    if not origens:
        return None
    novo = _copy(seqs)
    u = int(rng.choice(origens))
    destinos = [un.idx for un in units
                if un.idx != u and len(novo.get(un.idx, [])) < un.resource.g_r]
    if not destinos:
        return None
    v = int(rng.choice(destinos))
    p = novo[u].pop(int(rng.integers(len(novo[u]))))
    if not novo[u]:
        del novo[u]
    seq = novo.setdefault(v, [])
    seq.insert(int(rng.integers(len(seq) + 1)), p)
    return novo


def swap_inter(seqs: Seqs, rng, units=None, livres=None) -> Seqs | None:
    """Troca um ataque entre duas rotas (não altera o nº de ataques de cada)."""
    rotas = _rotas_com_ataque(seqs)
    if len(rotas) < 2:
        return None
    novo = _copy(seqs)
    u, v = (int(x) for x in rng.choice(rotas, 2, replace=False))
    i = int(rng.integers(len(novo[u])))
    j = int(rng.integers(len(novo[v])))
    novo[u][i], novo[v][j] = novo[v][j], novo[u][i]
    return novo


def two_opt(seqs: Seqs, rng, units=None, livres=None) -> Seqs | None:
    """Inverte um trecho de uma rota — o 2-opt clássico, aqui sobre a ordem
    dos ataques."""
    rotas = [u for u, s in seqs.items() if len(s) >= 3]
    if not rotas:
        return None
    novo = _copy(seqs)
    seq = novo[int(rng.choice(rotas))]
    i, j = sorted(int(x) for x in rng.choice(len(seq), 2, replace=False))
    if j - i < 1:
        return None
    seq[i:j + 1] = seq[i:j + 1][::-1]
    return novo


def shift_position(seqs: Seqs, rng, units, livres, inst=None,
                   a_r_m: float = 1000.0) -> Seqs | None:
    """Troca uma posição de ataque por OUTRA que cubra célula em comum.

    É o movimento específico deste problema: atacar a mesma frente de fogo de um
    ponto vizinho da estrada, que pode ser alcançável mais cedo ou por caminho
    mais seguro. Sem `inst` não há como saber a cobertura, e o operador vira uma
    troca por posição livre qualquer.
    """
    rotas = _rotas_com_ataque(seqs)
    if not rotas:
        return None
    usadas = {q for s in seqs.values() for q in s}
    disponiveis = [p for p in livres if p not in usadas]
    if not disponiveis:
        return None
    novo = _copy(seqs)
    u = int(rng.choice(rotas))
    i = int(rng.integers(len(novo[u])))
    atual = novo[u][i]
    if inst is not None:
        cob = set(int(c) for c in EA.covered_cells(inst, atual, a_r_m))
        vizinhas = [p for p in disponiveis
                    if cob & set(int(c) for c
                                 in EA.covered_cells(inst, p, a_r_m))]
        if vizinhas:
            disponiveis = vizinhas
    novo[u][i] = int(rng.choice(disponiveis))
    return novo


# ── ruína e recriação (ALNS) ──────────────────────────────────────────────────
def ruin(seqs: Seqs, rng, units=None, livres=None, frac: float = 0.3) -> Seqs:
    """Remove uma fração dos ataques. Sempre se aplica (pode não remover nada
    se o plano já estiver vazio)."""
    todos = [(u, i) for u, s in seqs.items() for i in range(len(s))]
    if not todos:
        return _copy(seqs)
    k = max(1, int(round(frac * len(todos))))
    alvos = rng.choice(len(todos), size=min(k, len(todos)), replace=False)
    fora = {todos[int(a)] for a in np.atleast_1d(alvos)}
    novo: Seqs = {}
    for u, s in seqs.items():
        resto = [p for i, p in enumerate(s) if (u, i) not in fora]
        if resto:
            novo[u] = resto
    return novo


def recreate(seqs: Seqs, rng, units, livres: Sequence[int],
             score: Callable[[Seqs], float], tentativas: int = 12) -> Seqs:
    """Recompõe gulosamente: insere a candidata que mais melhora `score`
    (menor é melhor), até não haver ganho ou folga.

    `score` recebe sequências e devolve o objetivo já decodificado — assim a
    recriação nunca vê as restrições, só o valor."""
    atual = _copy(seqs)
    usadas = {q for s in atual.values() for q in s}
    pool = [p for p in livres if p not in usadas]
    melhor = score(atual)
    while pool:
        com_folga = [u.idx for u in units
                     if len(atual.get(u.idx, [])) < u.resource.g_r]
        if not com_folga:
            break
        amostra = pool if len(pool) <= tentativas else [
            pool[int(i)] for i in rng.choice(len(pool), tentativas,
                                             replace=False)]
        escolha = None
        for p in amostra:
            for u in com_folga:
                tent = _copy(atual)
                tent.setdefault(u, []).append(p)
                z = score(tent)
                if escolha is None or z < escolha[0]:
                    escolha = (z, u, p)
        if escolha is None or escolha[0] >= melhor - 1e-9:
            break
        melhor, u, p = escolha
        atual.setdefault(u, []).append(p)
        pool.remove(p)
    return atual


# Vizinhanças de assinatura uniforme (seqs, rng, units, livres) -> Seqs | None,
# ordenadas por custo crescente — é a ordem que a busca local percorre.
NEIGHBORHOODS: dict[str, Callable] = {
    "remove":         remove,
    "relocate_intra": relocate_intra,
    "swap_inter":     swap_inter,
    "relocate_inter": relocate_inter,
    "two_opt":        two_opt,
    "insert":         insert,
    "shift_position": shift_position,
}


if __name__ == "__main__":
    print("operators: vizinhanças do ataque estendido (T10): "
          + ", ".join(NEIGHBORHOODS))
