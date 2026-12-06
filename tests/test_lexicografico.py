#!/usr/bin/env python3
"""
Ordem lexicográfica de [EA] (Z1 -> Z3 -> Z4).

Por que este teste existe: a versão anterior comparava só Z1, e no foco 58494 o
PRH gastava 8 ataques para o mesmo Z1=66 que o ALNS e o feixe obtinham com 7 —
contando empate onde [EA] declara derrota. O critério é fácil de escrever errado
de duas formas, e ambas são verificadas aqui:

  • aplicar a tolerância à chave inteira, e então Z3 nunca chega a decidir;
  • deixar Z3 compensar uma piora em Z1, que é o oposto de lexicográfico.
"""
from __future__ import annotations

import numpy as np
import pytest

from wildfire.core.ea_model import melhor_chave
from wildfire.heuristics.ea.solution import melhor_que


class _Falso:
    """Objeto mínimo com `.chave` — é tudo o que `melhor_que` exige."""

    def __init__(self, z1, z3, z4):
        self.chave = (float(z1), float(z3), float(z4))


# ── a cascata ────────────────────────────────────────────────────────────────
def test_z1_decide_primeiro():
    assert melhor_chave((10.0, 99.0, 99.0), (11.0, 0.0, 0.0))
    assert not melhor_chave((11.0, 0.0, 0.0), (10.0, 99.0, 99.0))


def test_z3_desempata_z1():
    """O caso do foco 58494: mesmo peso salvo, um ataque a menos."""
    assert melhor_chave((66.0, 7.0, 400.0), (66.0, 8.0, 400.0))
    assert not melhor_chave((66.0, 8.0, 400.0), (66.0, 7.0, 400.0))


def test_z4_desempata_z1_e_z3():
    assert melhor_chave((66.0, 7.0, 380.0), (66.0, 7.0, 400.0))


def test_empate_total_nao_e_melhoria():
    """Estritamente melhor: empate não substitui o incumbente.

    Se empate contasse como melhoria, ALNS e feixe trocariam de incumbente a
    cada iteração lateral e o `melhor` reportado dependeria da última sorteada.
    """
    k = (66.0, 7.0, 400.0)
    assert not melhor_chave(k, k)


def test_z3_nao_compensa_z1():
    """Lexicográfico, não soma ponderada: Z3 ótimo não salva Z1 pior."""
    assert not melhor_chave((67.0, 0.0, 0.0), (66.0, 1e6, 1e6))


# ── a tolerância ─────────────────────────────────────────────────────────────
def test_tolerancia_por_componente_deixa_z3_decidir():
    """Z1 empatado DENTRO da tolerância: quem decide é Z3, não o ruído."""
    a = (66.0, 7.0, 400.0)
    b = (66.0 + 1e-12, 8.0, 400.0)      # Z1 pior por ruído de float
    assert melhor_chave(a, b), "ruído em Z1 impediu Z3 de decidir"


def test_tolerancia_nao_engole_diferenca_real_em_z1():
    a = (66.0, 99.0, 99.0)
    b = (66.5, 0.0, 0.0)
    assert melhor_chave(a, b)
    assert not melhor_chave(b, a)


def test_tolerancia_configuravel():
    a, b = (66.0, 7.0, 0.0), (66.4, 1.0, 0.0)
    assert melhor_chave(a, b)                    # tol padrão: Z1 decide
    assert not melhor_chave(a, b, tol=1.0)       # tol larga: Z1 empata, Z3 manda
    assert melhor_chave(b, a, tol=1.0)


# ── o adaptador usado pelas meta-heurísticas ─────────────────────────────────
def test_melhor_que_usa_a_chave():
    assert melhor_que(_Falso(66, 7, 400), _Falso(66, 8, 400))
    assert not melhor_que(_Falso(66, 8, 400), _Falso(66, 7, 400))


def test_melhor_que_aceita_evalresult_e_decoded():
    """PRH (EvalResult) e meta-heurísticas (Decoded) têm de usar o MESMO
    critério — é o ponto do adaptador aceitar os dois."""
    from wildfire.core.ea_model import EvalResult, Plan
    from wildfire.heuristics.ea.solution import Decoded

    def _res(z1, z3, z4):
        return EvalResult(Z1=z1, Z2=0.0, Z3=z3, Z4=z4, feasible=True,
                          violations=[], offenders=[], t_fire=np.zeros(1),
                          burned=set(), n_attacks=0, plan=Plan([], {}))

    r_barato, r_caro = _res(66.0, 7.0, 400.0), _res(66.0, 8.0, 400.0)
    assert melhor_que(r_barato, r_caro)

    d_barato = Decoded(plan=r_barato.plan, res=r_barato, seqs={}, dropped=[])
    d_caro = Decoded(plan=r_caro.plan, res=r_caro, seqs={}, dropped=[])
    assert melhor_que(d_barato, d_caro)
    assert d_barato.chave == r_barato.chave     # Decoded delega ao avaliador


def test_chave_ignora_z2():
    """Z2 é Z1 sem pesos: não pode desempatar nada por conta própria."""
    from wildfire.core.ea_model import EvalResult, Plan

    def _res(z2):
        return EvalResult(Z1=66.0, Z2=z2, Z3=7.0, Z4=400.0, feasible=True,
                          violations=[], offenders=[], t_fire=np.zeros(1),
                          burned=set(), n_attacks=0, plan=Plan([], {}))

    assert _res(1.0).chave == _res(999.0).chave


def test_ordenacao_por_chave_e_estavel_e_correta():
    """`sorted(..., key=.chave)` é o que o feixe usa para podar."""
    itens = [_Falso(66, 8, 400), _Falso(66, 7, 500), _Falso(65, 99, 99),
             _Falso(66, 7, 400)]
    ordem = sorted(itens, key=lambda x: x.chave)
    assert [x.chave for x in ordem] == [
        (65.0, 99.0, 99.0), (66.0, 7.0, 400.0),
        (66.0, 7.0, 500.0), (66.0, 8.0, 400.0)]
