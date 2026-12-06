#!/usr/bin/env python3
"""Todos os métodos têm de disputar o MESMO conjunto de posições.

POR QUE ESTE TESTE EXISTE
    O MIP só é tratável sobre um subconjunto das posições de ataque. Para que
    "a heurística fica a x% do ótimo" seja frase verdadeira, o exato e as
    heurísticas precisam decidir sobre o mesmo conjunto — senão o exato resolve
    um problema menor e perde por construção.

    Medido em 25/09/2026, antes da correção: o MIP recebia 12 posições e as
    heurísticas recebiam todas (mediana 29, máximo 59 nas 50 instâncias da
    campanha). A comparação estava enviesada CONTRA o exato, e foi sobre ela
    que o MIP deixou de ser referência de otimalidade.

    A regra de seleção passou a viver num lugar só — `candidatas_urgentes` — e
    todo método a consome.

POR QUE O POOL É FORÇADO, E NÃO O "NATURAL"
    A primeira versão deste teste usava as posições mais urgentes como pool.
    Passava, e não valia nada: os métodos escolhiam a posição do foco, que
    está sempre entre as mais urgentes, de modo que "não usou nada de fora"
    era verdade por acidente.

    Aqui o pool EXCLUI de propósito a posição que todos escolheriam. E há uma
    asserção de guarda — `test_o_pool_forcado_discrimina` — que falha se algum
    dia os métodos passarem a escolher dentro do pool sozinhos, tornando os
    demais testes vazios de novo.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from wildfire.core.ea_model import BARRIER_DIRECT, Unit
from wildfire.heuristics import prh as PRH
from wildfire.heuristics.ea import alns, beam, grasp
from wildfire.heuristics.ea.construct import (alcancaveis, candidatas,
                                              candidatas_por_ganho,
                                              ganho_isolado,
                                              candidatas_urgentes,
                                              greedy_regret)
from tests.test_auditoria_ea import corredor  # noqa: F401  (fixture do pytest)

KW = dict(water_capacity=False, check_windows=False, check_safety=False)
H = 10_000.0
A_R = 100.0                    # cobre exatamente uma célula no corredor
POOL = [3, 4]                  # exclui a posição 0, que é o foco


@pytest.fixture
def unidade():
    """Barreira sem preparo: garante que atacar de fato compense."""
    return [Unit(idx=0, station_id=0,
                 resource=replace(BARRIER_DIRECT, g_r=3, a_r_m=A_R, n_r=0.0))]


def _resolve(metodo, inst, u, pool):
    kw = dict(KW)
    if metodo == "feixe":
        return beam.solve(inst, u, H, 1.0, 0, pool=pool, **kw).res
    if metodo == "grasp":
        return grasp.solve(inst, u, H, 1.0, 0, pool=pool, **kw).res
    if metodo == "alns":
        return alns.solve(inst, u, H, 1.0, 0, pool=pool, **kw).res
    if metodo == "gulosa":
        return greedy_regret(inst, u, H, pool=pool, **kw).res
    return PRH.solve_prh(inst, u, H, a_r_m=A_R, pool=pool, **kw)[1]


def _usadas(res) -> set:
    return {a.pos for seq in res.plan.routes.values() for a in seq}


METODOS = ["feixe", "grasp", "alns", "gulosa", "prh"]


@pytest.mark.parametrize("metodo", METODOS)
def test_o_pool_forcado_discrimina(corredor, unidade, metodo):
    """GUARDA: sem pool, o método escolhe FORA do pool.

    Se este teste falhar, os outros deste arquivo passaram a ser vazios."""
    livre = _usadas(_resolve(metodo, corredor, unidade, None))
    assert livre, f"{metodo} não atacou nada — cenário sem poder de teste"
    assert livre - set(POOL), (
        f"{metodo} escolheu dentro do pool sozinho: o teste de restrição "
        f"deixou de discriminar")


@pytest.mark.parametrize("metodo", METODOS)
def test_metodo_nao_ataca_fora_do_pool(corredor, unidade, metodo):
    """O contrato: dado um pool, nenhuma posição de fora pode ser atacada."""
    usadas = _usadas(_resolve(metodo, corredor, unidade, POOL))
    assert usadas, f"{metodo} não atacou nada estando o pool disponível"
    assert usadas <= set(POOL), (
        f"{metodo} atacou fora do pool: {sorted(usadas - set(POOL))}")


def test_candidatas_urgentes_e_subconjunto_e_respeita_o_teto(corredor):
    todas = set(candidatas(corredor, H, A_R))
    for k in (1, 2, 3):
        top = candidatas_urgentes(corredor, H, k, A_R)
        assert len(top) <= k
        assert set(top) <= todas, "top-N saiu do conjunto de candidatas"


def test_urgencia_ordena_pela_chegada_do_fogo(corredor):
    """No corredor o fogo chega em 0, 10, 20, 30 e 40 min: a ordem de urgência
    é a própria ordem das células.

    A posição 0 fica de FORA. Ela cobre a célula do foco, que já arde em t=0, e
    nenhuma guarnição chega antes disso — atacá-la não atrasa arco nenhum. É o
    filtro de alcançabilidade, e desligá-lo devolve a ordem crua.
    """
    assert candidatas_urgentes(corredor, H, 3, A_R) == [1, 2, 3]
    assert candidatas_urgentes(corredor, H, 3, A_R,
                               so_alcancaveis=False) == [0, 1, 2]


def test_alcancaveis_descarta_cobertura_ja_queimada(corredor):
    """O filtro que tornou a escada do MIP mensurável.

    Sem ele, ordenar por urgência crescente entrega ao modelo as posições mais
    próximas da ignição — as que a guarnição menos alcança. Medido em
    03/10/2026 no foco 50932: ZERO das 30 mais urgentes eram alcançáveis,
    embora 106 das 147 candidatas o fossem, e o MIP provava que o melhor plano
    é não atacar.
    """
    todas = candidatas(corredor, H, A_R)
    alc = alcancaveis(corredor, A_R, todas)
    assert 0 in todas, "a posição do foco tem de ser candidata"
    assert 0 not in alc, "a posição do foco não é alcançável a tempo"
    assert set(alc) <= set(todas)
    assert alc, "o filtro não pode esvaziar o conjunto no corredor"


def test_mip_consome_o_mesmo_conjunto(corredor, unidade):
    """O MIP tem de receber exatamente a regra pública de seleção, não uma
    própria — era a duplicação que permitia conjuntos diferentes.

    A regra passou a ser `candidatas_por_ganho` em 03/10/2026: ordenar por
    urgência entregava ao modelo posições inalcançáveis e capturava ZERO das
    que rendem (medido em quatro instâncias).
    """
    pytest.importorskip("pyscipopt")
    from wildfire.optimize.mip_ea import _subrede

    rec = replace(BARRIER_DIRECT, a_r_m=A_R)
    pos, _tempos = _subrede(corredor, unidade, H, 3, rec, **KW)
    assert list(pos) == candidatas_por_ganho(corredor, unidade, H, 3, A_R,
                                             **KW)


def test_selecao_do_mip_prefere_quem_rende(corredor, unidade):
    """O contrato que a urgência violava: posição com ganho tem de vir antes.

    No corredor a posição 0 cobre a célula do foco, que arde em t=0 e não
    admite ataque; ela não pode encabeçar a seleção.
    """
    g = ganho_isolado(corredor, unidade, H, candidatas(corredor, H, A_R), **KW)
    rende = {p for p, v in g.items() if v > 1e-9}
    assert rende, "no corredor algum ataque tem de render"
    escolhidas = candidatas_por_ganho(corredor, unidade, H, len(rende), A_R,
                                      **KW)
    assert set(escolhidas) == rende, (
        "a seleção deixou de fora posição que rende, ou trouxe uma que não")
