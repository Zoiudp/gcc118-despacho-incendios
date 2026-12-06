#!/usr/bin/env python3
"""Tempo de RESPOSTA — instante em que a primeira guarnição chega ao seu
primeiro alvo.

Não confundir com o tempo de DECISÃO, que é quanto o solver leva para produzir
o plano (`t_metodo_s` nas campanhas). São grandezas de unidades diferentes:
minuto de incêndio contra segundo de CPU. O pré-projeto testa a hipótese sobre
o tempo de DECISÃO ("o tempo de decisão permanece estável entre as diferentes
priorizações"); o de resposta é o que interessa operacionalmente.
"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import BARRIER_DIRECT, Plan, Unit, evaluate
from tests.test_auditoria_ea import corredor  # noqa: F401  (fixture do pytest)

KW = dict(water_capacity=False, check_windows=False, check_safety=False)


def _unidade(rec=BARRIER_DIRECT, g_r=3, station=0, idx=0):
    return Unit(idx=idx, resource=replace(rec, g_r=g_r), station_id=station)


def test_plano_vazio_nao_responde(corredor):
    """Sem ataque não há resposta: infinito, nunca zero.

    Zero leria como 'respondeu instantaneamente', que é o oposto do que
    aconteceu — e entraria numa média puxando-a para baixo."""
    r = evaluate(corredor, Plan([_unidade()], {}), 10_000.0, **KW)
    assert math.isinf(r.t_primeiro_ataque)


def test_responde_no_PRIMEIRO_ataque(corredor):
    """Com dois ataques encadeados, a resposta é a chegada do primeiro."""
    u = _unidade()
    r = evaluate(corredor, Plan.from_sequences([u], {0: [1, 3]}), 10_000.0, **KW)
    a1, a2 = r.plan.routes[0]
    assert a1.t_arrive < a2.t_arrive, "premissa do teste: a 2ª perna é depois"
    assert r.t_primeiro_ataque == pytest.approx(a1.t_arrive)


def test_nunca_antes_do_preparo(corredor):
    """A resposta não pode preceder n^r + viagem — restrições (12) e (13)."""
    u = _unidade(replace(BARRIER_DIRECT, n_r=25.0))
    r = evaluate(corredor, Plan.from_sequences([u], {0: [1]}), 10_000.0, **KW)
    assert r.t_primeiro_ataque == pytest.approx(25.0 + 5.0)


def test_com_duas_unidades_vale_a_mais_rapida(corredor):
    """Tempo de resposta é do INCÊNDIO, não de cada guarnição: quem chegar
    primeiro define o instante em que alguém passou a agir sobre o fogo."""
    lento = _unidade(replace(BARRIER_DIRECT, n_r=60.0), idx=0)
    rapido = _unidade(replace(BARRIER_DIRECT, n_r=5.0), idx=1)
    plan = Plan.from_sequences([lento, rapido], {0: [1], 1: [3]})
    r = evaluate(corredor, plan, 10_000.0, **KW)
    chegadas = [a.t_arrive for seq in r.plan.routes.values() for a in seq]
    assert r.t_primeiro_ataque == pytest.approx(min(chegadas))
    assert r.t_primeiro_ataque == pytest.approx(5.0 + 5.0)
