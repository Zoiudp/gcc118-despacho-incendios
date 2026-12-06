#!/usr/bin/env python3
"""
test_prh.py — T8: a PRH adaptada ao múltiplo ataque.

Usa a mesma instância sintética de test_ea_res_net (geometria conhecida), em que
a resposta certa é verificável à mão.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_ea_res_net import make_instance
from wildfire.core.ea_model import INF, Plan, Resource, Unit, evaluate
from wildfire.heuristics.prh import solve_prh

STATION = 0
H = 100.0


def _units(g_r: int, n: int = 1, d_r: float = 2.0) -> list[Unit]:
    res = Resource(name="d", attack="direct", g_r=g_r, n_r=0.0, d_r=d_r,
                   a_r_m=700.0, s_r_m=0.0, t_fr=INF)
    return [Unit(idx=i, resource=res, station_id=STATION) for i in range(n)]


def test_prh_contem_o_fogo_e_devolve_plano_viavel():
    inst = make_instance()
    plan, res = solve_prh(inst, _units(g_r=3), horizon=H, a_r_m=700.0)
    assert plan.attacks, "a PRH não atacou nada"
    assert res.feasible, res.violations
    vazio = evaluate(inst, Plan(_units(g_r=3), {}), H)
    assert res.Z1 < vazio.Z1, "a PRH não melhorou a linha-de-base"


def test_prh_respeita_o_teto_de_ataques():
    inst = make_instance()
    for g in (1, 2, 3):
        plan, res = solve_prh(inst, _units(g_r=g), horizon=H, a_r_m=700.0)
        for u, seq in plan.routes.items():
            assert len(seq) <= g
        assert res.feasible, res.violations


def test_ataque_inicial_e_caso_particular_g_igual_1():
    """Com g^r = 1 a PRH resolve o ataque inicial: uma posição por unidade."""
    inst = make_instance()
    plan, res = solve_prh(inst, _units(g_r=1, n=2), horizon=H, a_r_m=700.0)
    assert all(len(seq) == 1 for seq in plan.routes.values())
    assert res.feasible


def test_multiplo_ataque_nao_e_pior_que_o_inicial():
    """Aumentar g^r só amplia o espaço de soluções: o peso queimado não pode
    subir. Se subir, a etapa de roteamento está descartando soluções."""
    inst = make_instance()
    _, r1 = solve_prh(inst, _units(g_r=1), horizon=H, a_r_m=700.0)
    _, r3 = solve_prh(inst, _units(g_r=3), horizon=H, a_r_m=700.0)
    assert r3.Z1 <= r1.Z1 + 1e-9


def test_prh_sem_candidata_devolve_plano_vazio():
    """Sem posição que cubra célula ameaçada, não há o que atacar."""
    inst = make_instance()
    plan, res = solve_prh(inst, _units(g_r=3), horizon=H, a_r_m=1.0)
    assert not plan.attacks
    assert res.feasible
