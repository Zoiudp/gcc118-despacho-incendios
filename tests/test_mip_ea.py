#!/usr/bin/env python3
"""
test_mip_ea.py — T15: o MIP de ataque estendido.

Sobre a instância sintética de geometria conhecida, em que a solução ótima é
deduzível à mão: o fogo entra por c0 e avança 10 min por célula; atacar de p1
cobre c1 e corta a propagação para c2 e c3.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_ea_res_net import make_instance
from wildfire.core.ea_model import INF, Plan, Resource, Unit, evaluate
from wildfire.heuristics.ea.construct import greedy_regret
from wildfire.optimize.mip_ea import HAS_SOLVER, solve_ea_mip

pytestmark = pytest.mark.skipif(not HAS_SOLVER, reason="sem solver MIP")

H = 100.0
STATION = 0
KW = dict(water_capacity=False)


def _units(n=1, g_r=3):
    r = Resource(name="d", attack="direct", g_r=g_r, n_r=0.0, d_r=2.0,
                 a_r_m=700.0, s_r_m=0.0, t_fr=INF)
    return [Unit(idx=i, resource=r, station_id=STATION) for i in range(n)]


def _inst():
    return make_instance(road_arc_min=2.0)


def test_mip_devolve_plano_viavel_pelo_avaliador_comum():
    """O MIP não pontua a si próprio: a solução volta como Plan e é reavaliada
    por `evaluate`, como a de qualquer método."""
    inst, units = _inst(), _units()
    out = solve_ea_mip(inst, units, H, max_pos=5, time_limit=30, **KW)
    assert out["res"].feasible, out["res"].violations
    assert isinstance(out["plan"], Plan)


def test_mip_encontra_a_contencao_obvia():
    """Atacar de p1 deixa arder só c0 e c1 (peso 2). Nenhuma solução faz
    melhor, então o ótimo tem de chegar lá."""
    inst, units = _inst(), _units()
    base = evaluate(inst, Plan(units, {}), H, **KW).Z1
    out = solve_ea_mip(inst, units, H, max_pos=5, time_limit=60, **KW)
    assert out["res"].Z1 < base
    assert out["res"].Z1 <= 2.0 + 1e-6


def test_mip_nao_e_pior_que_a_gulosa():
    """A referência de otimalidade não pode perder para a construtiva; se
    perder, o modelo está excluindo soluções que a heurística encontra."""
    inst, units = _inst(), _units()
    g = greedy_regret(inst, units, H, **KW)
    out = solve_ea_mip(inst, units, H, max_pos=5, time_limit=60, **KW)
    assert out["res"].Z1 <= g.Z1 + 1e-6


def test_mip_respeita_o_teto_de_ataques():
    inst = _inst()
    out = solve_ea_mip(inst, _units(g_r=1), H, max_pos=5, time_limit=60, **KW)
    assert all(len(s) <= 1 for s in out["plan"].routes.values())
    assert out["res"].feasible


def test_mip_reporta_limite_dual():
    inst, units = _inst(), _units()
    out = solve_ea_mip(inst, units, H, max_pos=5, time_limit=30, **KW)
    assert out["dual_bound"] is None or out["dual_bound"] <= out["res"].Z1 + 1e-6
    assert out["n_pos"] > 0
    assert out["solver"] in ("gurobi", "scip")


def test_cai_para_scip_quando_gurobi_falha(monkeypatch):
    """A licença restrita do Gurobi limita o TAMANHO do modelo e estoura já em
    instâncias pequenas de ataque estendido. A âncora de otimalidade não pode
    se perder por isso: tem de cair para o SCIP sozinha."""
    import wildfire.optimize.mip_ea as M
    if not M._HAS_SCIP:
        pytest.skip("sem SCIP para o fallback")

    def explode(*a, **k):
        raise RuntimeError("Model too large for size-limited license")

    monkeypatch.setattr(M, "_resolve_gurobi", explode)
    monkeypatch.setattr(M, "_HAS_GUROBI", True)
    inst, units = _inst(), _units()
    out = M.solve_ea_mip(inst, units, H, max_pos=5, time_limit=30,
                         solver="auto", **KW)
    assert out["solver"] == "scip"
    assert out["res"].feasible


def test_mip_respeita_a_seguranca():
    """O modelo tem de incluir a restrição (14). Sem ela resolve uma RELAXAÇÃO:
    devolve planos que o avaliador rejeita e, pior, chega a 'provar' otimalidade
    de solução inviável — medido em 3 de 5 instâncias reais."""
    inst = make_instance(road_arc_min=2.0)
    inst["params"]["ea_safety_radius_m"] = 700.0
    seguro = Resource(name="s", attack="direct", g_r=3, n_r=0.0, d_r=2.0,
                      a_r_m=700.0, s_r_m=700.0, t_fr=INF)
    units = [Unit(idx=0, resource=seguro, station_id=STATION)]
    out = solve_ea_mip(inst, units, H, max_pos=6, time_limit=60, **KW)
    assert out["res"].feasible, (
        f"MIP devolveu plano inviável: {out['res'].violations}")
