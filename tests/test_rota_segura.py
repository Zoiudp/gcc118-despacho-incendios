#!/usr/bin/env python3
"""
test_rota_segura.py — desvio seguro em G^r (`rota_segura`, `chegada_segura`).

Em [EA] a rota é decisão, restrições (6)-(8), e a (17) proíbe pisar nó que o
fogo tornou inseguro: o modelo pode DESVIAR. O avaliador fixava o caminho
mínimo e rejeitava a perna. Com `rota_segura=True` ele procura o desvio antes
de rejeitar.

GEOMETRIA — a de test_ea_res_net, mais um contorno

        c0 ---- c1 ---- c2 ---- c3          fogo, 10 min por arco
        p0 ---- p1 ---- p2 ---- p3          estrada a 600 m do fogo
                         |       |
                        p4 ---- p5          p4 e p5 a 5000 m, longe de tudo

    De p3 a p4 há dois caminhos:
        curto     p3 - p2 - p4      passa por p2, a 600 m de c2 (arde aos 20)
        contorno  p3 - p5 - p4      nunca chega perto do fogo

    Com estrada lenta, quem sai de p3 chega a p2 muito depois dos 20 min: o
    caminho curto é inseguro, o contorno não.

    python -m pytest tests/test_rota_segura.py -v
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_ea_res_net import SEGURO, _deg, _unit, make_instance

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import INF, Plan, Resource, evaluate

ARCO = 40.0          # min por arco da estrada junto ao fogo
CONTORNO = 60.0      # min por arco do contorno
KW = dict(check_windows=False, water_capacity=False)


def com_contorno() -> dict:
    inst = make_instance(road_arc_min=ARCO)
    lon, lat = _deg(3000.0, 5000.0)                       # p5
    rn = inst["res_net"]
    rn["lons"] = np.append(rn["lons"], lon)
    rn["lats"] = np.append(rn["lats"], lat)
    rn["arcs"] = rn["arcs"] + [(3, 5, CONTORNO), (5, 4, CONTORNO)]
    return inst


def _plano():
    return Plan.from_sequences(_unit(SEGURO), {0: [3, 4]})


# ── a chave desligada é o comportamento de sempre ────────────────────────────
def test_padrao_e_desligado():
    """Ligar muda o avaliador, e todo número já medido sai dele."""
    assert inspect.signature(evaluate).parameters["rota_segura"].default is False


def test_sem_a_chave_o_contorno_e_ignorado():
    """O contorno existe, mas a rota fixa não olha para ele."""
    res = evaluate(com_contorno(), _plano(), 500.0, **KW)
    assert any("segurança" in v for v in res.violations), res.violations


# ── com a chave, o desvio é achado e cobrado ─────────────────────────────────
def test_com_a_chave_a_unidade_contorna():
    plan = _plano()
    res = evaluate(com_contorno(), plan, 500.0, rota_segura=True, **KW)
    assert not any("segurança" in v for v in res.violations), res.violations
    atq = plan.routes[0][1]
    assert atq.caminho == [3, 5, 4]
    # contorno 2 x 60 contra curto 2 x 40
    assert atq.desvio_min == pytest.approx(2 * CONTORNO - 2 * ARCO)


def test_o_desvio_atrasa_a_chegada_e_entra_em_z4():
    """Desvio não é de graça: a chegada atrasa e a rota fica mais longa."""
    livre = _plano()
    r_livre = evaluate(com_contorno(), livre, 500.0, check_safety=False, **KW)
    seg = _plano()
    r_seg = evaluate(com_contorno(), seg, 500.0, rota_segura=True, **KW)
    extra = 2 * CONTORNO - 2 * ARCO
    assert seg.routes[0][1].t_arrive == pytest.approx(
        livre.routes[0][1].t_arrive + extra)
    assert r_seg.Z4 == pytest.approx(r_livre.Z4 + extra)


def test_sem_contorno_a_chave_nao_inventa_caminho():
    """Onde não há caminho seguro, a rejeição continua — e está certa."""
    inst = make_instance(road_arc_min=ARCO)               # sem p5
    res = evaluate(inst, _plano(), 500.0, rota_segura=True, **KW)
    assert any("segurança" in v for v in res.violations), res.violations


def test_contorno_tambem_inseguro_nao_serve():
    """Se o fogo também alcança o contorno a tempo, não há desvio."""
    inst = com_contorno()
    # p5 passa a ficar a 300 m de c3, que arde aos 30 min
    lon, lat = _deg(3000.0, 300.0)
    inst["res_net"]["lons"][5] = lon
    inst["res_net"]["lats"][5] = lat
    res = evaluate(inst, _plano(), 500.0, rota_segura=True, **KW)
    assert any("segurança" in v for v in res.violations), res.violations


# ── onde o caminho mínimo já é seguro, a chave não muda nada ─────────────────
def test_caminho_minimo_seguro_fica_identico():
    """Indireto com estrada rápida atravessa p2 com folga (ver
    test_ea_res_net): com ou sem a chave, o resultado é o mesmo, bit a bit."""
    ind = Resource(name="i", attack="indirect", g_r=3, n_r=0.0, d_r=2.0,
                   a_r_m=700.0, s_r_m=700.0, t_fr=INF)
    saidas = []
    for chave in (False, True):
        inst = make_instance(road_arc_min=2.0)
        plan = Plan.from_sequences(_unit(ind), {0: [3, 4]})
        res = evaluate(inst, plan, 500.0, rota_segura=chave, **KW)
        saidas.append((res.objectives, res.feasible,
                       [(a.t_arrive, a.t_depart, a.desvio_min, a.caminho)
                        for a in plan.routes[0]]))
    assert saidas[0] == saidas[1]
    assert saidas[1][2][1][2] == 0.0 and saidas[1][2][1][3] is None


def test_reavaliar_o_mesmo_plano_nao_herda_o_desvio():
    """O Attack é reutilizado entre avaliações: o desvio de uma não pode vazar
    para a seguinte."""
    plan = _plano()
    evaluate(com_contorno(), plan, 500.0, rota_segura=True, **KW)
    assert plan.routes[0][1].desvio_min > 0
    evaluate(com_contorno(), plan, 500.0, check_safety=False, **KW)
    assert plan.routes[0][1].desvio_min == 0.0
    assert plan.routes[0][1].caminho is None


# ── a função, diretamente ────────────────────────────────────────────────────
def test_chegada_segura_coincide_com_o_minimo_quando_ele_e_seguro():
    inst = com_contorno()
    tf = np.full(4, INF)                                  # sem fogo nenhum
    t, cam = EA.chegada_segura(inst, SEGURO, 3, 4, 100.0, tf)
    assert t == pytest.approx(100.0 + EA.move_time(inst, 3, 4, SEGURO))
    assert cam == EA.move_path(inst, 3, 4)


def test_chegada_segura_respeita_o_prazo_no_limite():
    """Pisar o nó exatamente no instante em que o fogo chega ainda vale — é a
    mesma tolerância de `_safety_violations`."""
    inst = com_contorno()
    tf = np.array([INF, INF, 100.0 + ARCO, INF])          # c2 arde na chegada a p2
    t, cam = EA.chegada_segura(inst, SEGURO, 3, 4, 100.0, tf)
    assert cam == [3, 2, 4]
    tf[2] -= 0.01                                          # um instante antes
    t, cam = EA.chegada_segura(inst, SEGURO, 3, 4, 100.0, tf)
    assert cam == [3, 5, 4]


def test_chegada_segura_sem_caminho_devolve_inf():
    inst = make_instance(road_arc_min=ARCO)
    tf = EA.free_arrival(inst)
    t, cam = EA.chegada_segura(inst, SEGURO, 3, 4, 500.0, tf)
    assert t == INF and cam == []
