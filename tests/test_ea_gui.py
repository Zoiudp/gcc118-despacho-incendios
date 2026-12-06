#!/usr/bin/env python3
"""
Ponte simulador <-> ataque estendido (`databridge/ea_gui.py`).

O que se testa aqui é a TRADUÇÃO, não os métodos: que as pernas entregues à
animação tenham o formato que ela consome, que os instantes casem com os do
avaliador e que o mapeamento de volta para a grade cheia use `node_global`.

O risco concreto que motiva estes testes: a GUI mantinha relógio próprio (o
`_dispatch_multi` planejava contra o fogo livre e depois recomputava barreiras).
Se a ponte deixar a animação divergir do avaliador, volta-se ao problema que
este projeto já teve -- números certos e figura errada, ou o inverso.
"""
from __future__ import annotations

import numpy as np
import pytest

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import Plan, Unit, evaluate
from wildfire.databridge import ea_gui


# ── o catálogo de métodos ────────────────────────────────────────────────────
def test_prh_encabeca_o_seletor():
    """A PRH é a referência da literatura: tem de ser a primeira e o padrão."""
    nomes = list(ea_gui.METODOS_GUI)
    assert nomes[0] == "PRH (referência)"


def test_todo_metodo_do_seletor_tem_resolvedor():
    for nome, chave in ea_gui.METODOS_GUI.items():
        assert callable(ea_gui._resolvedor(chave)), nome


def test_metodo_desconhecido_falha_alto():
    with pytest.raises(ValueError):
        ea_gui._resolvedor("nao_existe")


def test_seletor_nao_oferece_o_despacho_legado():
    """O despacho antigo (`_dispatch_multi`) tem semântica diferente de [EA] --
    sem g^r, sem posições em G^r, sem janelas. Não pode aparecer como se fosse
    comparável com os demais."""
    juntos = " ".join(ea_gui.METODOS_GUI).lower()
    assert "legado" not in juntos and "dispatch_multi" not in juntos


# ── repartição dos tempos ao longo do traçado ────────────────────────────────
def test_tempos_terminam_na_chegada_do_avaliador():
    """O ponto central: a geometria é das estradas, o RELÓGIO é do avaliador."""
    coords = [(0.0, 0.0), (0.0, 1.0), (0.0, 3.0)]
    t = ea_gui._tempos_ao_longo(coords, inicio=10.0, total=30.0)
    assert t[0] == pytest.approx(10.0)
    assert t[-1] == pytest.approx(40.0)


def test_tempos_proporcionais_ao_comprimento():
    coords = [(0.0, 0.0), (0.0, 1.0), (0.0, 3.0)]   # 1/3 e 2/3 do caminho
    t = ea_gui._tempos_ao_longo(coords, inicio=0.0, total=30.0)
    assert t[1] == pytest.approx(10.0, abs=0.5)


def test_tempos_monotonos():
    coords = [(0.0, 0.0), (0.5, 0.2), (1.0, 0.1), (1.4, 0.9)]
    t = ea_gui._tempos_ao_longo(coords, inicio=5.0, total=20.0)
    assert all(b >= a for a, b in zip(t, t[1:]))


def test_tempos_com_ponto_unico():
    assert ea_gui._tempos_ao_longo([(0.0, 0.0)], 7.0, 30.0) == [7.0]


def test_tempos_com_polilinha_degenerada():
    """Pontos coincidentes: não pode dividir por zero nem quebrar a monotonia."""
    coords = [(1.0, 1.0)] * 4
    t = ea_gui._tempos_ao_longo(coords, inicio=2.0, total=12.0)
    assert t[0] == pytest.approx(2.0) and t[-1] == pytest.approx(14.0)
    assert all(b >= a for a, b in zip(t, t[1:]))


# ── pernas, sobre uma instância sintética ────────────────────────────────────
class _AppFalso:
    """O mínimo de que `pernas` precisa do simulador: árvore de hexágonos,
    combustíveis e o roteador viário (aqui ausente, para exercitar o desvio)."""

    def __init__(self, n):
        self._fuel_ids = np.ones(n, dtype=int)

        class _T:
            def query(self, pt):
                return 0.0, 0
        self._hex_tree = _T()

    def _road_network_path(self, *a):
        return None                      # sem malha: cai na reta posto->alvo


@pytest.fixture
def cenario():
    """Instância pequena de duas células e duas posições, com rota de 2 ataques."""
    from wildfire.core.ea_model import BARRIER_DIRECT
    from dataclasses import replace
    inst = {
        "n_nodes": 2,
        "node_global": [10, 11],
        "lons": np.array([-44.0, -44.02]),
        "lats": np.array([-19.0, -19.02]),
        "fire_arcs": [(0, 1, 60.0)],
        "foci": [0],
        "node_weight": np.array([1.0, 1.0]),
        "protected": np.array([False, False]),
        "stations": [0, 1, 2],
        "res_net": {"lons": [-44.0, -44.02], "lats": [-19.0, -19.02],
                    "arcs": [(0, 1, 500.0), (1, 0, 500.0)]},
        # posto -> posição [min]; sem isto o avaliador não sabe chegar
        "travel_pos": {(e, q): 20.0 + 5.0 * q
                       for e in (0, 1, 2) for q in (0, 1)},
        "params": {"m_per_lat": 111320.0, "m_per_lon": 105000.0,
                   "hex_area_km2": 3.5, "speed_offroad_mpm": 500.0,
                   "ea_attack_radius_m": 1000.0, "ea_safety_radius_m": 500.0},
        "sizes": {"N_f": 2, "A_f": 1, "N_r": 2, "A_r": 2},
    }
    rec = replace(BARRIER_DIRECT, g_r=3)
    units = [Unit(idx=0, resource=rec, station_id=0)]
    return inst, units


def test_pernas_uma_por_ataque(cenario):
    """Uma perna por ATAQUE, não por unidade -- é assim que a animação já
    representa o reaproveitamento, e é o que casa com o múltiplo ataque."""
    inst, units = cenario
    plan = Plan.from_sequences(units, {0: [0, 1]})
    res = evaluate(inst, plan, 360.0, water_capacity=False)
    legs = ea_gui.pernas(_AppFalso(2), inst, res, units, ign_idx=10,
                         cores=["#111111"])
    assert len(legs) == res.n_attacks


def test_pernas_tem_as_chaves_que_a_animacao_consome(cenario):
    """`_unit_state` e `_render_frame` leem estas chaves; faltar uma quebra a
    animação só na hora de rodar, que é o pior momento para descobrir."""
    inst, units = cenario
    plan = Plan.from_sequences(units, {0: [0, 1]})
    res = evaluate(inst, plan, 360.0, water_capacity=False)
    legs = ea_gui.pernas(_AppFalso(2), inst, res, units, 10, ["#111111"])
    exigidas = {"station_idx", "station", "color", "role", "path_geo",
                "path_times", "approach_geo", "approach_times", "contain_idx",
                "work_pt", "v_line", "travel_min", "work_min", "start_time",
                "service", "arrival", "end_time", "T_contain", "ign_idx",
                "road_names", "seg_names"}
    for leg in legs:
        assert exigidas <= set(leg), exigidas - set(leg)


def test_pernas_respeitam_os_instantes_do_avaliador(cenario):
    inst, units = cenario
    plan = Plan.from_sequences(units, {0: [0, 1]})
    res = evaluate(inst, plan, 360.0, water_capacity=False)
    legs = ea_gui.pernas(_AppFalso(2), inst, res, units, 10, ["#111111"])
    ataques = [a for seq in res.plan.routes.values() for a in seq]
    for leg, atq in zip(legs, ataques):
        assert leg["arrival"] == pytest.approx(atq.t_arrive)
        assert leg["end_time"] == pytest.approx(atq.t_depart)
        # os tempos do traçado são RELATIVOS ao start_time -- é assim que
        # `_unit_state` os consome (`_pos_on_route(ag, at, t - start)`). O que
        # tem de fechar é a soma: partida + percurso = chegada do avaliador.
        assert leg["path_times"][0] == pytest.approx(0.0)
        assert leg["path_times"][-1] == pytest.approx(leg["travel_min"])
        assert leg["start_time"] + leg["path_times"][-1] == pytest.approx(
            atq.t_arrive)


def test_pernas_encadeiam_no_tempo(cenario):
    """A perna seguinte parte de quando a anterior terminou -- sem isto o
    múltiplo ataque sairia de graça, que foi um bug real deste projeto."""
    inst, units = cenario
    plan = Plan.from_sequences(units, {0: [0, 1]})
    res = evaluate(inst, plan, 360.0, water_capacity=False)
    legs = ea_gui.pernas(_AppFalso(2), inst, res, units, 10, ["#111111"])
    if len(legs) > 1:
        for a, b in zip(legs, legs[1:]):
            assert b["start_time"] >= a["end_time"] - 1e-9


def test_primeira_perna_parte_apos_a_preparacao(cenario):
    inst, units = cenario
    plan = Plan.from_sequences(units, {0: [0]})
    res = evaluate(inst, plan, 360.0, water_capacity=False)
    legs = ea_gui.pernas(_AppFalso(2), inst, res, units, 10, ["#111111"])
    assert legs[0]["start_time"] == pytest.approx(units[0].resource.n_r)


def test_plano_vazio_nao_gera_pernas(cenario):
    """'sem intervenção' e métodos que não acham ataque têm de sair limpos --
    a GUI precisa sobreviver a uma lista vazia."""
    inst, units = cenario
    res = evaluate(inst, Plan(units, {}), 360.0, water_capacity=False)
    assert ea_gui.pernas(_AppFalso(2), inst, res, units, 10, ["#1"]) == []


# ── diagnóstico de alcance ───────────────────────────────────────────────────
def test_diagnostico_detecta_falta_de_alcance(cenario):
    """Sem posição que cubra célula ameaçada, o plano sai vazio. A GUI tem de
    poder DIZER isso em vez de só não desenhar nada."""
    inst, _ = cenario
    # afasta as posições das células: na fixture elas coincidem, e distância
    # zero cobriria mesmo com raio zero
    inst["res_net"]["lons"] = [-40.0, -40.02]
    inst["params"]["ea_attack_radius_m"] = 1000.0
    inst.pop("_cover_cache", None)
    d = ea_gui.diagnostico_cobertura(inst, 360.0)
    assert d["degenerado"]
    assert d["n_alcancaveis"] == 0
    assert d["cobertura_max"] == 0


def test_diagnostico_nao_marca_instancia_saudavel(cenario):
    """Regressão do falso positivo: a primeira versão comparava ÁREAS e marcava
    a grade de 2 km como degenerada, embora ali os métodos cortem 83% do peso.
    O rótulo '~2 km' é o circunraio — a célula tem 10,4 km², não 3,5."""
    inst, _ = cenario
    inst["params"]["ea_attack_radius_m"] = 1000.0
    inst["params"]["hex_area_km2"] = 10.4        # célula de 2 km, razão 3,3
    inst.pop("_cover_cache", None)
    d = ea_gui.diagnostico_cobertura(inst, 360.0)
    assert d["razao"] > 3.0, "o cenário precisa ter razão alta p/ valer o teste"
    assert not d["degenerado"], "razão de áreas não pode decidir sozinha"


def test_diagnostico_conta_alcancaveis_dentro_das_ameacadas(cenario):
    inst, _ = cenario
    d = ea_gui.diagnostico_cobertura(inst, 360.0)
    assert d["n_alcancaveis"] <= d["n_ameacadas"]
    assert d["n_candidatas"] <= d["n_posicoes"]
