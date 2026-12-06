#!/usr/bin/env python3
"""
PRH fiel (`wildfire/heuristics/prh_psp.py`): o tempo posto -> posição.

Até 30/11/2026 o PSP e a atribuição mediam a viagem com
`EA.move_time(inst, station_id, p)`, que trata o número do posto como uma
posição de G^r. Os testes abaixo usam um corredor sintético em que a tabela
`travel_pos` (a que o avaliador usa) e a malha viária discordam, de modo que
o código antigo e o novo dão respostas diferentes, conferíveis à mão.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import EA_DIRECT, Unit
from wildfire.heuristics import prh_psp


@pytest.fixture
def corredor():
    """5 posições em fila na malha (arcos de 300 min); postos 0, 1 e 7.

    A tabela posto -> posição contradiz a malha de propósito:
      - posto 0 está a 5 min da posição 3 pela tabela; pela malha, o nó 0
        está a 900 min dela;
      - posto 1 está a 50 min pela tabela; pela malha, o nó 1 está a 600;
      - posto 7 não existe como nó (a malha tem 5): pela tabela, 20 min.
    """
    n = 5
    lons = np.array([-44.0 - 0.05 * i for i in range(n)])
    lats = np.full(n, -19.0)
    travel = {}
    for k in range(n):
        travel[(0, k)] = 5.0 if k == 3 else 100.0
        travel[(1, k)] = 50.0 if k == 3 else 100.0
        travel[(7, k)] = 20.0
    return {
        "n_nodes": n,
        "node_global": list(range(n)),
        "lons": lons, "lats": lats,
        "fire_arcs": [(i, i + 1, 10.0) for i in range(n - 1)],
        "foci": [0],
        "node_weight": np.ones(n),
        "protected": np.zeros(n, dtype=bool),
        "stations": [0, 1, 7],
        "res_net": {"lons": lons.copy(), "lats": lats.copy(),
                    "arcs": [(i, i + 1, 300.0) for i in range(n - 1)]
                            + [(i + 1, i, 300.0) for i in range(n - 1)]},
        "travel_pos": travel,
        "params": {"m_per_lat": 111320.0, "m_per_lon": 105000.0,
                   "hex_area_km2": 10.0, "speed_offroad_mpm": 500.0,
                   "ea_attack_radius_m": 100.0, "ea_safety_radius_m": 100.0},
        "sizes": {"N_f": n, "A_f": n - 1, "N_r": n, "A_r": 2 * (n - 1)},
    }


def _u(idx, station, g_r=3):
    return Unit(idx=idx, resource=replace(EA_DIRECT, g_r=g_r), station_id=station)


def test_posto_com_numero_maior_que_a_malha_nao_quebra(corredor):
    """Posto 7 numa malha de 5 nós: o código antigo dava IndexError."""
    u = _u(0, 7)
    assert prh_psp._viagem_do_posto(corredor, u, 3) == 20.0
    assert prh_psp._atribui(corredor, [u], [3], 360.0) == {0: [3]}


def test_atribuicao_usa_a_tabela_do_avaliador_e_nao_a_malha(corredor):
    """Pela tabela, o posto 0 chega primeiro (5 contra 50 min); pela malha a
    partir do nó com o número do posto, chegaria o posto 1 (600 contra 900).
    A unidade escolhida tem de ser a do posto 0."""
    units = [_u(0, 0), _u(1, 1)]
    assert prh_psp._atribui(corredor, units, [3], 360.0) == {0: [3]}
    # e o valor é o mesmo que o avaliador cobra na primeira perna
    assert prh_psp._viagem_do_posto(corredor, units[0], 3) == \
        EA._first_leg_min(corredor, units[0], 3)


def test_cota_h_do_psp_e_preparo_mais_tabela(corredor):
    """h_k = min sobre as unidades de n^r + viagem do posto (conta à mão)."""
    units = [_u(0, 0), _u(1, 1), _u(2, 7)]
    n_r = EA_DIRECT.n_r
    assert prh_psp._h_chegada(corredor, units, 3) == pytest.approx(n_r + 5.0)
    assert prh_psp._h_chegada(corredor, units, 2) == pytest.approx(n_r + 20.0)
