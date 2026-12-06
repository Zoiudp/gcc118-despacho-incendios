#!/usr/bin/env python3
"""
test_ea_res_net.py — T4b: posições de ataque sobre a rede de recursos G^r.

Em [EA] as posições de ataque são nós da MALHA VIÁRIA (lá, amostrada a 1000 m),
não células da grade de fogo: a guarnição só ataca de onde consegue chegar. Este
arquivo exercita essa semântica sobre uma instância SINTÉTICA de geometria
conhecida, em que cada resposta é verificável à mão.

Por que sintética: a base BC250 não está no disco desta máquina (bloqueio B1 do
plano), de modo que nenhuma instância real com malha viária pode ser construída
aqui. Sem a instância sintética, todo o caminho de G^r ficaria sem teste.

GEOMETRIA (metros a partir da origem, convertidos para graus)

    células de fogo (linha, espaçadas 1000 m em x):
        c0 ---- c1 ---- c2 ---- c3          y = 0
        0      1000    2000    3000

    posições de ataque (estrada paralela, 600 m ao norte):
        p0 ---- p1 ---- p2 ---- p3          y = +600
        0      1000    2000    3000

    mais uma posição de apoio, longe de tudo:
        p4  em (0, +5000), ligada a p2 — não cobre célula alguma

    O fogo entra por c0 e caminha para leste, 10 min por arco.
    A estrada liga p0-p1-p2-p3 e p2-p4, com `road_arc_min` por arco.

    p4 existe porque, neste problema, tudo está acoplado: para testar a
    restrição de SEGURANÇA é preciso uma rota que passe perto do fogo sem que
    o próprio destino o extinga. Um destino que não cobre nada é a única
    maneira de percorrer o caminho sem alterar a propagação.

    Com raio de ataque a^r = 700 m, p_k cobre apenas c_k (distância 600 m);
    c_{k±1} está a hypot(1000, 600) = 1166 m, fora do raio.

    python -m pytest tests/test_ea_res_net.py -v
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import (INF, Plan, Resource, Unit, evaluate,
                                    has_res_net, move_path, move_time)

M_LAT = EA.M_PER_LAT
M_LON = EA.M_PER_LON
STATION = 0


def _deg(x_m: float, y_m: float) -> tuple[float, float]:
    """metros → (lon, lat), com a origem em (0, 0)."""
    return (x_m / M_LON, y_m / M_LAT)


def make_instance(road_arc_min: float = 5.0) -> dict:
    cells = [_deg(1000.0 * k, 0.0) for k in range(4)]
    pos = [_deg(1000.0 * k, 600.0) for k in range(4)] + [_deg(0.0, 5000.0)]
    return {
        "n_nodes": 4,
        "lons": np.array([c[0] for c in cells]),
        "lats": np.array([c[1] for c in cells]),
        "fire_arcs": [(k, k + 1, 10.0) for k in range(3)],
        "foci": [0],
        "node_weight": np.ones(4),
        "stations": [STATION],
        # posto → posição: 1 min até p0, e daí pela estrada
        "travel_pos": {**{(STATION, k): 1.0 + k * road_arc_min
                          for k in range(4)},
                       (STATION, 4): 1.0 + road_arc_min},
        "travel": {(STATION, k): 1.0 for k in range(4)},
        "res_net": {
            "lons": np.array([p[0] for p in pos]),
            "lats": np.array([p[1] for p in pos]),
            "arcs": ([(k, k + 1, road_arc_min) for k in range(3)]
                     + [(2, 4, road_arc_min)]),
        },
        "params": {"hex_area_km2": 1.0,
                   "water_tank_l": 5000.0, "water_use_lpm": 80.0},
    }


def _unit(res: Resource) -> list[Unit]:
    return [Unit(idx=0, resource=res, station_id=STATION)]


DIRETO = Resource(name="d", attack="direct", g_r=3, n_r=0.0, d_r=2.0,
                  a_r_m=700.0, s_r_m=0.0, t_fr=INF)


# ── a instância sintética é o que se espera ───────────────────────────────────
def test_instancia_sintetica_tem_res_net():
    inst = make_instance()
    assert has_res_net(inst)
    assert EA.n_positions(inst) == 5
    lons, lats = EA.position_coords(inst)
    assert len(lons) == 5 and len(lats) == 5


def test_fogo_livre_avanca_10_min_por_celula():
    inst = make_instance()
    b0 = EA.free_arrival(inst)
    assert list(b0) == [0.0, 10.0, 20.0, 30.0]


# ── cobertura: a posição cobre a célula à sua frente, e só ela ────────────────
def test_raio_de_ataque_cobre_a_celula_em_frente():
    inst = make_instance()
    for k in range(4):
        assert list(EA.covered_cells(inst, k, 700.0)) == [k]


def test_raio_maior_alcanca_as_vizinhas():
    inst = make_instance()
    # hypot(1000, 600) = 1166 m
    assert list(EA.covered_cells(inst, 1, 1200.0)) == [0, 1, 2]


def test_posicao_pode_nao_cobrir_nada():
    """Ao contrário do modelo antigo (posição = célula), uma posição da estrada
    pode não cobrir célula alguma — atacar de lá é inútil, não ilegal."""
    inst = make_instance()
    assert len(EA.covered_cells(inst, 0, 100.0)) == 0
    assert len(EA.covered_cells(inst, 4, 700.0)) == 0   # p4, longe de tudo


# ── movimento: caminho mínimo sobre a estrada, não linha reta ────────────────
def test_deslocamento_usa_a_estrada():
    inst = make_instance(road_arc_min=5.0)
    assert move_time(inst, 0, 2, DIRETO) == pytest.approx(10.0)
    assert move_path(inst, 0, 2) == [0, 1, 2]


def test_estrada_lenta_e_pior_que_a_reta_e_o_modelo_respeita():
    """Se a estrada dá a volta, o tempo cresce — é justamente o que o modelo
    antigo (linha reta entre alvos) escondia."""
    rapido = make_instance(road_arc_min=5.0)
    lento = make_instance(road_arc_min=40.0)
    assert move_time(lento, 0, 2, DIRETO) > move_time(rapido, 0, 2, DIRETO)


def test_recurso_aereo_ignora_a_estrada():
    aereo = Resource(name="a", kind="air", g_r=3, n_r=0.0, d_r=2.0,
                     a_r_m=700.0, t_fr=INF, speed_mpm=1000.0)
    inst = make_instance(road_arc_min=40.0)
    assert move_time(inst, 0, 2, aereo) == pytest.approx(2.0)   # 2000 m


# ── a rota inteira, com tempos verificáveis à mão ────────────────────────────
def test_sequencia_de_ataques_tem_os_tempos_esperados():
    """p1: chega em 1+5=6; o fogo alcança c1 aos 10, e o ataque direto só
    termina depois disso — parte em max(6,10)+2 = 12. Daí 5 min de estrada até
    p2, chegando aos 17. É a acumulação de tempo ao longo da rota que define o
    ataque estendido."""
    inst = make_instance()
    plan = Plan.from_sequences(_unit(DIRETO), {0: [1, 2]})
    res = evaluate(inst, plan, 100.0, water_capacity=False)
    a1, a2 = plan.routes[0]
    assert a1.t_arrive == pytest.approx(6.0)
    assert a1.t_depart == pytest.approx(12.0)        # max(chegada, fogo) + d_r
    assert a2.t_arrive == pytest.approx(17.0)
    assert res.feasible, res.violations


def test_atacar_a_celula_de_ignicao_depois_da_ignicao_viola_a_janela():
    """Propriedade de [EA]: no ataque direto a unidade tem de chegar ANTES do
    fogo. A célula de ignição arde em t=0, logo p0 é inatacável — o modelo
    antigo, que só exigia chegada antes de b0, deixava isto passar."""
    inst = make_instance()
    plan = Plan.from_sequences(_unit(DIRETO), {0: [0]})
    res = evaluate(inst, plan, 100.0, water_capacity=False)
    assert not res.feasible
    assert any("depois do fogo" in v for v in res.violations)


def test_ataque_tardio_viola_a_janela_direta():
    """O fogo chega a c2 aos 20 min; com estrada de 40 min por arco, a unidade
    não alcança p2 a tempo."""
    inst = make_instance(road_arc_min=40.0)
    plan = Plan.from_sequences(_unit(DIRETO), {0: [2]})
    res = evaluate(inst, plan, 100.0, water_capacity=False)
    assert not res.feasible
    assert any("depois do fogo" in v for v in res.violations)


def test_barreira_na_estrada_contem_o_fogo():
    """Atacar de p1 cobre c1 e corta a propagação para c2 e c3."""
    inst = make_instance()
    plan = Plan.from_sequences(_unit(DIRETO), {0: [1]})
    res = evaluate(inst, plan, 100.0, attacked_burns=True, water_capacity=False)
    assert res.burned == {0, 1}          # c1 queima, mas não transmite
    assert res.feasible, res.violations


# ── segurança (restrição 14) ao longo do caminho percorrido ──────────────────
SEGURO = Resource(name="s", attack="direct", g_r=3, n_r=0.0, d_r=2.0,
                  a_r_m=700.0, s_r_m=700.0, t_fr=INF)


def test_seguranca_barra_caminho_por_no_ja_alcancado_pelo_fogo():
    """Rota p3 → p4 (apoio), com estrada lenta (40 min/arco). O caminho passa
    por p2 e p1, a 600 m de c2 e c1, que ardem aos 20 e 10 min; a unidade só
    passa por lá bem depois. Como p4 não cobre nada, o fogo permanece o que
    seria — e a restrição (14) morde."""
    inst = make_instance(road_arc_min=40.0)
    plan = Plan.from_sequences(_unit(SEGURO), {0: [3, 4]})
    res = evaluate(inst, plan, 500.0, check_windows=False,
                   water_capacity=False)
    assert any("segurança" in v for v in res.violations), res.violations


def test_sem_raio_de_seguranca_nao_ha_restricao():
    inst = make_instance(road_arc_min=40.0)
    plan = Plan.from_sequences(_unit(DIRETO), {0: [3, 4]})   # s_r_m = 0
    res = evaluate(inst, plan, 500.0, check_windows=False,
                   water_capacity=False)
    assert not any("segurança" in v for v in res.violations)


def test_ataque_indireto_libera_a_unidade_a_tempo_de_passar_em_seguranca():
    """A distinção direto/indireto de [EA] tem consequência operacional direta.

    No ataque DIRETO a unidade fica retida até o fogo chegar à cobertura e ser
    suprimido — quando enfim parte, a frente já passou pelos nós do caminho, e
    a travessia é insegura mesmo com estrada rápida. No INDIRETO ela constrói a
    barreira e se retira ANTES do fogo, de modo que atravessa p2 com folga.
    """
    inst = make_instance(road_arc_min=2.0)

    direto = Resource(name="d", attack="direct", g_r=3, n_r=0.0, d_r=2.0,
                      a_r_m=700.0, s_r_m=700.0, t_fr=INF)
    r_dir = evaluate(inst, Plan.from_sequences(_unit(direto), {0: [3, 4]}),
                     500.0, check_windows=False, water_capacity=False)
    assert any("segurança" in v for v in r_dir.violations), r_dir.violations

    indireto = Resource(name="i", attack="indirect", g_r=3, n_r=0.0, d_r=2.0,
                        a_r_m=700.0, s_r_m=700.0, t_fr=INF)
    r_ind = evaluate(inst, Plan.from_sequences(_unit(indireto), {0: [3, 4]}),
                     500.0, check_windows=False, water_capacity=False)
    assert not any("segurança" in v for v in r_ind.violations), r_ind.violations


# ── instâncias sem G^r continuam no regime antigo ────────────────────────────
def test_sem_res_net_a_posicao_volta_a_ser_a_celula():
    inst = make_instance()
    inst["res_net"] = None
    assert not has_res_net(inst)
    lons, _ = EA.position_coords(inst)
    assert len(lons) == 4                       # as 4 células
    assert list(EA.covered_cells(inst, 2, 0.0)) == [2]


# ── T6: o DispatchEnv no regime de G^r ───────────────────────────────────────
def _env_instance():
    """A instância sintética com o que o DispatchEnv exige a mais."""
    inst = make_instance(road_arc_min=2.0)
    inst["node_flame"] = np.zeros(4)
    inst["params"].update(water_tank_l=5000.0, water_use_lpm=80.0,
                          ea_attack_radius_m=700.0, ea_safety_radius_m=0.0)
    return inst


def test_env_usa_posicoes_de_via_e_so_as_que_cobrem_ameaca():
    from wildfire.learning.rl_env import DispatchEnv
    env = DispatchEnv(_env_instance(), n_resources=1, horizon=100.0,
                      engage_min=2.0)
    assert env.use_gr
    # p4 (apoio) não cobre célula alguma: não é alvo
    assert 4 not in env.cand
    # p0 cobre c0, que é o foco (arde em t=0) — está entre as candidatas, mas
    # nenhuma ação sobre ela é válida
    assert set(env.cand) <= {0, 1, 2, 3}
    for r, c in env.valid_actions():
        assert c != 0, "atacar a célula de ignição não pode ser ação válida"


def test_env_deslocamento_entre_posicoes_usa_a_estrada():
    from wildfire.learning.rl_env import DispatchEnv
    rapido = DispatchEnv(_env_instance(), n_resources=1, horizon=100.0,
                         engage_min=2.0)
    lento_inst = _env_instance()
    lento_inst["res_net"]["arcs"] = [(k, k + 1, 40.0) for k in range(3)] + \
                                    [(2, 4, 40.0)]
    lento = DispatchEnv(lento_inst, n_resources=1, horizon=100.0,
                        engage_min=2.0)
    rapido.crews[0]["pos"] = 1
    lento.crews[0]["pos"] = 1
    assert lento._travel_min(0, 3) > rapido._travel_min(0, 3)


def test_env_rollout_contem_o_fogo_pela_estrada():
    from wildfire.learning.rl_env import DispatchEnv
    from wildfire.heuristics.dpr_policies import CHOOSERS, rollout_chooser
    env = DispatchEnv(_env_instance(), n_resources=1, horizon=100.0,
                      engage_min=2.0)
    antes = env.area
    out = rollout_chooser(env, CHOOSERS["min_travel"])
    assert out["steps"] >= 1
    assert env.area <= antes


def test_politicas_informadas_funcionam_no_regime_de_gr():
    """T7: 'marginal' e os perfis pontuam o alvo pelo efeito REAL — no regime de
    G^r o alvo é posição, e quem traduz posição→células é o ambiente."""
    from wildfire.learning.rl_env import DispatchEnv
    from wildfire.heuristics.dpr_policies import (CHOOSERS, PROFILE_CHOOSERS,
                                                  rollout_chooser)
    base = None
    for nome, chooser in [("min_travel", CHOOSERS["min_travel"]),
                          ("marginal", CHOOSERS["marginal"]),
                          ("contencao", PROFILE_CHOOSERS["contencao"]),
                          ("protecao", PROFILE_CHOOSERS["protecao"])]:
        env = DispatchEnv(_env_instance(), n_resources=1, horizon=100.0,
                          engage_min=2.0)
        out = rollout_chooser(env, chooser)
        assert out["steps"] >= 1, nome
        assert 0.0 <= out["wsum"] <= 4.0, nome
        if base is None:
            base = out["wsum"]


def test_wburn_if_nao_altera_o_estado():
    """A consulta 'e se eu atacasse aqui?' não pode deixar resíduo no ambiente."""
    from wildfire.learning.rl_env import DispatchEnv
    env = DispatchEnv(_env_instance(), n_resources=1, horizon=100.0,
                      engage_min=2.0)
    antes_ctrl = set(env.controlled)
    antes_burn = set(env.burned)
    env.wburn_if(env.cand[0])
    assert env.controlled == antes_ctrl
    assert env.burned == antes_burn


# ── T6/T7: o caminho rápido do env concorda com o avaliador ──────────────────
def _rollout_plan(chooser, inst=None):
    from wildfire.learning.rl_env import DispatchEnv
    from wildfire.heuristics.dpr_policies import rollout_chooser
    env = DispatchEnv(inst or _env_instance(), n_resources=2, horizon=100.0,
                      engage_min=2.0)
    out = rollout_chooser(env, chooser)
    return env, out


def test_env_emite_plan_com_a_sequencia_de_ataques():
    from wildfire.heuristics.dpr_policies import CHOOSERS
    env, out = _rollout_plan(CHOOSERS["marginal"])
    plan = env.plan()
    assert len(plan.attacks) == len(env.controlled)
    assert {a.pos for a in plan.attacks} == env.controlled
    # a ordem dentro de cada rota é a ordem em que os ataques ocorreram
    for r, seq in plan.routes.items():
        assert [a.pos for a in seq] == env.crews[r]["seq"]


@pytest.mark.parametrize("nome", ["min_travel", "marginal"])
def test_plano_do_env_e_viavel_e_bate_com_o_avaliador(nome):
    """O env tem caminho próprio de recálculo do fogo, por desempenho. Este
    teste é o que impede os dois de divergirem: o plano que o env produz tem de
    ser VIÁVEL para o avaliador e ter o MESMO peso queimado."""
    from wildfire.heuristics.dpr_policies import CHOOSERS
    env, out = _rollout_plan(CHOOSERS[nome])
    plan = env.plan()
    if not plan.attacks:
        pytest.skip("episódio sem ações válidas")
    res = evaluate(env.inst, plan, env.horizon, attacked_burns=False,
                   water_capacity=False)
    assert res.feasible, res.violations
    assert res.Z1 == pytest.approx(out["wsum"]), (
        f"env e avaliador discordam: {out['wsum']} vs {res.Z1}")
    assert res.burned == env.burned


def test_env_recusa_travessia_insegura():
    """O ataque direto retém a unidade até a supressão terminar; quando ela
    enfim parte, a frente já passou pelos nós do caminho. O ambiente tem de
    recusar essa ação — antes ele a aceitava, e produzia planos que o avaliador
    rejeitava por (14)."""
    from wildfire.learning.rl_env import DispatchEnv
    inst = _env_instance()
    inst["params"]["ea_safety_radius_m"] = 700.0
    env = DispatchEnv(inst, n_resources=1, horizon=100.0, engage_min=2.0)
    env.step((0, 3))                      # ataca p3: parte só depois dos 30 min
    destinos = {c for _, c in env.valid_actions()}
    assert 1 not in destinos, "voltar a p1 passa por p2, já alcançado pelo fogo"


def test_env_recusa_alvo_fora_do_horizonte():
    """Alvo cujas células cobertas já não ardem tem prazo infinito; sem o
    limite do horizonte, a guarnição 'chegaria a tempo' em qualquer instante."""
    from wildfire.learning.rl_env import DispatchEnv
    inst = _env_instance()
    inst["travel_pos"][(STATION, 3)] = 5000.0      # longe demais
    env = DispatchEnv(inst, n_resources=1, horizon=100.0, engage_min=2.0)
    assert (0, 3) not in env.valid_actions()
