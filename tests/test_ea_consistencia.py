#!/usr/bin/env python3
"""
test_ea_consistencia.py — T3 do plano (docs/PLANO_ATAQUE_ESTENDIDO.md).

Verifica que o avaliador único de `wildfire.core.ea_model` (T2) é consistente
com o código já validado do projeto, antes de qualquer método novo passar a
depender dele:

  1. constantes geométricas não divergiram do simulador;
  2. com burn_rule="legacy", `evaluate` reproduz CÉLULA A CÉLULA o conjunto
     queimado de `dpr_benchmark._burned_with_control`, nas instâncias já
     gravadas — é o que permite afirmar que a diferença nos resultados
     regenerados vem da mudança de modelo, e não de um defeito;
  2b. a regra temporal de [EA] queima MENOS que a legada, porque a barreira
     desvia o fogo por caminhos mais longos que podem exceder o horizonte;
  3. g_r = 1 recupera o ataque inicial (teto respeitado e violado);
  4. um plano que viola a janela de ataque é rejeitado;
  5. Plan sobrevive a um ciclo de serialização.

Executa sobre as instâncias de data/rl_data/val (não baixa nada da rede).

    python -m pytest tests/test_ea_consistencia.py -v
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import (INF, Attack, Plan, Resource, Unit,
                                    BARRIER_DIRECT, evaluate, free_arrival,
                                    make_units)
from wildfire.databridge.dpr_benchmark import _burned_with_control
from wildfire.learning.rl_instances import load_instance
from wildfire.paths import RL_DATA

HORIZON = 180.0


def _instances(limit: int = 12):
    d = RL_DATA / "val"
    paths = sorted(d.glob("val_*.npz"))[:limit]
    if not paths:
        pytest.skip(f"sem instâncias gravadas em {d}")
    return [load_instance(p)[0] for p in paths]


@pytest.fixture(scope="module")
def instances():
    return _instances()


# ── 1. constantes ─────────────────────────────────────────────────────────────
def test_constantes_geometricas_nao_divergiram():
    """ea_model duplica as constantes do simulador para poder ser importado
    sem a cadeia geoespacial; este teste é o que impede a divergência."""
    import wildfire.core.simulador_hexagonal as S
    assert EA.M_PER_LAT == pytest.approx(S.m_per_lat)
    assert EA.M_PER_LON == pytest.approx(S.m_per_lon)
    assert EA.SPEED_OFFROAD_MPM == pytest.approx(S.SPEED_OFFROAD_BASE)


# ── 2. equivalência com o núcleo legado ───────────────────────────────────────
def _legacy_burned(inst, controlled, horizon=HORIZON):
    b0 = free_arrival(inst)
    return _burned_with_control(inst["n_nodes"], inst["fire_arcs"],
                                inst["foci"], horizon, set(controlled), b0)


def _plan_barreira(inst, controlled):
    """Um plano que ataca exatamente `controlled`, com tantas unidades quantas
    forem necessárias e g_r frouxo — o objeto do teste é o conjunto queimado,
    não a viabilidade temporal."""
    res = Resource(name="barreira", g_r=max(len(controlled), 1), n_r=0.0,
                   d_r=15.0, a_r_m=0.0, t_fr=INF)
    units = [Unit(idx=0, resource=res, station_id=inst["stations"][0])]
    return Plan.from_sequences(units, {0: list(controlled)})


@pytest.mark.parametrize("n_ctrl", [1, 3, 6])
def test_evaluate_reproduz_burned_with_control(instances, n_ctrl):
    rng = np.random.default_rng(7)
    comparados = 0
    for inst in instances:
        b0 = free_arrival(inst)
        cand = [i for i in range(inst["n_nodes"])
                if b0[i] <= HORIZON and i not in inst["foci"]]
        # as instâncias de 2 km têm poucas candidatas (o fogo alcança poucas
        # células a tempo); usa-se o que houver
        k = min(n_ctrl, len(cand))
        if k == 0:
            continue
        controlled = [int(c) for c in rng.choice(cand, k, replace=False)]
        plan = _plan_barreira(inst, controlled)
        res = evaluate(inst, plan, HORIZON, burn_rule="legacy",
                       identity_cover=True, check_windows=False,
                       water_capacity=False)
        assert res.burned == _legacy_burned(inst, controlled), (
            f"divergência com o núcleo legado: {len(res.burned)} vs "
            f"{len(_legacy_burned(inst, controlled))} células")
        comparados += 1
    assert comparados > 0, "nenhuma instância comparável"


def test_regra_temporal_queima_menos_que_a_legada(instances):
    """A regra legada é de ALCANÇABILIDADE: usa a chegada livre b0 para o corte
    do horizonte, de modo que conta como queimada a célula cujo desvio, imposto
    pela barreira, a levaria muito além de T. A regra temporal de [EA] não a
    conta. Logo, timed ⊆ legacy — e a diferença é a superestimação que o
    modelo antigo embute nos resultados publicados."""
    rng = np.random.default_rng(11)
    total_leg = total_timed = 0
    for inst in instances:
        b0 = free_arrival(inst)
        cand = [i for i in range(inst["n_nodes"])
                if b0[i] <= HORIZON and i not in inst["foci"]]
        k = min(4, len(cand))
        if k == 0:
            continue
        controlled = [int(c) for c in rng.choice(cand, k, replace=False)]
        plan = _plan_barreira(inst, controlled)
        kw = dict(identity_cover=True, check_windows=False,
                  water_capacity=False)
        legado = evaluate(inst, plan, HORIZON, burn_rule="legacy", **kw).burned
        timed = evaluate(inst, plan, HORIZON, burn_rule="timed",
                         attacked_burns=False, **kw).burned
        assert timed <= legado, (
            f"a regra temporal queimou células que a legada não queima: "
            f"{sorted(timed - legado)}")
        total_leg += len(legado)
        total_timed += len(timed)
    assert total_leg > 0
    print(f"\n  superestimação da regra legada: "
          f"{100 * (total_leg - total_timed) / total_leg:.1f}% das células")


# ── 3. ataque inicial como caso particular (g_r = 1) ──────────────────────────
def test_g_r_1_recupera_ataque_inicial(instances):
    inst = instances[0]
    b0 = free_arrival(inst)
    cand = [i for i in range(inst["n_nodes"])
            if b0[i] <= HORIZON and i not in inst["foci"]][:2]
    if len(cand) < 2:
        pytest.skip("instância sem candidatas suficientes")
    ini = Resource(name="inicial", g_r=1, n_r=0.0, d_r=15.0, a_r_m=0.0,
                   t_fr=INF)
    units = [Unit(idx=0, resource=ini, station_id=inst["stations"][0])]

    ok = evaluate(inst, Plan.from_sequences(units, {0: cand[:1]}), HORIZON,
                  identity_cover=True, check_windows=False)
    assert not any("g_r" in v for v in ok.violations)

    dois = evaluate(inst, Plan.from_sequences(units, {0: cand}), HORIZON,
                    identity_cover=True, check_windows=False)
    assert any("g_r=1" in v for v in dois.violations)
    assert not dois.feasible


# ── 4. janela de ataque ───────────────────────────────────────────────────────
def test_janela_violada_e_rejeitada(instances):
    """Atacar a célula de chegada mais TARDIA a partir do posto mais distante,
    com preparo absurdo, tem de violar a janela do ataque direto (15)."""
    inst = instances[0]
    b0 = free_arrival(inst)
    alvo = int(np.argmin(np.where(b0 <= HORIZON, b0, np.inf)))  # queima cedo
    lento = Resource(name="lento", g_r=1, n_r=10_000.0, d_r=15.0, a_r_m=0.0,
                     t_fr=INF)
    units = [Unit(idx=0, resource=lento, station_id=inst["stations"][-1])]
    res = evaluate(inst, Plan.from_sequences(units, {0: [alvo]}), HORIZON,
                   identity_cover=True)
    assert not res.feasible
    assert any("fogo" in v or "horizonte" in v for v in res.violations)


def test_plano_vazio_e_a_linha_de_base(instances):
    """Sem ataques, o queimado tem de ser o alcançável livre no horizonte."""
    inst = instances[0]
    units = make_units(inst, n_direct=1)
    vazio = evaluate(inst, Plan(units, {}), HORIZON, identity_cover=True)
    b0 = free_arrival(inst)
    assert vazio.burned == {i for i in range(inst["n_nodes"]) if b0[i] <= HORIZON}
    assert vazio.feasible
    assert vazio.Z3 == 0.0 and vazio.Z4 == 0.0


# ── 5. serialização (critério de pronto de T1) ────────────────────────────────
def test_plan_serializa_e_volta(instances):
    inst = instances[0]
    units = make_units(inst, n_direct=2)
    plan = Plan.from_assignment(units, [(0, 5), (1, 7), (0, 9)])
    volta = Plan.from_dict(plan.to_dict())
    assert volta.routes.keys() == plan.routes.keys()
    assert [a.pos for a in volta.routes[0]] == [5, 9]
    assert volta.units[0].resource == units[0].resource
    assert volta.units[1].station_id == units[1].station_id


def test_barrier_direct_e_o_default_do_make_units(instances):
    """O recurso padrão continua sendo o BARRIER_DIRECT — exceto pelo raio.

    Desde 26/09/2026 `make_units` deriva `a^r` da geometria da grade (ver
    `ea_model.raio_ataque`), então a igualdade do dataclass inteiro deixou de
    valer. O que o teste protege é o TIPO do recurso, não a imutabilidade de
    todos os campos."""
    inst = instances[0]
    units = make_units(inst, n_direct=1)
    rec = units[0].resource
    assert rec.t_fr == INF
    esperado = EA.raio_ataque(inst)
    assert rec == replace(BARRIER_DIRECT, a_r_m=esperado)
    assert rec.a_r_m == pytest.approx(esperado)
    assert rec.a_r_m != BARRIER_DIRECT.a_r_m, (
        "a^r deveria ter sido derivado da grade, não copiado do catálogo")


def test_raio_ataque_e_metade_do_espacamento(instances):
    """A razão de [EA]: a^r = 1000 m sobre grade de 2000 m (Tab. 1 e 2)."""
    inst = instances[0]
    assert EA.raio_ataque(inst) == pytest.approx(
        0.5 * EA.espacamento_celulas(inst))


def test_raio_derivado_pode_ser_desligado(instances):
    """Para reproduzir números anteriores à correção."""
    units = make_units(instances[0], n_direct=1, raio_derivado=False)
    assert units[0].resource == BARRIER_DIRECT


# ── 6. T4/T5: porte da instância e não-regressão do código existente ──────────
def test_instancias_antigas_ganham_sizes(instances):
    """Instâncias gravadas antes de T4 não têm `sizes`; o carregador tem de
    reconstruir o que dá (rede de fogo) sem quebrar."""
    inst = instances[0]
    sz = inst["sizes"]
    assert sz["N_f"] == inst["n_nodes"]
    assert sz["A_f"] == len(inst["fire_arcs"])
    assert sz["n_stations"] == len(inst["stations"])


def test_cobertura_por_raio_cresce_com_o_raio(instances):
    inst = instances[0]
    pos = int(inst["foci"][0])
    c0 = EA.covered_cells(inst, pos, 0.0)
    c1 = EA.covered_cells(inst, pos, 3000.0)
    c2 = EA.covered_cells(inst, pos, 12000.0)
    assert list(c0) == [pos]
    assert set(c1).issubset(set(c2))
    assert len(c2) >= len(c1) >= 1


def test_env_e_politicas_legadas_continuam_funcionando(instances):
    """T5: a instância nova não pode quebrar o que já roda (DispatchEnv e as
    gulosas do artigo)."""
    from wildfire.learning.rl_env import DispatchEnv
    from wildfire.heuristics.dpr_policies import CHOOSERS, rollout_chooser
    inst = instances[0]
    env = DispatchEnv(inst, n_resources=3, horizon=HORIZON)
    out = rollout_chooser(env, CHOOSERS["min_travel"])
    assert out["area"] >= 0.0 and out["steps"] >= 0
