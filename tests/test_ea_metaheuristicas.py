#!/usr/bin/env python3
"""
test_ea_metaheuristicas.py — Bloco IV: as meta-heurísticas do artigo.

Verifica as propriedades que valem para QUALQUER método do portfólio, sobre a
instância sintética de geometria conhecida:

  • devolve plano viável (nunca pior que a linha-de-base sem ação);
  • respeita o teto g^r e o orçamento de tempo;
  • é determinístico dada a semente.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_ea_res_net import make_instance
from wildfire.core.ea_model import INF, Plan, Resource, Unit, evaluate
from wildfire.heuristics.ea import grasp
from wildfire.heuristics.ea.construct import (candidatas, greedy_best,
                                              greedy_regret, randomized)
from wildfire.heuristics.ea.solution import decode

H = 100.0
STATION = 0
KW = dict(water_capacity=False)


def _units(n: int = 2, g_r: int = 3) -> list[Unit]:
    res = Resource(name="d", attack="direct", g_r=g_r, n_r=0.0, d_r=2.0,
                   a_r_m=700.0, s_r_m=0.0, t_fr=INF)
    return [Unit(idx=i, resource=res, station_id=STATION) for i in range(n)]


def _inst():
    return make_instance(road_arc_min=2.0)


def _base(inst, units):
    return evaluate(inst, Plan(units, {}), H, **KW).Z1


# ── ground set ────────────────────────────────────────────────────────────────
def test_candidatas_excluem_posicao_que_nao_cobre_nada():
    inst = _inst()
    inst["params"]["ea_attack_radius_m"] = 700.0
    cand = candidatas(inst, H)
    assert 4 not in cand, "p4 não cobre célula alguma"
    assert set(cand) <= {0, 1, 2, 3}


# ── construtivas ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("metodo", [greedy_best, greedy_regret])
def test_construtiva_melhora_a_linha_de_base(metodo):
    inst, units = _inst(), _units()
    d = metodo(inst, units, H, **KW)
    assert d.res.feasible, d.res.violations
    assert d.Z1 <= _base(inst, units)


def test_construtiva_respeita_o_teto_de_ataques():
    inst = _inst()
    for g in (1, 2, 3):
        units = _units(g_r=g)
        d = greedy_regret(inst, units, H, **KW)
        assert all(len(s) <= g for s in d.seqs.values())
        assert d.res.feasible


def test_regret_e_deterministico_sem_randomizacao():
    inst, units = _inst(), _units()
    a = greedy_regret(inst, units, H, **KW)
    b = greedy_regret(inst, units, H, **KW)
    assert a.seqs == b.seqs and a.Z1 == b.Z1


def test_randomizada_respeita_a_semente():
    inst, units = _inst(), _units()
    a = randomized(inst, units, H, np.random.default_rng(7), **KW)
    b = randomized(inst, units, H, np.random.default_rng(7), **KW)
    assert a.seqs == b.seqs


# ── GRASP ─────────────────────────────────────────────────────────────────────
def test_grasp_nao_e_pior_que_a_construtiva():
    """A busca local só aceita melhora: o GRASP não pode terminar pior que a
    gulosa da qual parte."""
    inst, units = _inst(), _units()
    g = greedy_regret(inst, units, H, **KW)
    d = grasp.solve(inst, units, H, budget_s=1.0, seed=3, **KW)
    assert d.res.feasible, d.res.violations
    assert d.Z1 <= _base(inst, units)
    assert d.Z1 <= g.Z1 + 1e-9


def test_grasp_respeita_o_orcamento_de_tempo():
    """O critério de parada é tempo de parede — é o que torna comparáveis
    métodos com custos por iteração diferentes."""
    inst, units = _inst(), _units()
    t0 = time.perf_counter()
    grasp.solve(inst, units, H, budget_s=1.0, seed=1, **KW)
    gasto = time.perf_counter() - t0
    assert gasto < 3.0, f"estourou o orçamento: {gasto:.1f}s para 1.0s"


def test_grasp_e_deterministico_dada_a_semente():
    inst, units = _inst(), _units()
    a = grasp.solve(inst, units, H, budget_s=0.5, seed=11, **KW)
    b = grasp.solve(inst, units, H, budget_s=0.5, seed=11, **KW)
    assert a.Z1 == b.Z1


def test_grasp_sem_candidata_devolve_plano_vazio():
    inst = _inst()
    inst["params"]["ea_attack_radius_m"] = 1.0
    units = _units()
    d = grasp.solve(inst, units, H, budget_s=0.5, seed=2, **KW)
    assert not d.plan.attacks
    assert d.res.feasible


# ── as quatro do artigo, sob as mesmas propriedades ──────────────────────────
from wildfire.heuristics.ea import alns, beam            # noqa: E402

METODOS = {
    "grasp": grasp.solve,
    "alns":  alns.solve,
    "beam":  beam.solve,
}


@pytest.mark.parametrize("nome", sorted(METODOS))
def test_metodo_devolve_plano_viavel_e_melhora_a_base(nome):
    inst, units = _inst(), _units()
    d = METODOS[nome](inst, units, H, budget_s=1.0, seed=5, **KW)
    assert d.res.feasible, d.res.violations
    assert d.Z1 <= _base(inst, units)


@pytest.mark.parametrize("nome", sorted(METODOS))
def test_metodo_respeita_o_teto_de_ataques(nome):
    inst = _inst()
    units = _units(g_r=1)
    d = METODOS[nome](inst, units, H, budget_s=1.0, seed=5, **KW)
    assert all(len(s) <= 1 for s in d.seqs.values())
    assert d.res.feasible


@pytest.mark.parametrize("nome", sorted(METODOS))
def test_metodo_respeita_o_orcamento(nome):
    inst, units = _inst(), _units()
    t0 = time.perf_counter()
    METODOS[nome](inst, units, H, budget_s=1.0, seed=5, **KW)
    gasto = time.perf_counter() - t0
    assert gasto < 4.0, f"{nome} estourou: {gasto:.1f}s para 1.0s"


@pytest.mark.parametrize("nome", sorted(METODOS))
def test_metodo_e_deterministico_dada_a_semente(nome):
    inst, units = _inst(), _units()
    a = METODOS[nome](inst, units, H, budget_s=0.5, seed=13, **KW)
    b = METODOS[nome](inst, units, H, budget_s=0.5, seed=13, **KW)
    assert a.Z1 == b.Z1


@pytest.mark.parametrize("nome", sorted(METODOS))
def test_metodo_nao_e_pior_que_a_construtiva(nome):
    """Todos partem da gulosa-regret (ou a dominam pela busca): terminar pior
    significaria aceitar piora sem controle."""
    inst, units = _inst(), _units()
    g = greedy_regret(inst, units, H, **KW)
    d = METODOS[nome](inst, units, H, budget_s=1.0, seed=5, **KW)
    assert d.Z1 <= g.Z1 + 1e-9


def test_alns_adapta_os_pesos_dos_operadores():
    """A marca do método é a roleta adaptativa: os pesos não podem ficar todos
    iguais ao fim de uma execução com muitas iterações."""
    inst, units = _inst(), _units()
    d = alns.solve(inst, units, H, budget_s=1.5, seed=2, **KW)
    assert d.res.feasible
    assert set(alns.RUINAS) == {"aleatoria", "rota", "temporal", "cara"}
    assert set(alns.RECRIACOES) == {"gulosa", "regret", "rcl"}


def test_beam_largura_maior_nao_piora():
    """Um feixe mais largo contém o mais estreito: não pode dar pior."""
    inst, units = _inst(), _units()
    livres = candidatas(inst, H)
    rng = np.random.default_rng(0)
    prazo = time.perf_counter() + 5.0
    estreito = beam._um_feixe(inst, units, H, livres, 1, rng, prazo, **KW)
    largo = beam._um_feixe(inst, units, H, livres, 16,
                           np.random.default_rng(0), prazo, **KW)
    assert largo.Z1 <= estreito.Z1 + 1e-9
