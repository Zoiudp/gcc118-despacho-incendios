#!/usr/bin/env python3
"""
test_ea_solution.py — T9/T10: decodificador, reparo e vizinhanças.

O critério de pronto do plano para T10 é um TESTE DE PROPRIEDADE: mil aplicações
aleatórias de cada operador sobre soluções aleatórias, e toda saída do
decodificador tem de ser viável. É o que garante que as meta-heurísticas possam
mexer nas rotas livremente.

    python -m pytest tests/test_ea_solution.py -v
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
from wildfire.heuristics.ea import operators as OP
from wildfire.heuristics.ea.solution import (Decoded, decode, normalize,
                                             positions_used, seqs_of)

H = 100.0
STATION = 0
RES = Resource(name="d", attack="direct", g_r=3, n_r=0.0, d_r=2.0,
               a_r_m=700.0, s_r_m=0.0, t_fr=INF)


def _units(n: int = 2) -> list[Unit]:
    return [Unit(idx=i, resource=RES, station_id=STATION) for i in range(n)]


def _inst():
    return make_instance(road_arc_min=2.0)


# ── normalização ──────────────────────────────────────────────────────────────
def test_normalize_remove_repetidas_e_rotas_vazias():
    assert normalize({0: [1, 1, 2], 1: [2, 3], 2: []}) == {0: [1, 2], 1: [3]}


def test_positions_used():
    assert positions_used({0: [1, 2], 1: [3]}) == {1, 2, 3}


# ── decodificação e reparo ────────────────────────────────────────────────────
def test_decode_devolve_plano_viavel():
    d = decode(_inst(), _units(), {0: [1, 2]}, H, water_capacity=False)
    assert isinstance(d, Decoded)
    assert d.res.feasible, d.res.violations
    assert not d.dropped
    assert [a.pos for a in d.plan.routes[0]] == [1, 2]


def test_decode_repara_ataque_impossivel():
    """p0 cobre a célula de ignição, que arde em t=0: ataque impossível. O
    decodificador tem de removê-lo e devolver o resto viável."""
    d = decode(_inst(), _units(), {0: [0, 1]}, H, water_capacity=False)
    assert d.res.feasible, d.res.violations
    assert (0, 0) in d.dropped
    assert 0 not in positions_used(d.seqs)


def test_decode_repara_excesso_de_ataques():
    """Sequência acima de g^r: sobra é podada, e o que fica é viável."""
    unidade = [Unit(idx=0, station_id=STATION,
                    resource=Resource(name="d", attack="direct", g_r=1,
                                      n_r=0.0, d_r=2.0, a_r_m=700.0,
                                      s_r_m=0.0, t_fr=INF))]
    d = decode(_inst(), unidade, {0: [1, 2, 3]}, H, water_capacity=False)
    assert d.res.feasible, d.res.violations
    assert len(d.seqs.get(0, [])) <= 1
    assert d.dropped


def test_decode_de_plano_vazio_e_a_linha_de_base():
    inst, units = _inst(), _units()
    d = decode(inst, units, {}, H, water_capacity=False)
    vazio = evaluate(inst, Plan(units, {}), H, water_capacity=False)
    assert d.res.Z1 == vazio.Z1
    assert d.res.feasible


def test_seqs_of_e_o_inverso_de_from_sequences():
    units = _units()
    plan = Plan.from_sequences(units, {0: [1, 2], 1: [3]})
    assert seqs_of(plan) == {0: [1, 2], 1: [3]}


# ── vizinhanças ───────────────────────────────────────────────────────────────
LIVRES = [0, 1, 2, 3, 4]


@pytest.mark.parametrize("nome", sorted(OP.NEIGHBORHOODS))
def test_operador_devolve_seqs_ou_none_sem_alterar_a_entrada(nome):
    op = OP.NEIGHBORHOODS[nome]
    rng = np.random.default_rng(0)
    entrada = {0: [1, 2], 1: [3]}
    copia = {u: list(s) for u, s in entrada.items()}
    for _ in range(50):
        saida = op(entrada, rng, _units(), LIVRES)
        assert saida is None or isinstance(saida, dict)
        assert entrada == copia, f"{nome} alterou a entrada recebida"


def test_operadores_respeitam_o_teto_de_ataques():
    """`insert` e `relocate_inter` consultam g^r; os demais não aumentam o nº
    de ataques de uma rota."""
    rng = np.random.default_rng(1)
    units = _units()
    cheio = {0: [1, 2, 3], 1: [4]}       # rota 0 no teto (g^r = 3)
    for _ in range(200):
        saida = OP.insert(cheio, rng, units, LIVRES)
        if saida is not None:
            assert len(saida.get(0, [])) <= 3


def test_propriedade_toda_saida_decodificada_e_viavel():
    """O critério de pronto de T10: mil aplicações aleatórias de cada operador
    sobre soluções aleatórias; tudo o que sai do decodificador é viável."""
    inst, units = _inst(), _units()
    rng = np.random.default_rng(20260918)
    nomes = sorted(OP.NEIGHBORHOODS)
    aplicadas = inviaveis = 0
    for _ in range(1000):
        k = int(rng.integers(0, 4))
        seqs = {}
        if k:
            escolhidas = [int(p) for p in
                          rng.choice(LIVRES, k, replace=False)]
            for p in escolhidas:
                seqs.setdefault(int(rng.integers(len(units))), []).append(p)
        op = OP.NEIGHBORHOODS[nomes[int(rng.integers(len(nomes)))]]
        saida = op(normalize(seqs), rng, units, LIVRES)
        if saida is None:
            continue
        aplicadas += 1
        d = decode(inst, units, saida, H, water_capacity=False)
        if not d.res.feasible:
            inviaveis += 1
    assert aplicadas > 100, f"operadores quase nunca se aplicaram ({aplicadas})"
    assert inviaveis == 0, f"{inviaveis} de {aplicadas} saídas inviáveis"


# ── ruína e recriação ─────────────────────────────────────────────────────────
def test_ruin_remove_parte_e_mantem_o_resto():
    rng = np.random.default_rng(3)
    seqs = {0: [1, 2, 3], 1: [4]}
    r = OP.ruin(seqs, rng, frac=0.5)
    assert len(positions_used(r)) < len(positions_used(seqs))
    assert positions_used(r) <= positions_used(seqs)


def test_recreate_nao_piora_o_objetivo():
    inst, units = _inst(), _units()

    def score(s):
        return decode(inst, units, s, H, water_capacity=False).Z1

    rng = np.random.default_rng(4)
    partida = {0: [3]}
    z0 = score(partida)
    recomposto = OP.recreate(partida, rng, units, LIVRES, score)
    assert score(recomposto) <= z0 + 1e-9


# ── desempenho: o decodificador é chamado milhões de vezes ────────────────────
def test_custo_da_decodificacao_medido():
    """Não é um limiar arbitrário: mede e falha só se ficar ordens de grandeza
    fora do que as meta-heurísticas de 60 s conseguem usar."""
    inst, units = _inst(), _units()
    t0 = time.perf_counter()
    N = 2000
    for i in range(N):
        decode(inst, units, {0: [1, 2], 1: [3]}, H, water_capacity=False)
    por_seg = N / (time.perf_counter() - t0)
    print(f"\n  decodificações/s (instância sintética): {por_seg:,.0f}")
    assert por_seg > 500, f"decodificador lento demais: {por_seg:.0f}/s"
