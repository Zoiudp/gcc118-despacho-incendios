#!/usr/bin/env python3
"""
test_trace_heuristicas.py — o registro de passos (`trace`) não muda os métodos.

Em 22/11/2026 a construtiva, a busca local e o GRASP ganharam um argumento
`trace` para as figuras que mostram cada método passo a passo (relatório da
Fase 3 de GCC118). A exigência é a de toda chave nova neste projeto:

  1. o PADRÃO é desligado (None) — nenhuma campanha anterior o usava;
  2. com o registro ligado, o resultado é IDÊNTICO ao de sem ele, inclusive no
     caminho aleatorizado que o GRASP usa;
  3. o registro diz a verdade: o último passo é o plano devolvido.

    python -m pytest tests/test_trace_heuristicas.py -v
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_ea_metaheuristicas import KW, H, _inst, _units

from wildfire.heuristics.ea import grasp
from wildfire.heuristics.ea.construct import greedy_regret, randomized

LIVRES = [0, 1, 2, 3]


def _mesmo(a, b):
    return a.seqs == b.seqs and a.Z1 == b.Z1


# ── 1. o padrão é desligado ──────────────────────────────────────────────────
def test_trace_desligado_por_padrao():
    for f in (greedy_regret, grasp.busca_local, grasp.solve):
        assert inspect.signature(f).parameters["trace"].default is None


# ── 2. ligar o registro não muda o resultado ─────────────────────────────────
def test_construtiva_igual_com_e_sem_trace():
    inst, units = _inst(), _units()
    tr: list = []
    a = greedy_regret(inst, units, H, **KW)
    b = greedy_regret(inst, units, H, trace=tr, **KW)
    assert _mesmo(a, b)
    assert tr, "a instância de teste tem de ter ao menos uma inserção"


def test_construcao_aleatorizada_igual_com_e_sem_trace():
    """O caminho do GRASP: mesma semente, mesmo plano, com ou sem registro."""
    inst, units = _inst(), _units()
    for s in range(5):
        a = randomized(inst, units, H, np.random.default_rng(s), alpha=1.0, **KW)
        b = randomized(inst, units, H, np.random.default_rng(s), alpha=1.0,
                       trace=[], **KW)
        assert _mesmo(a, b), s


def test_controle_o_teste_acima_pegaria_um_sorteio_a_mais():
    """Sem este controle, o teste de igualdade poderia passar por cegueira.

    MEDIDO (22/11/2026): nesta instância, só 2 planos distintos em 5 sementes,
    e um sorteio extra não muda o plano da semente 0. Muda o de 3 das 5. Se a
    instância de teste mudar e perder essa sensibilidade, este teste acusa.
    """
    inst, units = _inst(), _units()
    mudou = 0
    for s in range(5):
        a = randomized(inst, units, H, np.random.default_rng(s), alpha=1.0, **KW)
        r = np.random.default_rng(s)
        r.integers(10)                          # o defeito simulado
        b = randomized(inst, units, H, r, alpha=1.0, **KW)
        mudou += not _mesmo(a, b)
    assert mudou >= 1


def test_busca_local_igual_com_e_sem_trace():
    inst, units = _inst(), _units()
    g = greedy_regret(inst, units, H, **KW)
    tr: list = []
    a = grasp.busca_local(inst, units, H, g, LIVRES, np.random.default_rng(0),
                          1e18, **KW)
    b = grasp.busca_local(inst, units, H, g, LIVRES, np.random.default_rng(0),
                          1e18, trace=tr, **KW)
    assert _mesmo(a, b)
    # a descida termina quando a ÚLTIMA vizinhança visitada não melhora
    assert tr and tr[-1]["melhorou"] is False


# ── 3. o registro diz a verdade ──────────────────────────────────────────────
def test_trace_da_construtiva_termina_no_plano_devolvido():
    inst, units = _inst(), _units()
    tr: list = []
    d = greedy_regret(inst, units, H, trace=tr, **KW)
    assert tr[-1]["Z1"] == d.Z1
    assert tr[-1]["seqs"] == {u: list(s) for u, s in d.seqs.items()}
    # com a regra gulosa clássica, cada inserção melhora a anterior
    z = [p["Z1"] for p in tr]
    assert all(b <= a for a, b in zip(z, z[1:]))


def test_trace_do_grasp_coerente():
    inst, units = _inst(), _units()
    tr: list = []
    d = grasp.solve(inst, units, H, 0.3, 0, trace=tr, **KW)
    assert tr
    assert tr[-1]["Z1_melhor"] == d.Z1
    # a busca local nunca piora a construção de que parte
    assert all(r["Z1_busca"] <= r["Z1_construcao"] for r in tr)
    # o incumbente só melhora
    m = [r["Z1_melhor"] for r in tr]
    assert all(b <= a for a, b in zip(m, m[1:]))
