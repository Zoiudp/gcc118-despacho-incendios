#!/usr/bin/env python3
"""
test_parametros_calibraveis.py — os parâmetros expostos para o SMAC.

Em 20/11/2026 três constantes internas viraram argumentos, para que a
calibração com SMAC pudesse variá-las: `tentativas_por_viz` no GRASP, e
`decaimento` e `segmento` na ALNS. A exigência é dupla:

  1. o PADRÃO não muda — todas as campanhas anteriores rodaram com ele;
  2. o argumento CHEGA onde age — parâmetro exposto e ignorado faria o SMAC
     calibrar ruído e devolver uma configuração "ótima" que não existe.

Os métodos param por relógio, de modo que duas execuções com a mesma semente
não são idênticas bit a bit. Os testes de efeito usam por isso casos em que o
parâmetro decide o resultado sem depender do tempo.

    python -m pytest tests/test_parametros_calibraveis.py -v
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_ea_metaheuristicas import KW, H, _inst, _units

from wildfire.heuristics.ea import alns, beam, grasp


def _padrao(f, nome):
    return inspect.signature(f).parameters[nome].default


# ── 1. o padrão é o de antes ─────────────────────────────────────────────────
def test_grasp_padroes_inalterados():
    assert _padrao(grasp.solve, "alpha") == 0.3
    assert _padrao(grasp.solve, "tentativas_por_viz") == 12
    assert _padrao(grasp.busca_local, "tentativas_por_viz") == 12


def test_alns_padroes_iguais_as_constantes_do_modulo():
    assert _padrao(alns.solve, "decaimento") == alns.DECAIMENTO == 0.8
    assert _padrao(alns.solve, "segmento") == alns.SEGMENTO == 25
    assert _padrao(alns.solve, "frac") == 0.3
    assert _padrao(alns.solve, "t0_rel") == 0.02
    assert _padrao(alns.solve, "paciencia") == 60


def test_feixe_padroes_inalterados():
    assert _padrao(beam.solve, "largura_inicial") == 4
    assert _padrao(beam.solve, "fator") == 2.0
    assert _padrao(beam.solve, "largura_max") == 256


# ── 2. o argumento chega onde age ────────────────────────────────────────────
def test_grasp_repassa_tentativas_a_busca_local(monkeypatch):
    vistos = []
    original = grasp.busca_local

    def espiao(*a, **kw):
        vistos.append(kw.get("tentativas_por_viz"))
        return original(*a, **kw)

    monkeypatch.setattr(grasp, "busca_local", espiao)
    grasp.solve(_inst(), _units(), H, 0.3, 0, tentativas_por_viz=37, **KW)
    assert vistos and set(vistos) == {37}


def test_busca_local_com_zero_tentativas_devolve_a_partida():
    """Zero sorteios: nenhuma vizinhança é tentada, a partida volta intacta."""
    from wildfire.heuristics.ea.construct import greedy_regret
    inst, units = _inst(), _units()
    g = greedy_regret(inst, units, H, **KW)
    d = grasp.busca_local(inst, units, H, g, [0, 1, 2, 3],
                          np.random.default_rng(0), 1e18,
                          tentativas_por_viz=0, **KW)
    assert d is g


def test_alns_segmento_controla_a_atualizacao_dos_pesos(monkeypatch):
    """Com segmento maior que o número de iterações, a roleta nunca é
    reajustada; com segmento 1, é reajustada em toda iteração."""
    chamadas = []
    original = alns._roleta

    def espiao(pesos, rng):
        chamadas.append(tuple(np.round(pesos, 6)))
        return original(pesos, rng)

    # a roleta é chamada para DOIS vetores de pesos — ruínas e recriações, de
    # tamanhos diferentes —, então os estados distintos se contam por vetor
    def estados_por_vetor():
        por = {}
        for c in chamadas:
            por.setdefault(len(c), set()).add(c)
        return por

    monkeypatch.setattr(alns, "_roleta", espiao)
    alns.solve(_inst(), _units(), H, 0.3, 0, segmento=10**9, **KW)
    por = estados_por_vetor()
    assert len(por) == 2 and all(len(s) == 1 for s in por.values()), \
        "com segmento enorme os pesos não podem mudar"

    chamadas.clear()
    alns.solve(_inst(), _units(), H, 0.3, 0, segmento=1, decaimento=0.0, **KW)
    assert any(len(s) > 1 for s in estados_por_vetor().values()), \
        "com segmento 1 os pesos têm de mudar"


def test_parametros_novos_nao_colidem_com_os_do_avaliador():
    """Os métodos repassam **eval_kw ao avaliador. Um nome novo igual a um
    argumento do avaliador seria engolido em silêncio."""
    from wildfire.core.ea_model import evaluate
    do_avaliador = set(inspect.signature(evaluate).parameters)
    for f, nomes in ((grasp.solve, {"alpha", "tentativas_por_viz"}),
                     (alns.solve, {"frac", "t0_rel", "paciencia",
                                   "decaimento", "segmento"}),
                     (beam.solve, {"largura_inicial", "fator",
                                   "largura_max"})):
        assert nomes <= set(inspect.signature(f).parameters)
        assert not (nomes & do_avaliador)
