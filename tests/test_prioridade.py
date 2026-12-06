#!/usr/bin/env python3
"""
Priorização entre os objetivos de WUI (`Prioridade`, `pesos_por_prioridade`).

É a primeira das três lacunas de WUI do pré-projeto: tratar os pontos de
interesse como objetivo PONDERÁVEL, com análise de compromisso, em vez da ordem
lexicográfica fixa de [EA].

SUBSTITUI o omega = 50, que foi medido e reprovado: como nenhuma instância tem
mais de 43 células comuns ameaçadas, uma protegida valia mais que todas as
comuns juntas em 50 de 50 instâncias — a ponderação reproduzia a lexicográfica
que dizia substituir, e variar omega de 1 a 200 não mudava uma célula.

O que estes testes protegem é a NORMALIZAÇÃO. Sem ela, população (até 117 mil
por célula, mediana 25) esmagaria área (1 por célula) em qualquer prioridade, e
a fronteira de compromisso seria uma ilusão.
"""
from __future__ import annotations

import numpy as np
import pytest

from wildfire.core.ea_model import Prioridade, pesos_por_prioridade

H = 100.0


@pytest.fixture
def inst():
    """4 células: 0 e 1 ameaçadas, 2 ameaçada e PROTEGIDA, 3 fora de risco.

    População concentrada na célula 1 — o gradiente real de Minas, onde a
    mediana é 25 e o máximo 117 mil.
    """
    return {
        "n_nodes": 4,
        "fire_arcs": [(0, 1, 10.0), (1, 2, 10.0), (2, 3, 1e6)],
        "foci": [0],
        "protected": np.array([False, False, True, False]),
        "node_pop": np.array([10.0, 9_000.0, 40.0, 5_000.0]),
        "node_weight": np.ones(4),
        "params": {"hex_area_km2": 10.0},
    }


# ── o contrato da prioridade ─────────────────────────────────────────────────
def test_prioridade_exige_somar_um():
    with pytest.raises(ValueError):
        Prioridade(area=0.5, protecao=0.5, pessoas=0.5)


def test_prioridade_exige_algum_peso():
    with pytest.raises(ValueError):
        Prioridade(area=0.0, protecao=0.0, pessoas=0.0)


def test_prioridade_valida_passa():
    p = Prioridade(area=1 / 3, protecao=1 / 3, pessoas=1 / 3)
    assert "a0.33" in p.rotulo


# ── a normalização, que é o ponto ────────────────────────────────────────────
def test_cada_objetivo_puro_soma_um_sobre_o_que_esta_em_risco(inst):
    """Peso total sobre as células ameaçadas = 1, em qualquer prioridade pura.

    É o que torna os três comensuráveis: Z1 passa a ser a FRAÇÃO perdida, não
    uma contagem em unidade arbitrária.
    """
    from wildfire.core.ea_model import free_arrival
    risco = free_arrival(inst) <= H
    for prio in (Prioridade(area=1.0, protecao=0.0),
                 Prioridade(area=0.0, protecao=1.0),
                 Prioridade(area=0.0, protecao=0.0, pessoas=1.0)):
        w = pesos_por_prioridade(inst, H, prio)
        assert w[risco].sum() == pytest.approx(1.0), prio.rotulo


def test_prioridade_mista_tambem_soma_um(inst):
    from wildfire.core.ea_model import free_arrival
    risco = free_arrival(inst) <= H
    w = pesos_por_prioridade(inst, H, Prioridade(area=0.5, protecao=0.2,
                                                 pessoas=0.3))
    assert w[risco].sum() == pytest.approx(1.0)


def test_area_pura_pesa_todas_as_ameacadas_igualmente(inst):
    from wildfire.core.ea_model import free_arrival
    risco = free_arrival(inst) <= H
    w = pesos_por_prioridade(inst, H, Prioridade(area=1.0, protecao=0.0))
    assert len(set(np.round(w[risco], 9))) == 1, "área pura não ficou uniforme"


def test_protecao_pura_so_pesa_a_celula_protegida(inst):
    w = pesos_por_prioridade(inst, H, Prioridade(area=0.0, protecao=1.0))
    assert w[2] == pytest.approx(1.0)
    assert w[0] == 0.0 and w[1] == 0.0


def test_pessoas_pura_segue_a_populacao(inst):
    """A célula com 9 mil pessoas tem de pesar muito mais que a de 40."""
    w = pesos_por_prioridade(inst, H, Prioridade(area=0.0, protecao=0.0,
                                                 pessoas=1.0))
    assert w[1] > w[2] * 100
    assert w[1] > w[0]


def test_populacao_nao_esmaga_area_quando_a_prioridade_e_da_area(inst):
    """REGRESSÃO da razão de existir da normalização.

    Sem normalizar, a célula de 9 mil habitantes dominaria o objetivo mesmo com
    prioridade de ÁREA — e a fronteira de compromisso seria ilusão.
    """
    w = pesos_por_prioridade(inst, H, Prioridade(area=0.9, protecao=0.05,
                                                 pessoas=0.05))
    assert w[0] > 0, "célula sem população nem proteção ficou com peso zero"
    assert w[1] / w[0] < 5, (
        f"população dominou apesar da prioridade de área ({w[1]/w[0]:.1f}x)")


# ── casos de borda ───────────────────────────────────────────────────────────
def test_sem_celula_protegida_o_termo_de_protecao_some(inst):
    """Instância sem proteção ameaçada: não há o que perder, e dividir por zero
    inventaria prioridade. Medido: 74% das instâncias são assim."""
    inst["protected"] = np.zeros(4, dtype=bool)
    w = pesos_por_prioridade(inst, H, Prioridade(area=0.5, protecao=0.5))
    assert np.isfinite(w).all()
    assert w.sum() > 0


def test_sem_populacao_o_termo_de_pessoas_some(inst):
    inst["node_pop"] = np.zeros(4)
    w = pesos_por_prioridade(inst, H, Prioridade(area=0.5, pessoas=0.5,
                                                 protecao=0.0))
    assert np.isfinite(w).all() and w.sum() > 0


def test_objetivo_nunca_fica_nulo(inst):
    """Pedir só proteção onde não há protegida não pode zerar o objetivo — a
    instância ficaria sem nada para otimizar."""
    inst["protected"] = np.zeros(4, dtype=bool)
    w = pesos_por_prioridade(inst, H, Prioridade(area=0.0, protecao=1.0))
    assert w.sum() > 0, "objetivo zerou: a instância virou irresolvível"


def test_celula_fora_de_risco_nao_entra_na_normalizacao(inst):
    """A célula 3 nunca queima no horizonte; sua população não pode inflar o
    denominador e diluir quem está em risco de verdade."""
    w_com = pesos_por_prioridade(inst, H, Prioridade(area=0.0, protecao=0.0,
                                                     pessoas=1.0))[1]
    inst["node_pop"] = np.array([10.0, 9_000.0, 40.0, 500_000.0])
    w_sem = pesos_por_prioridade(inst, H, Prioridade(area=0.0, protecao=0.0,
                                                     pessoas=1.0))[1]
    assert w_com == pytest.approx(w_sem), (
        "população fora de risco entrou no denominador")


def test_escreve_de_volta_na_instancia(inst):
    w = pesos_por_prioridade(inst, H, Prioridade(area=1.0, protecao=0.0))
    assert np.array_equal(inst["node_weight"], w)
