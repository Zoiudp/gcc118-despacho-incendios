#!/usr/bin/env python3
"""Perfis de velocidade por tipo de via (`wildfire/core/velocidades.py`).

A classificação de um trecho do BC250 e o peso de uma aresta são conferíveis à
mão. A reprodução bit a bit da instância padrão pelo perfil `uniforme_80` é
conferida em `fig_velocidades_barreira` (precisa da grade de Minas Gerais).
"""
from __future__ import annotations

import types

import networkx as nx
import pytest

from wildfire.core import simulador_hexagonal as S
from wildfire.core import velocidades as V


@pytest.mark.parametrize("tipovia, jur, rev, esperado", [
    ("Autoestrada", "Federal", "Pavimentado", "autoestrada"),
    ("Rodovia", "Federal", "Pavimentado", "pav_federal"),
    ("Rodovia", "Estadual/Distrital", "Pavimentado", "pav_estadual"),
    ("Rodovia", "Desconhecida", "Pavimentado", "pav_estadual"),
    ("Rodovia", "Municipal", "Pavimentado", "pav_municipal"),
    ("Rodovia", "Municipal", "Revestimento primário (solto)", "primario"),
    ("Outros", None, "Sem revestimento (leito natural)", "leito_natural"),
    ("Rodovia", "Federal", "Desconhecido", "desconhecido"),
    (None, None, None, "desconhecido"),
])
def test_classe_da_via(tipovia, jur, rev, esperado):
    assert V.classe_da_via(tipovia, jur, rev) == esperado


def test_todo_perfil_tem_velocidade_para_toda_classe():
    for nome, perfil in V.PERFIS.items():
        assert set(perfil) == set(V.CLASSES), nome
        assert all(v > 0 for v in perfil.values()), nome


def _app_com_uma_aresta(classe):
    """Grafo de uma aresta de 1.000 m, com a classe já anotada."""
    G = nx.Graph()
    a, b = (0.0, 0.0), (0.009, 0.0)
    G.add_edge(a, b, weight=1000.0 / S.SPEED_ROAD_BASE, dist=1000.0)
    app = types.SimpleNamespace(_road_graph=G, _road_classes={V._chave(a, b): classe})
    return app, a, b


def test_peso_da_aresta_e_distancia_sobre_velocidade():
    """1.000 m a 25 km/h = 2,4 min; a 80 km/h, o mesmo peso do grafo."""
    app, a, b = _app_com_uma_aresta("leito_natural")
    d = app._road_graph[a][b]
    assert V.funcao_peso(app, "brasil_estimado")(a, b, d) == pytest.approx(2.4)
    assert V.funcao_peso(app, "uniforme_80")(a, b, d) == d["weight"]   # bit a bit


def test_aresta_sem_classe_usa_desconhecido():
    app, a, b = _app_com_uma_aresta("primario")
    app._road_classes = {}
    d = app._road_graph[a][b]
    esperado = 1000.0 / (V.PERFIS["braganca"]["desconhecido"] * 1000.0 / 60.0)
    assert V.funcao_peso(app, "braganca")(a, b, d) == pytest.approx(esperado)


def test_perfil_desconhecido_recusa():
    app, _, _ = _app_com_uma_aresta("primario")
    with pytest.raises(KeyError):
        V.funcao_peso(app, "nao_existe")
