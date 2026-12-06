#!/usr/bin/env python3
"""
Recorte rápido de camadas (`_recorta_rapido_impl`) e extração de segmentos.

A otimização substitui `gpd.clip` — que calculava a interseção de TODAS as
feições contra o polígono de MG (183 s só nas malhas viárias, 74% de toda a
inicialização) — por: manter intacto o que está inteiramente dentro e só
intersectar quem cruza a fronteira.

Isso só vale se o resultado for GEOMETRICAMENTE O MESMO. É o que se verifica
aqui, comparando contra o próprio `gpd.clip` em casos construídos à mão: feição
dentro, fora, cruzando a borda, tocando a borda e coleção vazia.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely.geometry import LineString, Polygon, box

from wildfire.core.simulador_hexagonal import HexFireSimApp

recorta = HexFireSimApp._recorta_rapido_impl
segmentos = HexFireSimApp._segmentos_de


@pytest.fixture
def regiao():
    """Um 'estado' quadrado de (0,0) a (10,10)."""
    return box(0, 0, 10, 10)


def _areas(gdf):
    return sorted(round(a, 9) for a in gdf.geometry.area)


def _comprimentos(gdf):
    return sorted(round(v, 9) for v in gdf.geometry.length)


# ── equivalência com gpd.clip ────────────────────────────────────────────────
def test_poligonos_iguais_ao_clip(regiao):
    gdf = gpd.GeoDataFrame(geometry=[
        Polygon([(1, 1), (3, 1), (3, 3), (1, 3)]),      # dentro
        Polygon([(8, 8), (12, 8), (12, 12), (8, 12)]),  # cruza a borda
        Polygon([(20, 20), (22, 20), (22, 22), (20, 22)]),  # fora
    ], crs="EPSG:4674")
    esperado = gpd.clip(gdf, gpd.GeoDataFrame(geometry=[regiao],
                                              crs="EPSG:4674"))
    assert _areas(recorta(gdf, regiao)) == _areas(esperado)


def test_linhas_iguais_ao_clip(regiao):
    gdf = gpd.GeoDataFrame(geometry=[
        LineString([(1, 1), (4, 4)]),        # dentro
        LineString([(8, 5), (14, 5)]),       # sai pela direita
        LineString([(30, 1), (40, 1)]),      # fora
    ], crs="EPSG:4674")
    esperado = gpd.clip(gdf, gpd.GeoDataFrame(geometry=[regiao],
                                              crs="EPSG:4674"))
    assert _comprimentos(recorta(gdf, regiao)) == _comprimentos(esperado)


def test_feicao_fora_e_descartada(regiao):
    gdf = gpd.GeoDataFrame(geometry=[LineString([(50, 50), (60, 60)])],
                           crs="EPSG:4674")
    assert len(recorta(gdf, regiao)) == 0


def test_feicao_dentro_passa_intacta(regiao):
    """O ganho vem daqui: não se recalcula o que já está dentro."""
    orig = LineString([(2, 2), (3, 3), (4, 2)])
    gdf = gpd.GeoDataFrame(geometry=[orig], crs="EPSG:4674")
    out = recorta(gdf, regiao)
    assert len(out) == 1
    assert out.geometry.iloc[0].equals(orig)


def test_feicao_tocando_a_borda_nao_se_perde(regiao):
    """`contains_properly` rejeita quem toca a fronteira; essa feição tem de
    cair no ramo da interseção e sobreviver, não sumir."""
    gdf = gpd.GeoDataFrame(geometry=[LineString([(0, 5), (5, 5)])],
                           crs="EPSG:4674")
    out = recorta(gdf, regiao)
    assert len(out) == 1
    assert out.geometry.iloc[0].length == pytest.approx(5.0)


def test_colecao_vazia(regiao):
    gdf = gpd.GeoDataFrame(geometry=[], crs="EPSG:4674")
    assert len(recorta(gdf, regiao)) == 0


def test_preserva_colunas_de_atributo(regiao):
    """`fuel_id` e afins não podem se perder no recorte — é o que vira
    combustível por hexágono."""
    gdf = gpd.GeoDataFrame(
        {"fuel_id": [1, 7]},
        geometry=[Polygon([(1, 1), (2, 1), (2, 2), (1, 2)]),
                  Polygon([(9, 9), (12, 9), (12, 12), (9, 12)])],
        crs="EPSG:4674")
    out = recorta(gdf, regiao)
    assert "fuel_id" in out.columns
    assert sorted(out["fuel_id"]) == [1, 7]


# ── extração vetorizada de segmentos ─────────────────────────────────────────
def test_segmentos_de_multilinha():
    geoms = np.array([LineString([(0, 0), (1, 1), (2, 0)]),
                      LineString([(5, 5), (6, 6)])], dtype=object)
    segs = segmentos(geoms)
    assert len(segs) == 2
    assert segs[0].shape == (3, 2) and segs[1].shape == (2, 2)
    assert np.allclose(segs[0][0], [0.0, 0.0])


def test_segmentos_descarta_degenerados():
    """Ponto isolado não é segmento: entraria como linha de comprimento zero."""
    geoms = np.array([LineString([(0, 0), (1, 1)]),
                      shapely.Point(3, 3)], dtype=object)
    assert len(segmentos(geoms)) == 1


def test_segmentos_de_vazio():
    assert segmentos(np.array([], dtype=object)) == []


def test_segmentos_separa_partes_de_multilinestring():
    ml = shapely.MultiLineString([[(0, 0), (1, 0)], [(5, 0), (6, 0), (7, 0)]])
    segs = segmentos(np.array([ml], dtype=object))
    assert len(segs) == 2
    assert sorted(len(a) for a in segs) == [2, 3]
