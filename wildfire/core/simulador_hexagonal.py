#!/usr/bin/env python3
"""
simulador_hexagonal.py
Simulação dinâmica de propagação de incêndio com grade hexagonal (pointy-top).

Baseado em Alvelos et al. (2025), Networks:
  - Grade hexagonal substitui a grade retangular
  - 6 direções de propagação equidistantes (em vez de 8 na grade retangular)
  - Fuel assignment via gpd.sjoin (em vez de rasterização)
  - Animação via PolyCollection (em vez de imshow)

Algoritmo:
  1. Rothermel (1972) → ROS por aresta hexagonal
  2. Dijkstra no grafo hexagonal → fire_time[N] [min]
  3. Dijkstra no grafo hexagonal (velocidade terrestre) → ff_time[N] [min]
  4. Roteamento pela rede de rodovias (NetworkX)
  5. Contenção: efetivo chega antes do fogo

Uso:
    python simulador_hexagonal.py
"""
from __future__ import annotations
import csv
import heapq
import json
import threading
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import datetime
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import geopandas as gpd
import shapely
import earthkit.data
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
try:
    import networkx as _nx
    _HAS_NX = True
except ImportError:
    _HAS_NX = False

# ── Caminhos ───────────────────────────────────────────────────────────────────
# A base BC250/IBGE e o recorte de vegetação não cabem no repositório; onde
# procurá-los é decidido em wildfire.paths (env var → data/ → Downloads), para
# que uma limpeza da pasta Downloads não impeça reconstruir a grade.
from wildfire.paths import BC250_DIR, VEGE_SHP
BC250_SHP = BC250_DIR / "lml_unidade_federacao_a.shp"
MUNI_SHP  = BC250_DIR / "lml_municipio_a.shp"   # limites municipais (território)
URB_SHP   = BC250_DIR / "lml_area_densamente_edificada_a.shp"  # mancha urbana (cidades)
MG_GEOCODE_PREFIX = "31"                        # código IBGE de Minas Gerais

# Territórios de comunidades (indígenas ou não). Cada arquivo (qualquer formato
# que o GeoPandas leia: .gpkg/.shp/.geojson) colocado em TERRITORIOS_DIR com um
# dos nomes-base abaixo é carregado, recortado para MG e desenhado no mapa.
# Use download_territorios.py para baixar/atualizar os dados oficiais.
from wildfire.paths import TERRITORIOS as TERRITORIOS_DIR, ALTIMETRIA, FIGURES_DIR
from wildfire.paths import WIND_CACHE, POP_IBGE


def _cache_earthkit():
    """Contexto que faz o earthkit usar um cache NOSSO, persistente.

    Duas razões:

      1. Com `cache-policy: off` (o padrão aqui), o earthkit baixa o GRIB para
         um `TemporaryDirectory`. No Windows o arquivo continua aberto quando o
         interpretador encerra, e a limpeza falha com WinError 32 — aquele
         traceback assustador no fim da execução, DEPOIS de tudo ter dado
         certo. Com um diretório persistente não há o que limpar.
      2. O mesmo GRIB do dia passa a ser reaproveitado entre execuções, em vez
         de baixado de novo a cada abertura.

    Usa-se `settings.temporary`, que vale só dentro do bloco: mexer na
    configuração global do earthkit afetaria qualquer outro uso na máquina, o
    que não nos cabe.
    """
    from earthkit.data import settings
    destino = WIND_CACHE / "earthkit"
    destino.mkdir(parents=True, exist_ok=True)
    return settings.temporary({"cache-policy": "user",
                               "user-cache-directory": str(destino)})
TERRITORIO_SPECS = [
    # (nome-base do arquivo,  rótulo na legenda,           cor da borda)
    ("terras_indigenas",      "Terra Indígena (FUNAI)",     "#d62728"),
    ("quilombolas",           "Território Quilombola",      "#9467bd"),
    ("unidades_conservacao",  "Unidade de Conservação",     "#2ca02c"),
    ("assentamentos",         "Assentamento (INCRA)",       "#8c564b"),
]
ROAD_SHP  = BC250_DIR / "rod_trecho_rodoviario_l.shp"
ROAD2_SHP = BC250_DIR / "rod_via_deslocamento_l.shp"
WATER_SHP = BC250_DIR / "hid_massa_dagua_a.shp"
DEM_CACHE = ALTIMETRIA / "mg_dem_cache.npy"
OUT_PNG   = FIGURES_DIR / "simulador_hexagonal.png"

# ── Grade Hexagonal (pointy-top) ───────────────────────────────────────────────
LAT_N, LAT_S = -14.0, -23.25
LON_W, LON_E = -51.25, -39.75

HEX_R  = 0.045            # circumradius em graus (~5 km de raio, ~8.7 km entre centros)
_sqrt3 = np.sqrt(3)
dx_hex = HEX_R * _sqrt3   # espaçamento horizontal entre centros
dy_hex = HEX_R * 1.5      # espaçamento vertical entre fileiras

LAT_MEAN  = (LAT_N + LAT_S) / 2
m_per_lat = 111_320.0
m_per_lon = 111_320.0 * np.cos(np.radians(LAT_MEAN))
HEX_R_M   = HEX_R * 111_320.0
HEX_AREA_KM2 = 1.5 * _sqrt3 * HEX_R_M**2 / 1e6   # área de um hexágono [km²]

# Resolução variável da grade (raio do hexágono em graus → ~km).
# Grade mais grossa = menos hexágonos = simulação mais rápida (útil em cenários
# rápidos/extremos, no espírito de Zhou & Erdogan 2019); mais fina = mais detalhe.
RESOLUTIONS = {
    "Grossa (~8 km)":   0.072,
    "Média (~5 km)":    0.045,
    "Fina (~3 km)":     0.027,
    "Detalhada (~2 km)": 0.018,
    "Alta (~1,5 km)":   0.0135,
    "Máxima (~1 km)":   0.009,
}


def set_hex_resolution(hex_r: float) -> None:
    """Atualiza os parâmetros globais da grade para um novo raio HEX_R [graus]."""
    global HEX_R, dx_hex, dy_hex, HEX_R_M, HEX_AREA_KM2
    HEX_R  = hex_r
    dx_hex = HEX_R * _sqrt3
    dy_hex = HEX_R * 1.5
    HEX_R_M = HEX_R * 111_320.0
    HEX_AREA_KM2 = 1.5 * _sqrt3 * HEX_R_M**2 / 1e6

# Velocidades do efetivo
SPEED_ROAD_BASE    = 80.0  * 1000 / 60   # m/min
SPEED_OFFROAD_BASE = 15.0  * 1000 / 60   # m/min

# ── Cenários de severidade do incêndio ─────────────────────────────────────────
# Multiplicadores aplicados à propagação do fogo para simular condições mais
# drásticas (seca, vento forte, comportamento extremo / spotting).
#   (umidade_×, vento_×, ROS_×)
FIRE_SEVERITY = {
    "Normal":          (1.0, 1.0, 1.0),
    "Severo (seca)":   (0.7, 1.3, 1.4),
    "Extremo":         (0.5, 1.7, 2.0),
    "Catastrófico":    (0.4, 2.2, 3.0),
}

# ── Despacho multi-guarnição ────────────────────────────────────────────────────
# Comprimento de linha de contenção que UMA guarnição consegue sustentar [km].
# Nº de guarnições necessárias ≈ perímetro do fogo na chegada ÷ este valor.
UNIT_FIRELINE_KM = 6.0
MAX_UNITS_CAP    = 6      # teto absoluto de guarnições despachadas
MAX_IGNITIONS    = 6      # teto de focos simultâneos
# Cores das rotas por guarnição (a 1ª é a guarnição principal, ciano)
UNIT_COLORS = ["#00bfff", "#ff4fd8", "#ffd000", "#7CFC00", "#ff8c00", "#b072ff"]

# ── Logística de água e supressão (parâmetros próximos do real) ─────────────────
# Capacidade do tanque: o Auto Bomba Tanque (ABT) do Corpo de Bombeiros opera
# tipicamente com 4–5 mil litros (CBM PR/CE/BA). Consumo sustentado em combate a
# incêndio florestal (rescaldo + linha úmida) muito abaixo da vazão de pico da
# bomba — adotado 80 L/min, dando ~1 h de trabalho por tanque.
WATER_TANK_L    = 5000.0    # litros por guarnição
WATER_USE_LPM   = 80.0      # litros/min durante supressão ativa
REFILL_TIME_MIN = 10.0      # tempo de reabastecimento no posto [min]
# Tempo de permanência da guarnição num foco (ataque + rescaldo) antes de ficar
# livre p/ ser redirecionada a outro foco mais próximo (~2 ciclos de tanque).
SERVICE_MIN     = 2.0 * (WATER_TANK_L / WATER_USE_LPM)

# Produção de linha de contenção por modelo de combustível, em chains/hora
# (NWCG Fireline Production Rate Tables — ação inicial por guarnição de viatura;
# 1 chain = 20,1168 m). É a velocidade com que a guarnição assegura/avança a
# borda contida; alimenta o RAIO da área de supressão exibida.
CHAIN_M = 20.1168
FUEL_LINE_CHPH = {1: 20.0, 2: 12.0, 3: 6.0, 6: 8.0, 7: 7.0, 8: 4.0, 10: 6.0}

# A área assegurada por UMA guarnição em 1 h (centenas de m) é minúscula na
# escala do estado. Este fator amplia APENAS o raio EXIBIDO do disco de
# supressão para fins de visualização — não altera os tempos/áreas calculados.
# Deixe em 1.0 para o raio fisicamente realista.
SUPP_DISPLAY_MULT = 8.0


def fuel_line_rate_m_per_min(fuel_id: int) -> float:
    """Velocidade de avanço da linha de contenção [m/min] para um combustível."""
    return FUEL_LINE_CHPH.get(int(fuel_id), 8.0) * CHAIN_M / 60.0

# ── Tema escuro ────────────────────────────────────────────────────────────────
BG_DARK   = "#1e1e1e"
BG_PANEL  = "#252526"
BG_WIDGET = "#3c3c3c"
FG        = "#cccccc"
FG_DIM    = "#777777"
ACCENT    = "#0078d4"

# ── Combustíveis NFFL (Anderson 1982) — calibrados para MG ────────────────────
# (sigma ft⁻¹, w0 lb/ft², delta ft, Mx, h BTU/lb, Se, rho_p lb/ft³, Mf)
FUEL_PARAMS = {
    0:  (    0, 0.000, 0.0,  0.00,    0, 0.01, 32, 0.06),  # Não-combustível
    1:  ( 3500, 0.034, 1.0,  0.12, 8000, 0.01, 32, 0.06),  # Gramíneo-Lenhosa / Pastagem
    2:  ( 3000, 0.092, 1.0,  0.15, 8000, 0.01, 32, 0.07),  # Savana Arborizada (Cerrado)
    3:  ( 1750, 0.120, 2.0,  0.20, 8000, 0.01, 32, 0.09),  # Savana Florestada (Cerradão)
    6:  ( 1750, 0.069, 2.5,  0.25, 8000, 0.01, 32, 0.10),  # Savana-Estépica / Veg. Secundária
    7:  ( 2500, 0.100, 0.8,  0.20, 8000, 0.01, 32, 0.09),  # Ecótono Savana/Floresta
    8:  ( 2000, 0.069, 0.2,  0.30, 8000, 0.01, 32, 0.12),  # Floresta Estacional / Ombrófila
    10: ( 2000, 0.138, 1.0,  0.25, 8000, 0.01, 32, 0.10),  # Reflorestamento
}
FUEL_NAMES = {
    0: "Não-combustível",    1: "Gramíneo/Pastagem",
    2: "Savana Arborizada",  3: "Savana Florestada (Cerradão)",
    6: "Estépica/Veg.Sec.",  7: "Ecótono Savana-Floresta",
    8: "Floresta Est./Omb.", 10: "Reflorestamento",
}
FUEL_COLORS = {
    0: "#4a7fb5", 1: "#ffe066", 2: "#c8d96a", 3: "#7ab648",
    6: "#d4a855", 7: "#e07b39", 8: "#2d6a2d", 10: "#6fa35a",
}


def assign_fuel(leg: str) -> int:
    if not isinstance(leg, str):
        return 2
    leg = leg.strip()
    if leg.startswith("5") or "agua" in leg.lower():
        return 0
    if leg.startswith(("3Iu", "4Iu")):
        return 0
    if leg.startswith("1Ar"):
        return 0
    if leg.startswith(("1Pa", "2Pa")):
        return 0
    if leg.startswith(("1Sg", "2Sg", "1Sgf", "2Sgf", "1Sgs", "2Sgs",
                        "3Ap", "4Ap", "3Ac", "4Ac", "3Ag", "4Ag",
                        "1rl", "2rl", "1rmh", "2rmh", "4rmh")):
        return 1
    if leg.startswith(("1Sa", "2Sa", "1Saf", "2Saf", "1Sas", "2Sas",
                        "1Sp", "2Sp", "1Spf", "1Sps", "2Sps")):
        return 2
    if leg.startswith(("1Sd", "2Sd")):
        return 3
    if leg.startswith("2STN"):
        return 7
    if leg.startswith(("2SN", "2TN")):
        return 7
    if leg.startswith("2ST"):
        return 6
    if leg.startswith(("1T", "2T", "1E", "2E",
                        "3Vs", "4Vs", "3Vss", "4Vss", "3Vsp", "4Vsp",
                        "1rmb", "2rmb", "1rm", "2rm")):
        return 6
    if leg.startswith(("1C", "2C", "1D", "2D", "1F", "2F", "1M", "2M")):
        return 8
    if leg.startswith(("3R", "4R")):
        return 10
    if leg.startswith(("3", "4")):
        return 2
    return 2


# ── Dados CBMMG ────────────────────────────────────────────────────────────────
CIDADES = [
    (1,  "Belo Horizonte",            "Batalhão BM",       -19.9167, -43.9345),
    (2,  "Ouro Preto",                "Companhia BM",      -20.3853, -43.5035),
    (3,  "Mariana",                   "Posto Avançado BM", -20.3775, -43.4156),
    (4,  "Itabirito",                 "Brigada Municipal", -20.2528, -43.8017),
    (5,  "Contagem",                  "Batalhão BM",       -19.9319, -44.0536),
    (6,  "Juatuba",                   "Pelotão BM",        -19.9567, -44.3350),
    (7,  "Ribeirão das Neves",        "Pelotão BM",        -19.7681, -44.0864),
    (8,  "Betim",                     "Posto Avançado BM", -19.9678, -44.1983),
    (9,  "Lagoa Santa",               "Companhia BM",      -19.6228, -43.8986),
    (10, "Sabará",                    "Companhia BM",      -19.8872, -43.8069),
    (11, "Vespasiano",                "Pelotão BM",        -19.6906, -43.9231),
    (12, "Santa Luzia",               "Pelotão BM",        -19.7703, -43.8514),
    (13, "Nova União",                "Posto Avançado BM", -19.8647, -43.4614),
    (14, "Divinópolis",               "Batalhão BM",       -20.1386, -44.8842),
    (15, "Pará de Minas",             "Companhia BM",      -19.8567, -44.6097),
    (16, "Nova Serrana",              "Companhia BM",      -19.7217, -45.1250),
    (17, "Formiga",                   "Companhia BM",      -20.4642, -45.4267),
    (18, "Itaúna",                    "Pelotão BM",        -20.0783, -44.5753),
    (19, "Bom Despacho",              "Pelotão BM",        -19.7275, -45.2567),
    (20, "Oliveira",                  "Pelotão BM",        -20.6969, -44.8281),
    (21, "Arcos",                     "Posto Avançado BM", -20.2839, -45.5381),
    (22, "Campo Belo",                "Posto Avançado BM", -20.8983, -45.2753),
    (23, "Sete Lagoas",               "Companhia Ind. BM", -19.4656, -44.2469),
    (24, "Curvelo",                   "Pelotão BM",        -18.7561, -44.4283),
    (25, "Uberlândia",                "Batalhão BM",       -18.9186, -48.2772),
    (26, "Araguari",                  "Companhia BM",      -18.6486, -48.1883),
    (27, "Ituiutaba",                 "Pelotão BM",        -18.9747, -49.4636),
    (28, "Tupaciguara",               "Posto Avançado BM", -18.5897, -48.7083),
    (29, "Araxá",                     "Companhia BM",      -19.5928, -46.9408),
    (30, "Frutal",                    "Pelotão BM",        -20.0267, -48.9386),
    (31, "Iturama",                   "Pelotão BM",        -19.7303, -50.1972),
    (32, "Sacramento",                "Pelotão BM",        -19.8578, -47.4425),
    (33, "Campos Altos",              "Posto Avançado BM", -19.6953, -46.1703),
    (34, "Patos de Minas",            "Batalhão BM",       -18.5786, -46.5178),
    (35, "Patrocínio",                "Companhia BM",      -18.9456, -46.9936),
    (36, "Unaí",                      "Companhia BM",      -16.3597, -46.9036),
    (37, "Paracatu",                  "Pelotão BM",        -17.2231, -46.8753),
    (38, "João Pinheiro",             "Pelotão BM",        -17.7408, -46.1758),
    (39, "Uberaba",                   "Batalhão BM",       -19.7481, -47.9317),
    (40, "Juiz de Fora",              "Batalhão BM",       -21.7642, -43.3503),
    (41, "Ubá",                       "Companhia BM",      -21.1183, -42.9428),
    (42, "Leopoldina",                "Pelotão BM",        -21.5317, -42.6436),
    (43, "Muriaé",                    "Pelotão BM",        -21.1308, -42.3672),
    (44, "Viçosa",                    "Pelotão BM",        -20.7558, -42.8828),
    (45, "Além Paraíba",              "Posto Avançado BM", -21.8897, -42.7008),
    (46, "Cataguases",                "Posto Avançado BM", -21.3908, -42.6986),
    (47, "Astolfo Dutra",             "Brigada Municipal", -21.3147, -42.8578),
    (48, "Barbacena",                 "Companhia Ind. BM", -21.2258, -43.7742),
    (49, "Conselheiro Lafaiete",      "Companhia BM",      -20.6592, -43.7886),
    (50, "São João del Rei",          "Pelotão BM",        -21.1344, -44.2628),
    (51, "Congonhas",                 "Posto Avançado BM", -20.5006, -43.8581),
    (52, "Carandaí",                  "Brigada Municipal", -20.9592, -43.8039),
    (53, "Montes Claros",             "Batalhão BM",       -16.7283, -43.8633),
    (54, "Janaúba",                   "Pelotão BM",        -15.8031, -43.3081),
    (55, "Januária",                  "Pelotão BM",        -15.4883, -44.3622),
    (56, "Salinas",                   "Pelotão BM",        -16.1628, -42.2928),
    (57, "Francisco Sá",              "Posto Avançado BM", -16.4756, -43.4908),
    (58, "Bocaiúva",                  "Posto Avançado BM", -17.1100, -43.8153),
    (59, "Mato Verde",                "Brigada Municipal", -15.3983, -42.8658),
    (60, "Rio Pardo de Minas",        "Brigada Municipal", -15.9356, -42.5358),
    (61, "Diamantina",                "Companhia Ind. BM", -18.2408, -43.6033),
    (62, "Pirapora",                  "Pelotão BM",        -17.3433, -44.9436),
    (63, "Capelinha",                 "Pelotão BM",        -17.6908, -42.5183),
    (64, "Três Marias",               "Pelotão BM",        -18.2056, -45.2628),
    (65, "Governador Valadares",      "Batalhão BM",       -18.8514, -41.9497),
    (66, "Teófilo Otoni",             "Companhia BM",      -17.8578, -41.5058),
    (67, "Resplendor",                "Pelotão BM",        -19.3194, -41.2489),
    (68, "São João Evangelista",      "Pelotão BM",        -18.5494, -42.7614),
    (69, "Almenara",                  "Pelotão BM",        -16.1828, -40.6928),
    (70, "Araçuaí",                   "Pelotão BM",        -16.8461, -42.0686),
    (71, "Itaobim",                   "Pelotão BM",        -16.5669, -41.5008),
    (72, "Guanhães",                  "Posto Avançado BM", -18.7769, -42.9400),
    (73, "Conselheiro Pena",          "Brigada Municipal", -19.1750, -41.4633),
    (74, "Ipatinga",                  "Batalhão BM",       -19.4678, -42.5378),
    (75, "Manhuaçu",                  "Companhia BM",      -20.2578, -42.0289),
    (76, "Coronel Fabriciano",        "Pelotão BM",        -19.5172, -42.6258),
    (77, "Itabira",                   "Pelotão BM",        -19.6228, -43.2267),
    (78, "Timóteo",                   "Pelotão BM",        -19.5817, -42.6447),
    (79, "Caratinga",                 "Pelotão BM",        -19.7897, -42.1428),
    (80, "Ponte Nova",                "Pelotão BM",        -20.4167, -42.9083),
    (81, "João Monlevade",            "Posto Avançado BM", -19.8128, -43.1686),
    (82, "São Gonçalo do Rio Abaixo", "Posto Avançado BM", -19.8258, -43.0483),
    (83, "Ipanema",                   "Brigada Municipal", -19.7397, -41.7153),
    (84, "Varginha",                  "Batalhão BM",       -21.5519, -45.4306),
    (85, "Lavras",                    "Companhia BM",      -21.2444, -44.9997),
    (86, "Três Corações",             "Pelotão BM",        -21.6953, -45.2567),
    (87, "São Lourenço",              "Pelotão BM",        -22.1158, -45.0558),
    (88, "Boa Esperança",             "Posto Avançado BM", -21.0914, -45.5619),
    (89, "Poços de Caldas",           "Companhia Ind. BM", -21.7875, -46.5614),
    (90, "Passos",                    "Companhia BM",      -20.7194, -46.6100),
    (91, "Alfenas",                   "Companhia BM",      -21.4253, -45.9458),
    (92, "São Sebastião do Paraíso",  "Pelotão BM",        -20.9194, -46.9906),
    (93, "Piumhi",                    "Pelotão BM",        -20.4686, -45.9547),
    (94, "Guaxupé",                   "Pelotão BM",        -21.3078, -46.7183),
    (95, "Andradas",                  "Posto Avançado BM", -22.0675, -46.5722),
    (96, "Machado",                   "Posto Avançado BM", -21.6803, -45.9219),
    (97, "Pouso Alegre",              "Companhia Ind. BM", -22.2297, -45.9364),
    (98, "Itajubá",                   "Pelotão BM",        -22.4183, -45.4519),
    (99, "Extrema",                   "Pelotão BM",        -22.8544, -46.3200),
    (100,"Paraisópolis",              "Brigada Municipal", -22.5481, -45.7819),
]
STA_LATS = np.array([c[3] for c in CIDADES])
STA_LONS = np.array([c[4] for c in CIDADES])

ICON_COLORS = {
    "Batalhão BM":       "#C0392B", "Companhia BM":      "#E67E22",
    "Companhia Ind. BM": "#F4D03F", "Pelotão BM":        "#27AE60",
    "Posto Avançado BM": "#2980B9", "Brigada Municipal": "#8E44AD",
}


# ══════════════════════════════════════════════════════════════════════════════
# DIJKSTRA NO GRAFO HEXAGONAL (lista de adjacência)
# ══════════════════════════════════════════════════════════════════════════════
def dijkstra_hex(
    adj: list[list[tuple[int, float]]],
    start: int,
    N: int,
    t_max: float = np.inf,
) -> np.ndarray:
    """Dijkstra em grafo de adjacência hexagonal. Retorna fire_time[N] [min]."""
    fire_time = np.full(N, np.inf)
    fire_time[start] = 0.0
    heap: list[tuple[float, int]] = [(0.0, start)]
    while heap:
        t, i = heapq.heappop(heap)
        if t > fire_time[i]:
            continue
        for j, dt in adj[i]:
            nt = t + dt
            if nt < fire_time[j] and nt <= t_max:
                fire_time[j] = nt
                heapq.heappush(heap, (nt, j))
    return fire_time


def dijkstra_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    start: int,
    N: int,
    t_max: float = np.inf,
) -> np.ndarray:
    """Dijkstra sobre grafo em formato CSR (arestas vetorizadas).

    indptr[u]:indptr[u+1] delimita as arestas de u; indices/weights são os
    destinos/pesos. Arestas inválidas têm peso inf (são ignoradas). Equivale a
    dijkstra_hex mas sem montar listas Python — viável em grades muito finas."""
    return dijkstra_csr_multi(indptr, indices, weights, [start], N, t_max)


def dijkstra_csr_multi(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    starts,
    N: int,
    t_max: float = np.inf,
) -> np.ndarray:
    """Dijkstra multi-fonte (CSR): vários focos de ignição partem em t=0.

    Devolve, para cada hexágono, o instante de chegada do fogo mais próximo —
    a propagação combinada de todos os focos."""
    fire_time = np.full(N, np.inf)
    heap: list[tuple[float, int]] = []
    push, pop = heapq.heappush, heapq.heappop
    for s in starts:
        s = int(s)
        if fire_time[s] > 0.0:
            fire_time[s] = 0.0
            push(heap, (0.0, s))
    while heap:
        t, i = pop(heap)
        if t > fire_time[i]:
            continue
        for k in range(int(indptr[i]), int(indptr[i + 1])):
            nt = t + weights[k]
            if nt <= t_max:
                j = int(indices[k])
                if nt < fire_time[j]:
                    fire_time[j] = nt
                    push(heap, (nt, j))
    return fire_time


def dijkstra_csr_multi_barrier(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    starts,
    t_secure: np.ndarray,
    N: int,
    t_max: float = np.inf,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagação multi-fonte do fogo COM BLOQUEIO pela contenção (acoplamento
    supressão→fogo). Um nó i assegurado por uma guarnição em t_secure[i] ANTES de
    o fogo chegar funciona como linha de contenção: o fogo o alcança mas NÃO se
    propaga adiante a partir dele. Assim a área queimada passa a depender das
    decisões de despacho/posicionamento.

    Devolve (fire_time, controlled): controlled[i]=True se a linha segurou i (i
    não conta como queimado — é a linha sustentada)."""
    fire_time  = np.full(N, np.inf)
    controlled = np.zeros(N, dtype=bool)
    heap: list[tuple[float, int]] = []
    push, pop = heapq.heappush, heapq.heappop
    for s in starts:
        s = int(s)
        if fire_time[s] > 0.0:
            fire_time[s] = 0.0
            push(heap, (0.0, s))
    while heap:
        t, i = pop(heap)
        if t > fire_time[i]:
            continue
        if t_secure[i] <= t:        # assegurado antes do fogo → bloqueia
            controlled[i] = True
            continue
        for k in range(int(indptr[i]), int(indptr[i + 1])):
            nt = t + weights[k]
            if nt <= t_max:
                j = int(indices[k])
                if nt < fire_time[j]:
                    fire_time[j] = nt
                    push(heap, (nt, j))
    return fire_time, controlled


def _hex_verts(cx: float, cy: float, r: float) -> np.ndarray:
    """6 vértices de um hexágono pointy-top centrado em (cx, cy)."""
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 7)[:-1]
    return np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])


# ══════════════════════════════════════════════════════════════════════════════
# APLICATIVO INTERATIVO
# ══════════════════════════════════════════════════════════════════════════════
class HexFireSimApp:

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("CBMMG — Simulador Hexagonal de Propagação de Incêndio")
        self.root.geometry("1650x940")
        self.root.configure(bg=BG_DARK)
        self.root.minsize(1100, 640)

        # estado da simulação
        self._data_ready  = False
        self._sim_ready   = False
        self._running     = False
        self._t           = 0.0
        self._dt          = 5.0
        self._T_end       = 0.0
        self._ignition_idx: int | None = None
        self._ignition_idxs: list[int] = []   # múltiplos focos simultâneos
        self._station_idx:  int | None = None
        self._sta_hex_idx:  int | None = None
        self._t_fire_freeze: float     = 0.0  # instante em que o fogo deixa de crescer
        # acoplamento supressão→fogo (Fase 1): contenção bloqueia a propagação
        self._controlled: np.ndarray | None    = None  # células seguras (linha)
        self._fire_time_free: np.ndarray | None = None  # fogo livre (sem barreira)

        # severidade do incêndio (multiplicadores) e despacho
        self._wind_mult   = 1.0
        self._ros_mult    = 1.0
        self._units: list = []         # guarnições despachadas (ver _dispatch_units)
        self._dispatch_perim  = 0.0    # perímetro do fogo na chegada [km]
        self._need_units      = 1      # guarnições dimensionadas
        self._protected_mask: np.ndarray | None = None  # hex urbanos + territórios
        self._protected_urb:  np.ndarray | None = None
        self._protected_terr: np.ndarray | None = None
        self._T_threat        = np.inf  # 1º instante em que o fogo atinge área protegida
        self._threat_kind     = ""      # rótulo da área protegida ameaçada
        self._defended: bool | None = None  # área protegida defendida? (None = sem ameaça)

        # artistas extras das guarnições adicionais (units[1:])
        self._extra_path_artists:      list = []
        self._extra_ff_markers:        list = []
        self._extra_contain_pts:       list = []
        self._extra_path_artists_zoom: list = []
        self._extra_ff_markers_zoom:   list = []
        self._extra_contain_pts_zoom:  list = []
        # discos de área de supressão (1 por guarnição, eixo principal + inset)
        self._supp_ellipses:      list = []
        self._supp_ellipses_zoom: list = []

        # janelas de mapa abertas que animam junto com a simulação
        self._live_windows: list = []

        # grade hexagonal (preenchidos em _load_data)
        self._lons: np.ndarray | None          = None
        self._lats: np.ndarray | None          = None
        self._N: int                           = 0
        self._hex_tree: cKDTree | None         = None
        self._hex_neighbors: list | None       = None
        self._all_verts: list                  = []

        # arestas pré-computadas (CSR) p/ propagação vetorizada (ver _build_edges)
        self._e_src: np.ndarray | None         = None
        self._e_dst: np.ndarray | None         = None
        self._e_dist: np.ndarray | None        = None
        self._e_hatx: np.ndarray | None        = None
        self._e_haty: np.ndarray | None        = None
        self._e_tan: np.ndarray | None         = None
        self._e_indptr: np.ndarray | None      = None

        self._fuel_ids: np.ndarray | None      = None
        self._elev: np.ndarray | None          = None
        self._U_fpm: np.ndarray | None         = None
        self._V_fpm: np.ndarray | None         = None
        self._hex_precomp: dict | None         = None
        self._ff_speed: np.ndarray | None      = None

        # fontes independentes da resolução (carregadas uma vez; ver _load_sources)
        self._mg_poly                          = None
        self._roads_merged                     = None
        self._veg_mg                           = None
        self._wind_grid                        = None
        self._dem_grid                         = None

        # camadas de fundo
        self._mg_gdf                           = None
        self._munis_gdf: gpd.GeoDataFrame | None = None
        self._urb_gdf: gpd.GeoDataFrame | None = None   # mancha urbana (cidades)
        self._territorios: list                = []   # [(label, color, gdf), …]
        self._water_gdf: gpd.GeoDataFrame | None = None

        # camadas alternáveis (mostrar/esconder) — artistas por nome
        self._layer_artists: dict[str, list] = {"munis": [], "urb": [], "terr": []}
        self._road_segs:  list                 = []
        self._road2_segs: list                 = []
        self._road_graph                       = None
        self._road_nodes_arr: np.ndarray | None = None
        self._road_tree: cKDTree | None        = None

        # inset de detalhe
        self._ax_zoom                          = None
        self._hex_coll_zoom: PolyCollection | None = None
        self._marker_ign_zoom                  = None
        self._marker_sta_zoom                  = None
        self._marker_ff_zoom                   = None
        self._path_artist_zoom                 = None
        self._contain_pt_zoom                  = None
        self._zoom_indicator_rect              = None
        self._zoom_indicator_lines: list       = []

        # resultados da simulação
        self._fire_time: np.ndarray | None     = None
        self._ff_time: np.ndarray | None       = None
        self._path_geo: list                   = []
        self._path_times: list                 = []
        self._contain_idx: int                 = 0
        self._T_contain: float                 = 0.0
        self._t_sim_max: float                 = 30.0
        self._road_names_last: list            = []
        self._seg_names_last: list             = []

        # artistas (criados em _draw_base)
        self._hex_coll: PolyCollection | None  = None
        self._face_colors_base: np.ndarray | None = None
        self._marker_ign                       = None
        self._marker_sta                       = None
        self._marker_ff                        = None
        self._path_artist                      = None
        self._contain_pt                       = None

        self._build_ui()
        # A grade inicial tem de nascer na MESMA resolução que o seletor mostra:
        # o HEX_R do módulo é 5 km, e a 5 km a célula (21,6 km²) é sete vezes o
        # alcance do ataque de [EA] (3,1 km²) -- nenhum método acha o que fazer
        # e o plano sai vazio. Ver `ea_gui.diagnostico_cobertura`.
        set_hex_resolution(RESOLUTIONS[self._res_var.get()])
        threading.Thread(target=self._load_data, daemon=True).start()

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self) -> None:
        side = tk.Frame(self.root, bg=BG_PANEL, width=300)
        side.pack(side=tk.LEFT, fill=tk.Y, padx=(6, 0), pady=6)
        side.pack_propagate(False)

        tk.Label(side, text="Simulador Hexagonal", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 12, "bold")).pack(padx=8, pady=(10, 0), anchor="w")
        tk.Label(side, text="Rothermel (1972) + Dijkstra | Alvelos (2025) | CBMMG",
                 bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 8)).pack(padx=8, anchor="w")

        ttk.Separator(side, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=8, pady=8)

        tk.Label(side, text="IGNIÇÃO", bg=BG_PANEL, fg=FG_DIM,
                 font=("Segoe UI", 7, "bold")).pack(padx=8, anchor="w")

        nf_row = tk.Frame(side, bg=BG_PANEL)
        nf_row.pack(fill=tk.X, padx=8, pady=(2, 0))
        tk.Label(nf_row, text="Nº de focos", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self._nfoci_var = tk.IntVar(value=1)
        self._nfoci_lbl = tk.Label(nf_row, text="1", bg=BG_PANEL, fg=ACCENT,
                                   font=("Segoe UI", 8, "bold"))
        self._nfoci_lbl.pack(side=tk.RIGHT)
        tk.Scale(side, from_=1, to=MAX_IGNITIONS, resolution=1,
                 orient=tk.HORIZONTAL, variable=self._nfoci_var,
                 bg=BG_PANEL, fg=FG, highlightthickness=0, showvalue=False,
                 troughcolor=BG_WIDGET, activebackground=ACCENT,
                 command=lambda v: self._nfoci_lbl.config(text=f"{int(float(v))}")
                 ).pack(fill=tk.X, padx=8)

        tk.Button(side, text="Focos aleatórios  🎲",
                  command=self._random_fire, bg=BG_WIDGET, fg=FG, relief=tk.FLAT,
                  activebackground="#505050", font=("Segoe UI", 9),
                  padx=8, pady=5, cursor="hand2").pack(fill=tk.X, padx=8, pady=(4, 2))
        tk.Label(side, text="ou clique no mapa para adicionar focos "
                 "(até o nº acima)",
                 bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 7),
                 wraplength=270).pack(padx=8, anchor="w")

        ttk.Separator(side, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=8, pady=8)

        tk.Label(side, text="PARÂMETROS", bg=BG_PANEL, fg=FG_DIM,
                 font=("Segoe UI", 7, "bold")).pack(padx=8, anchor="w")

        self._moist_var = tk.DoubleVar(value=1.0)
        self._speed_var = tk.DoubleVar(value=1.0)

        for label, var, lo, hi, fmt in [
            ("Umidade do comb. ×",   self._moist_var, 0.5, 2.0, ".1f"),
            ("Velocidade efetivo ×", self._speed_var, 0.5, 3.0, ".1f"),
        ]:
            row = tk.Frame(side, bg=BG_PANEL)
            row.pack(fill=tk.X, padx=8, pady=3)
            tk.Label(row, text=label, bg=BG_PANEL, fg=FG,
                     font=("Segoe UI", 8)).pack(side=tk.LEFT)
            val_lbl = tk.Label(row, text=f"{var.get():{fmt}}",
                               bg=BG_PANEL, fg=ACCENT, font=("Segoe UI", 8, "bold"))
            val_lbl.pack(side=tk.RIGHT)
            if var is self._moist_var:
                self._moist_lbl = val_lbl     # p/ sincronizar com o cenário
            tk.Scale(side, from_=lo, to=hi, resolution=0.1, orient=tk.HORIZONTAL,
                     variable=var, bg=BG_PANEL, fg=FG, highlightthickness=0,
                     troughcolor=BG_WIDGET, activebackground=ACCENT,
                     command=lambda v, lbl=val_lbl, f=fmt: lbl.config(
                         text=f"{float(v):{f}}")
                     ).pack(fill=tk.X, padx=8)

        # Cenário de severidade do incêndio (ignições mais drásticas)
        sev_row = tk.Frame(side, bg=BG_PANEL)
        sev_row.pack(fill=tk.X, padx=8, pady=(8, 2))
        tk.Label(sev_row, text="Cenário do incêndio", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self._severity_var = tk.StringVar(value="Normal")
        ttk.OptionMenu(sev_row, self._severity_var, "Normal",
                       *FIRE_SEVERITY.keys(),
                       command=self._on_severity_change).pack(side=tk.RIGHT)

        # Teto de guarnições despachadas (multi-roteamento)
        mu_row = tk.Frame(side, bg=BG_PANEL)
        mu_row.pack(fill=tk.X, padx=8, pady=3)
        tk.Label(mu_row, text="Máx. guarnições", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self._maxunits_var = tk.IntVar(value=4)
        self._maxunits_lbl = tk.Label(mu_row, text="4", bg=BG_PANEL, fg=ACCENT,
                                      font=("Segoe UI", 8, "bold"))
        self._maxunits_lbl.pack(side=tk.RIGHT)
        tk.Scale(side, from_=1, to=MAX_UNITS_CAP, resolution=1,
                 orient=tk.HORIZONTAL, variable=self._maxunits_var,
                 bg=BG_PANEL, fg=FG, highlightthickness=0,
                 troughcolor=BG_WIDGET, activebackground=ACCENT, showvalue=False,
                 command=lambda v: self._maxunits_lbl.config(text=f"{int(float(v))}")
                 ).pack(fill=tk.X, padx=8)

        # Resolução da grade (tamanho de célula variável) — regenera a grade
        res_row = tk.Frame(side, bg=BG_PANEL)
        res_row.pack(fill=tk.X, padx=8, pady=(6, 2))
        tk.Label(res_row, text="Resolução da grade", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 8)).pack(side=tk.LEFT)
        # A 5 km a célula tem 21,6 km² contra 3,1 km² de alcance do ataque, e
        # nenhum método acha o que fazer. A 2 km (3,5 km²) as escalas casam.
        self._res_var = tk.StringVar(value="Detalhada (~2 km)")
        ttk.OptionMenu(res_row, self._res_var, "Detalhada (~2 km)",
                       *RESOLUTIONS.keys(),
                       command=self._on_resolution_change).pack(side=tk.RIGHT)

        # Acoplamento supressão→fogo: a linha de contenção bloqueia a propagação
        self._barrier_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            side, text="Contenção bloqueia o fogo",
            variable=self._barrier_var,
            bg=BG_PANEL, fg=FG, selectcolor=BG_WIDGET,
            activebackground=BG_PANEL, activeforeground="white",
            font=("Segoe UI", 8), anchor="w",
        ).pack(fill=tk.X, padx=8, pady=(4, 0))

        ttk.Separator(side, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=8, pady=8)

        tk.Label(side, text="CAMADAS", bg=BG_PANEL, fg=FG_DIM,
                 font=("Segoe UI", 7, "bold")).pack(padx=8, anchor="w")
        # (nome interno, rótulo, visível por padrão)
        self._layer_vars: dict[str, tk.BooleanVar] = {}
        for name, label, default in [
            ("urb",    "Cidades (área urbana)", True),
            ("munis",  "Limites municipais",    False),
            ("terr",   "Territórios",           True),
        ]:
            var = tk.BooleanVar(value=default)
            self._layer_vars[name] = var
            tk.Checkbutton(
                side, text=label, variable=var,
                command=lambda n=name: self._toggle_layer(n),
                bg=BG_PANEL, fg=FG, selectcolor=BG_WIDGET,
                activebackground=BG_PANEL, activeforeground="white",
                font=("Segoe UI", 8), anchor="w",
            ).pack(fill=tk.X, padx=8, anchor="w")

        ttk.Separator(side, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=8, pady=8)

        # ── Ataque estendido [EA] ────────────────────────────────────────────
        # O despacho da simulação passou a ser o do modelo de múltiplos ataques
        # (Alvelos, Marto & Mendes). A PRH é a referência da literatura; os
        # demais são as meta-heurísticas construídas sobre o mesmo avaliador.
        tk.Label(side, text="DESPACHO (ATAQUE ESTENDIDO)", bg=BG_PANEL,
                 fg=FG_DIM, font=("Segoe UI", 7, "bold")).pack(padx=8,
                                                               anchor="w")

        met_row = tk.Frame(side, bg=BG_PANEL)
        met_row.pack(fill=tk.X, padx=8, pady=(4, 2))
        tk.Label(met_row, text="Método", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 8)).pack(side=tk.LEFT)
        from wildfire.databridge.ea_gui import METODOS_GUI as _METODOS_EA
        self._metodo_var = tk.StringVar(value="PRH (referência)")
        ttk.OptionMenu(met_row, self._metodo_var, "PRH (referência)",
                       *_METODOS_EA.keys()).pack(side=tk.RIGHT)

        gr_row = tk.Frame(side, bg=BG_PANEL)
        gr_row.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(gr_row, text="Máx. ataques por guarnição (g^r)", bg=BG_PANEL,
                 fg=FG, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self._gr_var = tk.IntVar(value=3)
        ttk.Spinbox(gr_row, from_=1, to=8, width=4, textvariable=self._gr_var
                    ).pack(side=tk.RIGHT)

        hz_row = tk.Frame(side, bg=BG_PANEL)
        hz_row.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(hz_row, text="Horizonte T [min]", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self._horizonte_var = tk.DoubleVar(value=360.0)
        ttk.Spinbox(hz_row, from_=30, to=1440, increment=30, width=6,
                    textvariable=self._horizonte_var).pack(side=tk.RIGHT)

        bd_row = tk.Frame(side, bg=BG_PANEL)
        bd_row.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(bd_row, text="Orçamento por método [s]", bg=BG_PANEL, fg=FG,
                 font=("Segoe UI", 8)).pack(side=tk.LEFT)
        self._budget_var = tk.DoubleVar(value=10.0)
        ttk.Spinbox(bd_row, from_=1, to=300, increment=5, width=6,
                    textvariable=self._budget_var).pack(side=tk.RIGHT)

        ttk.Separator(side, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=8,
                                                       pady=8)

        tk.Label(side, text="SIMULAÇÃO", bg=BG_PANEL, fg=FG_DIM,
                 font=("Segoe UI", 7, "bold")).pack(padx=8, anchor="w")

        self._run_btn = tk.Button(
            side, text="▶  Executar simulação",
            command=self._run_simulation, bg=ACCENT, fg="white", relief=tk.FLAT,
            activebackground="#106ebe", font=("Segoe UI", 10, "bold"),
            padx=10, pady=7, cursor="hand2", state=tk.DISABLED,
        )
        self._run_btn.pack(fill=tk.X, padx=8, pady=(4, 2))

        ctrl_row = tk.Frame(side, bg=BG_PANEL)
        ctrl_row.pack(fill=tk.X, padx=8, pady=2)
        self._play_btn = tk.Button(ctrl_row, text="⏯ Play/Pause",
                                   command=self._toggle_play,
                                   bg=BG_WIDGET, fg=FG, relief=tk.FLAT,
                                   font=("Segoe UI", 8), padx=6, pady=4,
                                   cursor="hand2", state=tk.DISABLED)
        self._play_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 2))
        tk.Button(ctrl_row, text="↺ Reset",
                  command=self._reset_anim,
                  bg=BG_WIDGET, fg=FG, relief=tk.FLAT,
                  font=("Segoe UI", 8), padx=6, pady=4,
                  cursor="hand2").pack(side=tk.LEFT, expand=True, fill=tk.X)

        self._t_var = tk.DoubleVar(value=0.0)
        self._t_slider = tk.Scale(
            side, from_=0, to=300, resolution=1,
            orient=tk.HORIZONTAL, variable=self._t_var,
            bg=BG_PANEL, fg=FG, highlightthickness=0,
            troughcolor=BG_WIDGET, activebackground="#ff6600",
            label="Tempo (min)",
            command=lambda v: self._seek(float(v)),
        )
        self._t_slider.pack(fill=tk.X, padx=8, pady=4)

        ttk.Separator(side, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=8, pady=6)

        tk.Label(side, text="RESULTADO", bg=BG_PANEL, fg=FG_DIM,
                 font=("Segoe UI", 7, "bold")).pack(padx=8, anchor="w")
        self._stats_var = tk.StringVar(value="—")
        tk.Label(side, textvariable=self._stats_var,
                 bg=BG_PANEL, fg=FG, font=("Consolas", 8),
                 wraplength=280, justify=tk.LEFT).pack(padx=10, anchor="w")

        ttk.Separator(side, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=8, pady=6)

        tk.Button(side, text="🔍  Abrir mapa em janela (zoom)",
                  command=self._open_map_window, bg="#3a7d44", fg="white",
                  relief=tk.FLAT, font=("Segoe UI", 8, "bold"),
                  padx=8, pady=4, cursor="hand2"
                  ).pack(fill=tk.X, padx=8, pady=(0, 2))

        tk.Button(side, text="Exportar PNG",
                  command=self._export, bg=BG_WIDGET, fg=FG, relief=tk.FLAT,
                  font=("Segoe UI", 8), padx=8, pady=4, cursor="hand2"
                  ).pack(fill=tk.X, padx=8, pady=(0, 2))

        tk.Button(side, text="⚙  Simular em Lote",
                  command=self._open_batch_dialog, bg="#2e5fa3", fg="white",
                  relief=tk.FLAT, font=("Segoe UI", 8, "bold"),
                  padx=8, pady=4, cursor="hand2"
                  ).pack(fill=tk.X, padx=8, pady=(0, 4))

        self._status_var = tk.StringVar(value="Carregando dados…")
        tk.Label(side, textvariable=self._status_var,
                 bg=BG_PANEL, fg=FG_DIM, font=("Segoe UI", 8),
                 wraplength=280, justify=tk.LEFT).pack(padx=8, pady=(0, 8), anchor="w")

        right = tk.Frame(self.root, bg=BG_DARK)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6, pady=6)

        self._fig = Figure(facecolor=BG_DARK)
        self._ax  = self._fig.add_subplot(111)
        self._ax.set_facecolor(BG_DARK)
        self._ax.axis("off")
        self._ax.text(0.5, 0.5, "Carregando dados…", color=FG_DIM,
                      ha="center", va="center", fontsize=13,
                      transform=self._ax.transAxes)

        self._canvas = FigureCanvasTkAgg(self._fig, master=right)
        self._canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._canvas.mpl_connect("button_press_event", self._on_map_click)

    # ── Carregamento de dados ─────────────────────────────────────────────────
    def _load_data(self) -> None:
        """Carga inicial: grade do cache quando houver, senão constrói e grava.

        Construir custa ~4 min (centenas de MB de shapefiles, `sjoin` de
        combustível, grafo viário, Rothermel); ler do disco custa ~3 s. O VENTO
        nunca vem do cache — é baixado a cada abertura e só então interpolado
        sobre os hexágonos, que é a única parte da grade que depende dele.
        """
        from wildfire.core import grade_cache as GC
        try:
            rotulo = self._res_var.get()
            dt = GC.carregar(self, rotulo)
            if dt is not None:
                self._set_status(f"Grade do cache ({dt:.1f}s) — "
                                 f"{self._N} hexágonos. Buscando vento…")
                GC.aplicar_vento(self, self._busca_vento())
            else:
                self._load_sources()
                self._build_grid()
                self._set_status("Gravando cache da grade…")
                try:
                    alvo, perdidos = GC.salvar(self, rotulo)
                    self._set_status(
                        f"Cache gravado ({alvo.name})"
                        + (f"; sem serializar: {perdidos}" if perdidos else ""))
                except Exception as exc:                    # noqa: BLE001
                    self._set_status(f"Cache não gravado: {exc}")
            self._data_ready = True
            self.root.after(0, self._on_data_ready)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda: self._set_status(f"Erro: {exc}"))

    def _busca_vento(self):
        """Campo de vento IFS bruto, ou None se indisponível.

        Extraído de `_load_sources` para poder ser chamado sozinho depois de uma
        carga de cache — é a parte que não pode ser guardada.
        """
        self._set_status("Baixando vento IFS…")
        try:
            with _cache_earthkit():
                ds = earthkit.data.from_source(
                    "ecmwf-open-data", param=["10u", "10v"], step=0, date=-1)
                ll    = ds.sel(shortName="10u")[0].to_latlon()
                return (ll["lat"][:, 0][::-1], ll["lon"][0, :],
                        ds.sel(shortName="10u")[0].to_numpy()[::-1, :],
                        ds.sel(shortName="10v")[0].to_numpy()[::-1, :])
        except Exception:
            self._set_status("Vento IFS indisponível — campo nulo")
            return None

    @staticmethod
    def _recorta_rapido_impl(gdf: gpd.GeoDataFrame, mg_poly):
        """Equivalente a `gpd.clip(gdf, MG)`, sem pagar o que não precisa.

        `gpd.clip` calcula a interseção geométrica de TODAS as feições contra o
        polígono de MG, que é uma multipolígono com dezenas de milhares de
        vértices. Medido: 183 s só para as duas malhas viárias, 74% de toda a
        inicialização.

        A observação que barateia isso: a esmagadora maioria dos segmentos está
        INTEIRAMENTE dentro de MG e não precisa ser cortada — basta ser mantida.
        Só quem cruza a fronteira exige interseção. Com o polígono "preparado"
        (índice interno do GEOS), os testes `contains`/`intersects` ficam
        baratos, e a interseção cara roda apenas nas poucas feições de borda.

        O resultado geométrico é o MESMO do `clip`: as de dentro passam intactas
        (como passariam), as de borda são cortadas igual, as de fora saem.
        """
        geoms = gdf.geometry.values
        if len(geoms) == 0:
            return gdf
        shapely.prepare(mg_poly)
        dentro = shapely.contains_properly(mg_poly, geoms)
        resto = ~dentro
        cruza = np.zeros(len(geoms), dtype=bool)
        if resto.any():
            cruza[resto] = shapely.intersects(mg_poly, geoms[resto])
        if not cruza.any():
            return gdf.iloc[dentro].copy()
        cortadas = gdf.iloc[cruza].copy()
        cortadas.geometry = shapely.intersection(mg_poly, geoms[cruza])
        cortadas = cortadas[~shapely.is_empty(cortadas.geometry.values)]
        return gpd.pd.concat([gdf.iloc[dentro], cortadas], ignore_index=True)

    @staticmethod
    def _segmentos_de(geoms) -> list:
        """Polilinhas -> lista de arrays (x, y), sem laço Python por geometria.

        `get_coordinates(..., return_index=True)` devolve tudo de uma vez e o
        corte por índice é feito em numpy; antes era um laço sobre ~100 mil
        geometrias, uma chamada ao GEOS de cada vez.
        """
        partes = shapely.get_parts(geoms)
        partes = partes[~shapely.is_empty(partes)]
        if len(partes) == 0:
            return []
        xy, idx = shapely.get_coordinates(partes, return_index=True)
        cortes = np.flatnonzero(np.diff(idx)) + 1
        return [a for a in np.split(xy, cortes) if len(a) >= 2]

    def _load_sources(self) -> None:
        """Lê e guarda as camadas independentes da resolução (uma única vez)."""
        self._set_status("Carregando limite de MG…")
        # bbox na leitura: o arquivo do IBGE traz as 27 UFs e só interessa
        # a janela de MG. O filtro fino (sigla == "MG") continua abaixo.
        estados = gpd.read_file(BC250_SHP,
                                bbox=(LON_W, LAT_S, LON_E, LAT_N))
        mg_gdf  = estados[estados["sigla"] == "MG"].copy()
        mg_poly = mg_gdf.geometry.union_all()
        self._mg_gdf  = gpd.GeoDataFrame(geometry=[mg_poly], crs="EPSG:4674")
        self._mg_poly = mg_poly

        # Limites municipais (todas as cidades de MG)
        self._set_status("Carregando limites municipais (cidades) de MG…")
        try:
            # 96 MB com os 5.570 municípios do Brasil; lê-se só a janela
            munis = gpd.read_file(MUNI_SHP,
                                  bbox=(LON_W, LAT_S, LON_E, LAT_N))
            geo = munis["geocodigo"].astype(str)
            munis_mg = munis[geo.str.startswith(MG_GEOCODE_PREFIX)].copy()
            if munis_mg.crs != self._mg_gdf.crs:
                munis_mg = munis_mg.to_crs(self._mg_gdf.crs)
            self._munis_gdf = munis_mg
        except Exception as exc:
            self._set_status(f"Limites municipais: {exc}")

        # Mancha urbana (contorno das cidades em si)
        self._set_status("Carregando manchas urbanas (cidades) de MG…")
        try:
            urb = gpd.read_file(URB_SHP, bbox=(LON_W, LAT_S, LON_E, LAT_N))
            if urb.crs != self._mg_gdf.crs:
                urb = urb.to_crs(self._mg_gdf.crs)
            self._urb_gdf = self._recorta_rapido_impl(urb, self._mg_poly)
        except Exception as exc:
            self._set_status(f"Manchas urbanas: {exc}")

        # Territórios de comunidades (indígenas, quilombolas, UCs, assentamentos)
        self._territorios = self._load_territorios(mg_poly)

        # Massas d'água
        self._set_status("Carregando massas d'água…")
        try:
            # 76 MB de massas d'água do Brasil; o .cx logo abaixo faz o
            # mesmo recorte, mas depois de ler tudo
            wdf = gpd.read_file(WATER_SHP,
                                bbox=(LON_W, LAT_S, LON_E, LAT_N))
            if wdf.crs != self._mg_gdf.crs:
                wdf = wdf.to_crs(self._mg_gdf.crs)
            wdf = wdf.cx[LON_W:LON_E, LAT_S:LAT_N]
            self._water_gdf = self._recorta_rapido_impl(wdf, self._mg_poly)
        except Exception as exc:
            self._set_status(f"Massas d'água: {exc}")

        # Rodovias (segmentos p/ desenho + grafo p/ roteamento + merge p/ veloc.)
        self._set_status("Carregando rodovias…")
        _roads_for_graph: list[gpd.GeoDataFrame] = []
        for shp, attr in [(ROAD_SHP, "_road_segs"), (ROAD2_SHP, "_road2_segs")]:
            try:
                # 61 MB por arquivo, malha viária do Brasil inteiro
                rdf = gpd.read_file(shp,
                                    bbox=(LON_W, LAT_S, LON_E, LAT_N))
                if rdf.crs != self._mg_gdf.crs:
                    rdf = rdf.to_crs(self._mg_gdf.crs)
                rdf = rdf.cx[LON_W:LON_E, LAT_S:LAT_N]
                rdf = self._recorta_rapido_impl(rdf, self._mg_poly)
                segs = self._segmentos_de(rdf.geometry.values)
                setattr(self, attr, segs)
                if attr == "_road_segs":
                    _roads_for_graph.append(rdf)
            except Exception as exc:
                self._set_status(f"Rodovias ({shp.name}): {exc}")

        self._roads_merged = (gpd.pd.concat(_roads_for_graph, ignore_index=True)
                              if _roads_for_graph else None)
        if _HAS_NX and self._roads_merged is not None:
            self._set_status("Construindo grafo de rodovias…")
            try:
                G, nodes_arr, tree = self._build_road_graph(self._roads_merged)
                self._road_graph     = G
                self._road_nodes_arr = nodes_arr
                self._road_tree      = tree
            except Exception as exc:
                self._set_status(f"Grafo: {exc}")

        # Vegetação → combustível (recortada p/ MG; o sjoin por hexágono é por grade)
        self._set_status("Carregando vegetação…")
        # Filtro espacial NA LEITURA: o shapefile do IBGE cobre o Brasil inteiro
        # (461 MB) e só interessa a janela de MG. O bbox é dado em graus, como o
        # CRS do arquivo (SIRGAS 2000), e o recorte fino por `clip` vem logo
        # abaixo — o resultado é o mesmo, com uma fração do tempo e da memória.
        veg = gpd.read_file(VEGE_SHP, bbox=(LON_W, LAT_S, LON_E, LAT_N))
        if veg.crs != self._mg_gdf.crs:
            veg = veg.to_crs(self._mg_gdf.crs)
        veg_mg = self._recorta_rapido_impl(veg, self._mg_poly).copy()
        veg_mg["fuel_id"] = veg_mg["legenda"].apply(assign_fuel)
        self._veg_mg = veg_mg

        # ── Grade populacional de 1 km do IBGE (BR1KM) ───────────────────────
        # Entra como OBJETIVO PRÓPRIO ("pessoas em risco"), não como peso de
        # proteção: o pré-projeto lista os dois como lacunas distintas de WUI, e
        # dissolver um no outro impediria reportar qualquer um deles.
        #
        # A célula de 1 km é MENOR que o hexágono (10,4 km² a 2 km), que é o que
        # torna a agregação por soma legítima. Com a grade de 5 km do IBGE seria
        # preciso repartir população por área, inventando distribuição dentro da
        # célula — justamente a suposição que destrói a noção de WUI.
        self._set_status("Carregando grade populacional (IBGE 1 km)…")
        self._pop_gdf = None
        try:
            pop = gpd.read_file(POP_IBGE / "BR1KM.shp",
                                bbox=(LON_W, LAT_S, LON_E, LAT_N))
            if pop.crs != self._mg_gdf.crs:
                pop = pop.to_crs(self._mg_gdf.crs)
            # o bbox de MG alcança SP, RJ, ES, BA e GO — 69,5 M de pessoas
            # contra os ~21 M de MG. Sem recorte, os hexágonos de fronteira
            # herdariam população de outro estado.
            self._pop_gdf = self._recorta_rapido_impl(pop, self._mg_poly)
        except Exception as exc:                          # noqa: BLE001
            self._set_status(f"Grade populacional indisponível: {exc}")

        # Campo de vento IFS (grade bruta; interpolada por grade no _build_grid)
        self._wind_grid = self._busca_vento()

        # DEM (grade bruta; interpolada por grade no _build_grid)
        self._set_status("Carregando DEM…")
        dem_data = np.load(DEM_CACHE, allow_pickle=True).item()
        self._dem_grid = (dem_data["lats"][:, 0][::-1],
                          dem_data["lons"][0, :],
                          dem_data["dem"][::-1, :])

    def _build_grid(self) -> None:
        """(Re)constrói tudo que depende da resolução (HEX_R atual).

        Mantém o núcleo Rothermel + Dijkstra: apenas gera uma nova grade de
        hexágonos e reprojeta combustível/vento/relevo/velocidade sobre ela."""
        mg_poly = self._mg_poly
        self._set_status(f"Gerando grade (raio ≈ {HEX_R * 111.32:.1f} km)…")

        # Centros de hexágonos
        lons_all, lats_all = [], []
        row_idx = 0
        lat = LAT_S - dy_hex
        while lat <= LAT_N + dy_hex:
            offset = (dx_hex / 2) if (row_idx % 2 == 1) else 0.0
            lon = LON_W - dx_hex + offset
            while lon <= LON_E + dx_hex:
                lons_all.append(lon)
                lats_all.append(lat)
                lon += dx_hex
            lat += dy_hex
            row_idx += 1
        lons_all = np.array(lons_all)
        lats_all = np.array(lats_all)

        try:
            inside = shapely.contains_xy(mg_poly, lons_all, lats_all)
        except AttributeError:
            from shapely.vectorized import contains as _vc
            inside = _vc(mg_poly, lons_all, lats_all)
        self._lons = lons_all[inside]
        self._lats = lats_all[inside]
        self._N    = len(self._lons)
        self._set_status(f"  {self._N} hexágonos dentro de MG")

        # KDTree e vizinhos (raio escala com HEX_R)
        self._hex_tree = cKDTree(np.column_stack([self._lons, self._lats]))
        dist_max = HEX_R * _sqrt3 * 1.08
        self._hex_neighbors = self._hex_tree.query_ball_point(
            np.column_stack([self._lons, self._lats]), r=dist_max)

        # Velocidade do efetivo por hexágono
        try:
            if self._roads_merged is not None:
                self._ff_speed = self._build_ff_speed(self._roads_merged)
            else:
                self._ff_speed = np.full(self._N, SPEED_OFFROAD_BASE)
        except Exception:
            self._ff_speed = np.full(self._N, SPEED_OFFROAD_BASE)

        # Vegetação → combustível por hexágono (sjoin)
        self._set_status("Atribuindo combustível por hexágono…")
        hex_pts = gpd.GeoDataFrame(
            {"hex_id": np.arange(self._N)},
            geometry=gpd.points_from_xy(self._lons, self._lats),
            crs="EPSG:4674",
        )
        joined = gpd.sjoin(
            hex_pts, self._veg_mg[["fuel_id", "geometry"]],
            how="left", predicate="within",
        )
        joined = joined[~joined.index.duplicated(keep="first")]
        fuel_ids = np.full(self._N, 2, dtype=np.int8)
        valid = joined["fuel_id"].notna()
        fuel_ids[joined.loc[valid, "hex_id"].values] = (
            joined.loc[valid, "fuel_id"].astype(int).values)
        self._fuel_ids = fuel_ids

        # Áreas protegidas (cidades + territórios/UCs)
        self._compute_protected_masks(hex_pts)

        # População por hexágono: SOMA das células de 1 km atribuídas a ele.
        # Numa grade hexagonal o centro mais próximo É o hexágono que contém o
        # ponto, então a consulta à KDTree equivale ao `sjoin` por contenção e
        # custa uma fração do tempo (1,2 M de células contra 59 mil hexágonos).
        self._node_pop = np.zeros(self._N, dtype=float)
        if getattr(self, "_pop_gdf", None) is not None and len(self._pop_gdf):
            self._set_status("Agregando população por hexágono…")
            cent = self._pop_gdf.geometry.representative_point()
            _, idx = self._hex_tree.query(
                np.column_stack([cent.x.values, cent.y.values]))
            self._node_pop = np.bincount(
                np.asarray(idx, dtype=int),
                weights=self._pop_gdf["TOTAL"].astype(float).values,
                minlength=self._N).astype(float)

        # Vento interpolado nos hexágonos
        pts_h = np.column_stack([self._lats, self._lons])
        if self._wind_grid is not None:
            lat_w, lon_w, u10, v10 = self._wind_grid
            mid = 0.4 * 196.85
            self._U_fpm = RegularGridInterpolator(
                (lat_w, lon_w), u10, bounds_error=False, fill_value=0)(pts_h) * mid
            self._V_fpm = RegularGridInterpolator(
                (lat_w, lon_w), v10, bounds_error=False, fill_value=0)(pts_h) * mid
        else:
            self._U_fpm = np.zeros(self._N)
            self._V_fpm = np.zeros(self._N)

        # Relevo interpolado nos hexágonos
        dl, dm, dem_arr = self._dem_grid
        self._elev = RegularGridInterpolator(
            (dl, dm), dem_arr, bounds_error=False, fill_value=0)(pts_h)

        # Arestas pré-computadas (CSR) p/ propagação vetorizada
        self._build_edges()

        # Pré-computar Rothermel por hexágono
        self._set_status("Pré-computando Rothermel…")
        self._precompute_rothermel_hex()

    def _load_territorios(self, mg_poly) -> list:
        """Carrega territórios (indígenas/comunidades) de TERRITORIOS_DIR.

        Procura, para cada spec, um arquivo TERRITORIOS_DIR/<nome-base>.* legível
        pelo GeoPandas; recorta para MG e devolve [(rótulo, cor, gdf), …]."""
        out: list = []
        if not TERRITORIOS_DIR.exists():
            self._set_status("Territórios: pasta 'territorios' não encontrada "
                             "(rode download_territorios.py)")
            return out
        mg_clip = gpd.GeoDataFrame(geometry=[mg_poly], crs=self._mg_gdf.crs)
        exts = (".gpkg", ".shp", ".geojson", ".json", ".gpkg.zip")
        for base, label, color in TERRITORIO_SPECS:
            path = next((p for ext in exts
                         for p in [TERRITORIOS_DIR / f"{base}{ext}"] if p.exists()),
                        None)
            if path is None:
                continue
            try:
                gdf = gpd.read_file(path)
                if gdf.crs is None:
                    gdf = gdf.set_crs(self._mg_gdf.crs)
                elif gdf.crs != self._mg_gdf.crs:
                    gdf = gdf.to_crs(self._mg_gdf.crs)
                gdf = gpd.clip(gdf, mg_clip)
                if not gdf.empty:
                    out.append((label, color, gdf))
                    self._set_status(f"  {label}: {len(gdf)} polígono(s)")
            except Exception as exc:
                self._set_status(f"Territórios ({base}): {exc}")
        return out

    def _compute_protected_masks(self, hex_pts: gpd.GeoDataFrame) -> None:
        """Marca hexágonos que caem dentro de áreas a proteger do fogo.

        Protegidos = manchas urbanas (cidades) + territórios de comunidades e
        unidades de conservação. Preenche self._protected_urb/_terr/_mask
        (vetores booleanos de tamanho N)."""
        N = self._N
        urb_mask  = np.zeros(N, dtype=bool)
        terr_mask = np.zeros(N, dtype=bool)

        def _mark(gdf) -> np.ndarray:
            m = np.zeros(N, dtype=bool)
            if gdf is None or gdf.empty:
                return m
            try:
                g = gdf[["geometry"]].copy()
                if g.crs != hex_pts.crs:
                    g = g.to_crs(hex_pts.crs)
                j = gpd.sjoin(hex_pts, g, how="inner", predicate="within")
                m[j["hex_id"].values] = True
            except Exception:
                pass
            return m

        urb_mask = _mark(self._urb_gdf)
        for _label, _color, gdf in self._territorios:
            terr_mask |= _mark(gdf)

        self._protected_urb  = urb_mask
        self._protected_terr = terr_mask
        self._protected_mask = urb_mask | terr_mask
        self._set_status(
            f"  Áreas protegidas: {int(urb_mask.sum())} hex urbanos, "
            f"{int(terr_mask.sum())} hex de territórios/UCs")

    def _draw_territorios(self, ax, lw_fill=0.5, alpha_fill=0.12, lw_edge=0.6,
                          clip_box=None, record=False) -> None:
        """Desenha territórios como preenchimento translúcido + borda colorida.

        Se record=True, guarda os artistas em self._layer_artists['terr'] para
        permitir mostrar/esconder a camada."""
        if not self._territorios:
            return
        from shapely.geometry import box as _box
        for label, color, gdf in self._territorios:
            g = gdf
            if clip_box is not None:
                try:
                    g = gpd.clip(gdf, _box(*clip_box))
                except Exception:
                    g = gdf
                if g.empty:
                    continue
            try:
                n0 = len(ax.collections)
                g.plot(ax=ax, facecolor=color, edgecolor=color,
                       linewidth=lw_fill, alpha=alpha_fill, zorder=7)
                g.boundary.plot(ax=ax, color=color, linewidth=lw_edge,
                                alpha=0.85, zorder=9)
                if record:
                    self._layer_artists["terr"].extend(ax.collections[n0:])
            except Exception:
                pass

    def _precompute_rothermel_hex(self) -> None:
        """Precomputa parâmetros Rothermel independentes da umidade por hexágono."""
        N    = self._N
        fuel = self._fuel_ids
        S_T  = 0.0555

        def arr(idx):
            out = np.zeros(N, dtype=np.float64)
            for fid, params in FUEL_PARAMS.items():
                out[fuel == fid] = params[idx]
            return out

        sigma_g = arr(0); w0_g  = arr(1); delta_g = arr(2)
        Mx_g    = arr(3); h_g   = arr(4); Se_g    = arr(5)
        rho_p_g = arr(6); Mf_base = arr(7)

        comb = fuel > 0
        _sig = np.where(comb, sigma_g, 1.0)
        w0_net = w0_g * (1.0 - S_T)

        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            rho_b   = np.where(delta_g > 0, w0_g / delta_g, 0.0)
            beta    = np.where(rho_p_g > 0, rho_b / rho_p_g, 0.0)
            beta_op = 3.348 * _sig**(-0.8189)
            ratio   = np.clip(np.where(comb, beta / np.maximum(beta_op, 1e-12), 0),
                              1e-9, 10.0)
            Gmax    = _sig**1.5 / (495 + 0.0594 * _sig**1.5)
            A       = 133 * _sig**(-0.7913)
            Gamma   = Gmax * ratio**A * np.exp(np.clip(A * (1 - ratio), -50, 50))
            eta_S   = np.where(comb & (Se_g > 0), 0.174 * Se_g**(-0.19), 0.0)
            I_R_pre = Gamma * w0_net * h_g * eta_S
            xi_exp  = np.clip((0.792 + 0.681*np.sqrt(_sig)) * (beta + 0.1), -50, 50)
            xi      = np.exp(xi_exp) / (192 + 0.2595 * _sig)
            eps     = np.exp(-138 / _sig)
            C_w     = 7.47 * np.exp(-0.133 * _sig**0.55)
            B_w     = 0.02526 * _sig**0.54
            E_w     = 0.715 * np.exp(-3.59e-4 * _sig)

        self._hex_precomp = dict(
            comb=comb, rho_b=rho_b, beta=beta, ratio=ratio,
            I_R_pre=I_R_pre, xi=xi, eps=eps,
            C_w=C_w, B_w=B_w, E_w=E_w,
            Mx_g=Mx_g, Mf_base=Mf_base,
        )

    def _build_fire_adj(
        self,
        moist_mult: float,
        U_fpm: np.ndarray | None = None,
        V_fpm: np.ndarray | None = None,
        wind_mult: float = 1.0,
        ros_mult: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Grafo de fogo (CSR) com ROS direcional de Rothermel — totalmente
        vetorizado sobre as arestas pré-computadas (self._e_*), viável em grades
        muito finas. Devolve (indptr, indices, weights) p/ dijkstra_csr.

        wind_mult amplifica o vento e ros_mult escala a taxa final (severidade)."""
        U = U_fpm if U_fpm is not None else self._U_fpm
        V = V_fpm if V_fpm is not None else self._V_fpm
        if wind_mult != 1.0:
            U = U * wind_mult
            V = V * wind_mult
        p = self._hex_precomp

        # R0 por hexágono (ft/min), aplicando ajuste de umidade
        Mf    = p["Mf_base"] * moist_mult
        r_m   = np.clip(np.where(p["Mx_g"] > 0, Mf / p["Mx_g"], 1.0), 0.0, 1.0)
        eta_M = np.maximum(1 - 2.59*r_m + 5.11*r_m**2 - 3.52*r_m**3, 0.0)
        Q_ig  = 250.0 + 1116.0 * Mf
        denom = p["rho_b"] * p["eps"] * Q_ig
        R0 = np.where(p["comb"] & (denom > 0),
                      p["I_R_pre"] * eta_M * p["xi"] / denom,
                      0.0)  # ft/min

        src, dst = self._e_src, self._e_dst
        dist     = self._e_dist
        # Vento projetado na direção da aresta (só componente a favor)
        ws_dir = np.maximum(0.0, U[src] * self._e_hatx + V[src] * self._e_haty)
        rat_s, beta_s = p["ratio"][src], p["beta"][src]
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            phi_w = np.where(
                (ws_dir > 0) & (rat_s > 0),
                np.minimum(p["C_w"][src] * ws_dir ** p["B_w"][src]
                           * rat_s ** (-p["E_w"][src]), 500.0), 0.0)
            tan = self._e_tan
            phi_s = np.where(
                (tan > 0) & (beta_s > 0),
                np.minimum(5.275 * beta_s ** (-0.3) * tan ** 2, 500.0), 0.0)
            R_m = R0[src] * (1.0 + phi_w + phi_s) * 0.3048 * ros_mult

        valid = p["comb"][src] & (R0[src] > 0) & (R_m > 1e-6)
        weights = np.where(valid, dist / np.maximum(R_m, 1e-12), np.inf)
        return self._e_indptr, dst, weights

    def _build_ff_speed(self, roads_gdf: gpd.GeoDataFrame) -> np.ndarray:
        """Velocidade do efetivo por hexágono [m/min]: rodoviário vs. campo."""
        speed = np.full(self._N, SPEED_OFFROAD_BASE)
        try:
            road_coords = shapely.get_coordinates(
                shapely.get_parts(roads_gdf.geometry.values))
            road_tree = cKDTree(road_coords)
            hex_pts = np.column_stack([self._lons, self._lats])
            d, _ = road_tree.query(hex_pts, workers=-1)
            near_road = d < (HEX_R * _sqrt3 * 0.7)
            speed[near_road] = SPEED_ROAD_BASE
        except Exception:
            pass
        return speed

    def _build_ff_adj(self, speed_mult: float = 1.0
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Grafo de deslocamento do efetivo (CSR), vetorizado sobre as arestas."""
        spd = np.maximum(self._ff_speed * speed_mult, 1.0)
        weights = self._e_dist / spd[self._e_src]
        return self._e_indptr, self._e_dst, weights

    def _build_edges(self) -> None:
        """Pré-computa as arestas da grade (geometria fixa) em formato CSR.

        Achata a lista de vizinhos em vetores (origem, destino) ordenados por
        origem; guarda distância, direção unitária e tangente do declive. Fogo e
        efetivo reaproveitam isto, recalculando só os pesos por simulação."""
        N  = self._N
        nb = self._hex_neighbors
        counts = np.array([len(x) for x in nb], dtype=np.int64)
        src = np.repeat(np.arange(N, dtype=np.int64), counts)
        dst = np.fromiter((j for x in nb for j in x),
                          dtype=np.int64, count=int(counts.sum()))
        m = src != dst
        src, dst = src[m], dst[m]
        dxl = (self._lons[dst] - self._lons[src]) * m_per_lon
        dyl = (self._lats[dst] - self._lats[src]) * m_per_lat
        dist = np.hypot(dxl, dyl)
        m2 = dist >= 0.1
        src, dst, dxl, dyl, dist = src[m2], dst[m2], dxl[m2], dyl[m2], dist[m2]
        hatx, haty = dxl / dist, dyl / dist
        tan = (self._elev[dst] - self._elev[src]) / dist
        order = np.argsort(src, kind="stable")
        self._e_src  = src[order]
        self._e_dst  = dst[order]
        self._e_dist = dist[order]
        self._e_hatx = hatx[order]
        self._e_haty = haty[order]
        self._e_tan  = tan[order]
        self._e_indptr = np.searchsorted(
            self._e_src, np.arange(N + 1)).astype(np.int64)

    @staticmethod
    def _build_road_graph(roads_gdf: gpd.GeoDataFrame):
        G   = _nx.Graph()
        tol = 3
        name_col = next(
            (c for c in ("sigla", "nome", "nm_titulo", "ds_ident")
             if c in roads_gdf.columns), None)
        roads_exp = roads_gdf.explode(index_parts=False)
        geoms = roads_exp.geometry.values
        names_raw = (roads_exp[name_col].fillna("").astype(str).values
                     if name_col else np.full(len(geoms), "", dtype=object))
        valid     = ~shapely.is_empty(geoms)
        geoms     = geoms[valid]
        names_raw = names_raw[valid]

        for geom, raw_name in zip(geoms, names_raw):
            road_name = raw_name.strip() if raw_name not in ("", "nan", "None") else ""
            coords = shapely.get_coordinates(geom)
            if len(coords) < 2:
                continue
            for k in range(len(coords) - 1):
                x1 = round(float(coords[k,   0]), tol)
                y1 = round(float(coords[k,   1]), tol)
                x2 = round(float(coords[k+1, 0]), tol)
                y2 = round(float(coords[k+1, 1]), tol)
                if (x1, y1) == (x2, y2):
                    continue
                dlat   = (y2 - y1) * 111_320
                dlon   = (x2 - x1) * 111_320 * np.cos(np.radians((y1 + y2) / 2))
                dist_m = np.hypot(dlat, dlon)
                if dist_m < 1:
                    continue
                if G.has_edge((x1, y1), (x2, y2)):
                    existing = G[(x1, y1)][(x2, y2)].get("name", "")
                    if road_name and not existing:
                        G[(x1, y1)][(x2, y2)]["name"] = road_name
                else:
                    G.add_edge((x1, y1), (x2, y2),
                               weight=dist_m / SPEED_ROAD_BASE,
                               dist=dist_m, name=road_name)
        if len(G.nodes) == 0:
            return None, None, None
        nodes_arr = np.array(list(G.nodes))
        tree = cKDTree(nodes_arr)
        return G, nodes_arr, tree

    def _road_network_path(
        self,
        sta_lon: float, sta_lat: float,
        fire_lon: float, fire_lat: float,
    ) -> tuple | None:
        G, nodes_arr, tree = self._road_graph, self._road_nodes_arr, self._road_tree
        if G is None or tree is None:
            return None

        def offroad_t(lon1, lat1, lon2, lat2) -> float:
            dlat = (lat2 - lat1) * 111_320
            dlon = (lon2 - lon1) * 111_320 * np.cos(np.radians((lat1 + lat2) / 2))
            return np.hypot(dlat, dlon) / SPEED_OFFROAD_BASE

        _, i_sta  = tree.query([sta_lon,  sta_lat])
        _, i_fire = tree.query([fire_lon, fire_lat])
        sta_node  = tuple(nodes_arr[i_sta])
        fire_node = tuple(nodes_arr[i_fire])

        t_entry = offroad_t(sta_lon, sta_lat, sta_node[0], sta_node[1])
        t_exit  = offroad_t(fire_node[0], fire_node[1], fire_lon, fire_lat)

        try:
            nx_path = _nx.dijkstra_path(G, sta_node, fire_node, weight="weight")
        except (_nx.NetworkXNoPath, _nx.NodeNotFound):
            return None

        road_times: list[float] = [0.0]
        per_seg_names: list[str] = [""]
        for k in range(1, len(nx_path)):
            edge = G[nx_path[k-1]][nx_path[k]]
            road_times.append(road_times[-1] + edge["weight"])
            per_seg_names.append(edge.get("name", ""))
        per_seg_names.append("")

        seen: set[str] = set()
        road_names_unique: list[str] = []
        for n in per_seg_names:
            if n and n not in seen:
                seen.add(n); road_names_unique.append(n)

        path_geo   = [(sta_lon, sta_lat)] + list(nx_path) + [(fire_lon, fire_lat)]
        path_times = ([0.0] +
                      [t_entry + rt for rt in road_times] +
                      [t_entry + road_times[-1] + t_exit])
        return path_geo, path_times, road_names_unique, per_seg_names

    # ── Dados prontos ─────────────────────────────────────────────────────────
    def _on_data_ready(self) -> None:
        # Vértices de todos os hexágonos
        self._all_verts = [_hex_verts(self._lons[i], self._lats[i], HEX_R)
                           for i in range(self._N)]
        # Cores base (por combustível)
        self._face_colors_base = np.zeros((self._N, 4), dtype=np.float32)
        for i in range(self._N):
            fid = int(self._fuel_ids[i])
            self._face_colors_base[i] = mcolors.to_rgba(
                FUEL_COLORS.get(fid, "#888888"), alpha=0.55)

        self._draw_base()
        self._set_status("Pronto. Posicione o fogo e clique em Executar.")
        self._run_btn.config(state=tk.NORMAL)

    # ── Mapa base ─────────────────────────────────────────────────────────────
    def _draw_base(self) -> None:
        ax = self._ax
        ax.clear()
        ax.set_facecolor("#f5f0e8")
        for _k in self._layer_artists:
            self._layer_artists[_k] = []

        self._mg_gdf.plot(ax=ax, color="#f5f0e8", edgecolor="#333333",
                          lw=1.0, zorder=1)

        if self._water_gdf is not None and not self._water_gdf.empty:
            self._water_gdf.plot(ax=ax, color="#1a78c2", edgecolor="#1a78c2",
                                 linewidth=0.3, alpha=0.55, zorder=2)

        if self._road_segs:
            ax.add_collection(LineCollection(
                self._road_segs, colors="#c47a00", linewidths=0.65,
                alpha=0.85, zorder=4))
        if self._road2_segs:
            ax.add_collection(LineCollection(
                self._road2_segs, colors="#e8a000", linewidths=0.45,
                alpha=0.70, zorder=3))

        for classe, color in ICON_COLORS.items():
            lats = [c[3] for c in CIDADES if c[2] == classe]
            lons = [c[4] for c in CIDADES if c[2] == classe]
            if lats:
                ax.scatter(lons, lats, c=color, s=15, marker="^",
                           edgecolors="white", linewidths=0.3, zorder=5, alpha=0.85)

        ax.set_xlim(LON_W, LON_E)
        ax.set_ylim(LAT_S, LAT_N)
        ax.set_xlabel("Longitude", fontsize=8, color=FG_DIM)
        ax.set_ylabel("Latitude",  fontsize=8, color=FG_DIM)
        ax.tick_params(colors=FG_DIM, labelsize=7)
        for spine in ax.spines.values():
            spine.set_color(FG_DIM)
        ax.set_facecolor("#f5f0e8")

        # Grade hexagonal — combustível (background)
        self._hex_coll = PolyCollection(
            self._all_verts,
            facecolors=self._face_colors_base.copy(),
            edgecolors="white",
            linewidths=0.18,
            zorder=3,
        )
        ax.add_collection(self._hex_coll)

        # Mancha urbana das cidades (alvo a proteger do fogo)
        if self._urb_gdf is not None and not self._urb_gdf.empty:
            n0 = len(ax.collections)
            self._urb_gdf.plot(ax=ax, facecolor="#bdc3c7", edgecolor="#2c3e50",
                               linewidth=0.5, alpha=0.85, zorder=8)
            self._layer_artists["urb"].extend(ax.collections[n0:])

        # Limites municipais (território) por cima da grade
        if self._munis_gdf is not None and not self._munis_gdf.empty:
            n0 = len(ax.collections)
            self._munis_gdf.boundary.plot(
                ax=ax, color="#555555", linewidth=0.35, alpha=0.55, zorder=8)
            self._layer_artists["munis"].extend(ax.collections[n0:])

        # Territórios de comunidades
        self._draw_territorios(ax, lw_fill=0.4, alpha_fill=0.12, lw_edge=0.7,
                               record=True)

        # Contorno MG por cima
        self._mg_gdf.plot(ax=ax, color="none", edgecolor="#222222", lw=1.3, zorder=10)

        # Marcadores reutilizáveis
        self._marker_sta, = ax.plot([], [], "bs", ms=10, zorder=11,
                                    markeredgecolor="white", markeredgewidth=0.5)
        # Ignição no topo (zorder alto) p/ não ser escondida pelos marcadores
        self._marker_ign, = ax.plot([], [], "*", color="red", ms=18, zorder=30,
                                    markeredgecolor="white", markeredgewidth=1.0)
        self._marker_ff,  = ax.plot([], [], "o", color="#00bfff", ms=9, zorder=13,
                                    markeredgecolor="white", markeredgewidth=0.5)
        self._path_artist, = ax.plot([], [], "-", color="#00bfff", lw=1.5,
                                      alpha=0.8, zorder=6)
        self._contain_pt,  = ax.plot([], [], "D", color="lime", ms=10, zorder=14,
                                      markeredgecolor="white", markeredgewidth=0.7)

        self._add_legend()
        ax.set_title(
            "Simulação de Propagação de Incêndio — Grade Hexagonal — Minas Gerais  |  CBMMG",
            fontsize=11, fontweight="bold", color="#111111", pad=7)

        # ── Inset de detalhe ──────────────────────────────────────────────────
        axz = ax.inset_axes([0.60, 0.03, 0.38, 0.44])
        axz.set_facecolor("#f5f0e8")
        axz.set_visible(False)
        axz.set_zorder(10)
        self._ax_zoom = axz

        self._mg_gdf.plot(ax=axz, color="#f5f0e8", edgecolor="#333333",
                          lw=0.8, zorder=1)
        if self._water_gdf is not None and not self._water_gdf.empty:
            self._water_gdf.plot(ax=axz, color="#1a78c2", edgecolor="#1a78c2",
                                 linewidth=0.3, alpha=0.55, zorder=2)
        if self._road_segs:
            axz.add_collection(LineCollection(
                self._road_segs, colors="#c47a00", linewidths=0.9, alpha=0.85, zorder=4))
        if self._road2_segs:
            axz.add_collection(LineCollection(
                self._road2_segs, colors="#e8a000", linewidths=0.6, alpha=0.70, zorder=3))
        for classe, clr in ICON_COLORS.items():
            lts = [c[3] for c in CIDADES if c[2] == classe]
            lns = [c[4] for c in CIDADES if c[2] == classe]
            if lts:
                axz.scatter(lns, lts, c=clr, s=10, marker="^",
                            edgecolors="white", linewidths=0.2, zorder=5, alpha=0.85)
        self._mg_gdf.plot(ax=axz, color="none", edgecolor="#222222", lw=1.0, zorder=10)

        self._hex_coll_zoom = PolyCollection(
            self._all_verts,
            facecolors=self._face_colors_base.copy(),
            edgecolors="white",
            linewidths=0.18,
            zorder=3,
        )
        axz.add_collection(self._hex_coll_zoom)

        if self._urb_gdf is not None and not self._urb_gdf.empty:
            n0 = len(axz.collections)
            self._urb_gdf.plot(ax=axz, facecolor="#bdc3c7", edgecolor="#2c3e50",
                               linewidth=0.7, alpha=0.85, zorder=8)
            self._layer_artists["urb"].extend(axz.collections[n0:])

        if self._munis_gdf is not None and not self._munis_gdf.empty:
            n0 = len(axz.collections)
            self._munis_gdf.boundary.plot(
                ax=axz, color="#555555", linewidth=0.6, alpha=0.7, zorder=8)
            self._layer_artists["munis"].extend(axz.collections[n0:])

        self._draw_territorios(axz, lw_fill=0.5, alpha_fill=0.15, lw_edge=1.0,
                               record=True)

        self._marker_sta_zoom,  = axz.plot([], [], "bs", ms=8,  zorder=11,
                                            markeredgecolor="white", markeredgewidth=0.5)
        self._marker_ff_zoom,   = axz.plot([], [], "o", color="#00bfff", ms=9, zorder=13,
                                            markeredgecolor="white", markeredgewidth=0.5)
        self._path_artist_zoom, = axz.plot([], [], "-", color="#00bfff", lw=1.5,
                                            alpha=0.85, zorder=6)
        self._contain_pt_zoom,  = axz.plot([], [], "D", color="lime", ms=8, zorder=14,
                                            markeredgecolor="white", markeredgewidth=0.7)
        # Ignição com o maior zorder: nunca escondida pelos diamantes/quadrados
        self._marker_ign_zoom,  = axz.plot([], [], "*", color="red", ms=20, zorder=30,
                                            markeredgecolor="white", markeredgewidth=1.1)
        axz.tick_params(labelsize=5, colors=FG_DIM)
        for sp in axz.spines.values():
            sp.set_color("#aaaaaa")
            sp.set_linewidth(1.2)

        self._apply_layer_visibility()
        self._fig.tight_layout(pad=0.5)
        self._canvas.draw()

    def _apply_layer_visibility(self) -> None:
        """Aplica o estado dos checkboxes de CAMADAS aos artistas desenhados."""
        layer_vars = getattr(self, "_layer_vars", {})
        for name, artists in self._layer_artists.items():
            vis = layer_vars[name].get() if name in layer_vars else True
            for a in artists:
                a.set_visible(vis)

    def _toggle_layer(self, name: str) -> None:
        """Mostra/esconde uma camada (cidades, limites municipais, territórios)."""
        vis = self._layer_vars[name].get()
        for a in self._layer_artists.get(name, []):
            a.set_visible(vis)
        self._canvas.draw_idle()

    def _add_legend(self) -> None:
        ax = self._ax
        handles = [
            mpatches.Patch(facecolor="#aa0000", alpha=0.75, label="Área queimada"),
            mpatches.Patch(facecolor="#ff8800", alpha=0.9,  label="Frente ativa"),
            mlines.Line2D([], [], color="#00bfff", lw=1.5,   label="Rota de ataque (1ª guarn.)"),
            mlines.Line2D([], [], color="#ff4fd8", lw=1.5,   label="Guarnição de reforço"),
            mlines.Line2D([], [], color="#ff4fd8", lw=1.5, ls="--", label="Guarnição de defesa"),
            mlines.Line2D([], [], color="red",    marker="*", ms=10, ls="",
                          label="Ignição"),
            mlines.Line2D([], [], color="blue",   marker="s", ms=8,  ls="",
                          label="Posto(s) despachado(s)"),
            mlines.Line2D([], [], color="lime",   marker="D", ms=8,  ls="",
                          label="Ponto de contenção"),
            mpatches.Patch(facecolor="#00bfff", alpha=0.20, edgecolor="#00bfff",
                           label="Área de supressão (cresce c/ o tempo)"),
            mpatches.Patch(facecolor="#1a5ac0", alpha=0.85,
                           label="Linha de contenção (bloqueia o fogo)"),
            mlines.Line2D([], [], color="#c47a00", lw=1.5,   label="Rodovias"),
            mpatches.Patch(facecolor="#bdc3c7", edgecolor="#2c3e50",
                           label="Cidade (área urbana)"),
            mlines.Line2D([], [], color="#555555", lw=1.0,   label="Limite municipal"),
            mpatches.Patch(facecolor="#1a78c2",   alpha=0.55, label="Massa d'água"),
        ]
        for label, color, _gdf in self._territorios:
            handles.append(mpatches.Patch(facecolor=color, edgecolor=color,
                                          alpha=0.45, label=label))
        ax.legend(handles=handles, loc="lower left", fontsize=6.5,
                  framealpha=0.9, edgecolor="#888", labelspacing=0.35)

    # ── Colocação do fogo ─────────────────────────────────────────────────────
    def _on_map_click(self, event) -> None:
        if not self._data_ready or event.inaxes != self._ax:
            return
        lon_c, lat_c = event.xdata, event.ydata
        _, idx = self._hex_tree.query([lon_c, lat_c])
        dist_deg = np.hypot(self._lons[idx] - lon_c, self._lats[idx] - lat_c)
        if dist_deg >= HEX_R * 1.5:
            return
        idx = int(idx)
        n_max = int(self._nfoci_var.get())
        # Começa um novo conjunto se já há simulação pronta ou já atingiu o teto
        if self._sim_ready or not self._ignition_idxs or \
                len(self._ignition_idxs) >= n_max:
            foci = [idx]
        elif idx in self._ignition_idxs:
            foci = self._ignition_idxs
        else:
            foci = self._ignition_idxs + [idx]
        self._set_ignitions(foci)

    def _random_fire(self) -> None:
        if not self._data_ready:
            return
        comb = np.where(self._fuel_ids > 0)[0]
        if len(comb) == 0:
            return
        k = min(int(self._nfoci_var.get()), len(comb))
        foci = np.random.choice(comb, size=k, replace=False)
        self._set_ignitions([int(i) for i in foci])

    def _set_ignitions(self, idxs: list[int]) -> None:
        """Define o conjunto de focos de ignição (1 ou vários)."""
        idxs = list(dict.fromkeys(int(i) for i in idxs))   # remove duplicados
        if not idxs:
            return
        self._ignition_idxs = idxs
        self._ignition_idx  = idxs[0]   # compatibilidade com código legado
        lons_f = [float(self._lons[i]) for i in idxs]
        lats_f = [float(self._lats[i]) for i in idxs]

        # Posto mais próximo do 1º foco (referência de visualização)
        d2 = (STA_LATS - lats_f[0])**2 + (STA_LONS - lons_f[0])**2
        self._station_idx = int(np.argmin(d2))
        s = CIDADES[self._station_idx]

        self._marker_ign.set_data(lons_f, lats_f)
        self._marker_sta.set_data([s[4]], [s[3]])
        self._path_artist.set_data([], [])
        self._marker_ff.set_data([], [])
        self._contain_pt.set_data([], [])
        self._clear_unit_artists()
        self._units = []

        self._fire_time = self._ff_time = None
        self._controlled = None
        self._fire_time_free = None
        self._path_geo  = []
        self._path_times = []
        self._sim_ready  = False
        self._clear_zoom()
        self._reset_anim()

        if len(idxs) == 1:
            fuel_name = FUEL_NAMES.get(int(self._fuel_ids[idxs[0]]), "?")
            self._stats_var.set(
                f"1 foco: ({lats_f[0]:.3f}°, {lons_f[0]:.3f}°)\n"
                f"Combustível: {fuel_name}\n"
                f"Posto + próx.: {s[1]}\n"
                "Clique em Executar para simular."
            )
            self._set_status(f"Fogo em ({lats_f[0]:.2f}, {lons_f[0]:.2f}).")
        else:
            self._stats_var.set(
                f"{len(idxs)} focos posicionados.\n"
                "Guarnições serão despachadas e\n"
                "reaproveitadas entre os focos.\n"
                "Clique em Executar para simular."
            )
            self._set_status(f"{len(idxs)} focos posicionados.")
        self._canvas.draw_idle()

    # Alias retrocompatível (1 foco)
    def _set_ignition(self, idx: int) -> None:
        self._set_ignitions([idx])

    def _on_severity_change(self, _value=None) -> None:
        """Aplica o cenário de severidade escolhido (ignições mais drásticas)."""
        name = self._severity_var.get()
        moist, wind, ros = FIRE_SEVERITY.get(name, (1.0, 1.0, 1.0))
        self._moist_var.set(moist)
        if hasattr(self, "_moist_lbl"):
            self._moist_lbl.config(text=f"{moist:.1f}")
        self._wind_mult = wind
        self._ros_mult  = ros
        self._set_status(
            f"Cenário: {name}  (umidade ×{moist}, vento ×{wind}, ROS ×{ros})")

    def _on_resolution_change(self, _value=None) -> None:
        """Regenera a grade na resolução escolhida (mantém Rothermel+Dijkstra)."""
        if not self._data_ready:
            return
        hex_r = RESOLUTIONS.get(self._res_var.get(), 0.045)
        if abs(hex_r - HEX_R) < 1e-9:
            return
        # Bloqueia a UI enquanto reconstrói (fontes já estão em cache)
        self._data_ready = False
        self._running    = False
        self._sim_ready  = False
        self._run_btn.config(state=tk.DISABLED)
        self._play_btn.config(state=tk.DISABLED)
        set_hex_resolution(hex_r)
        threading.Thread(target=self._rebuild_grid_thread, daemon=True).start()

    def _rebuild_grid_thread(self) -> None:
        from wildfire.core import grade_cache as GC
        try:
            # Trocar de resolução também consulta o cache: cada resolução tem o
            # seu, e voltar a uma já usada passa a ser instantâneo.
            rotulo = self._res_var.get()
            vento = getattr(self, "_wind_grid", None)
            dt = GC.carregar(self, rotulo)
            if dt is not None:
                self._set_status(f"Grade do cache ({dt:.1f}s) — "
                                 f"{self._N} hexágonos")
                GC.aplicar_vento(self, vento)
            else:
                self._build_grid()
                try:
                    GC.salvar(self, rotulo)
                except Exception as exc:                    # noqa: BLE001
                    self._set_status(f"Cache não gravado: {exc}")
            # instâncias de [EA] são por resolução: a grade mudou, o cache delas
            # não vale mais
            self._ea_inst_cache = {}
            # A grade mudou: invalida a ignição/simulação anteriores
            self._ignition_idx = None
            self._ignition_idxs = []
            self._station_idx  = None
            self._units        = []
            self._fire_time    = None
            self._sim_ready    = False
            self._data_ready   = True
            self.root.after(0, self._on_data_ready)
            self.root.after(0, lambda: self._stats_var.set("—"))
        except Exception as exc:
            self.root.after(0, lambda: self._set_status(f"Erro (resolução): {exc}"))

    # ── Simulação ─────────────────────────────────────────────────────────────
    def _run_simulation(self) -> None:
        if not self._data_ready or not self._ignition_idxs:
            self._set_status("Posicione o(s) foco(s) primeiro.")
            return
        self._run_btn.config(state=tk.DISABLED)
        self._set_status("Executando Dijkstra hexagonal…")
        # Relógio no próprio botão: a simulação pode levar de 1 s a mais de um
        # minuto (recorte da instância + orçamento da meta-heurística), e um
        # botão apenas acinzentado não distingue "calculando" de "travado".
        self._t_inicio_sim = time.perf_counter()
        self._etapa_sim = "preparando"
        self._tique_execucao()
        threading.Thread(target=self._compute_sim_guardado,
                         daemon=True).start()

    def _tique_execucao(self) -> None:
        """Atualiza o botão a cada 0,25 s enquanto a simulação corre."""
        if getattr(self, "_t_inicio_sim", None) is None:
            return
        s = time.perf_counter() - self._t_inicio_sim
        giro = "|/-\\"[int(s * 4) % 4]
        self._run_btn.config(text=f"{giro}  {self._etapa_sim}…  {s:4.1f}s")
        self._tique_id = self.root.after(250, self._tique_execucao)

    def _para_relogio(self) -> None:
        tid = getattr(self, "_tique_id", None)
        if tid is not None:
            try:
                self.root.after_cancel(tid)
            except Exception:
                pass
            self._tique_id = None
        self._t_inicio_sim = None
        self._run_btn.config(text="▶  Executar simulação")

    def _compute_sim_guardado(self) -> None:
        """Roda a simulação deixando QUALQUER falha visível.

        Sem isto, uma exceção mata a thread em silêncio: `_on_sim_done` nunca é
        chamado, o botão fica desabilitado para sempre e a janela parece apenas
        "travada", sem dizer o que houve. Foi exatamente assim que uma falha do
        despacho se manifestou.
        """
        try:
            self._compute_sim()
        except Exception as exc:                       # noqa: BLE001
            import traceback
            traceback.print_exc()
            msg = f"{type(exc).__name__}: {exc}"
            self.root.after(0, self._on_sim_failed, msg)

    def _progresso_sim(self, msg: str) -> None:
        """Mensagem da ponte -> barra de status E rótulo do relógio."""
        curto = msg.split("(")[0].strip().rstrip(".…")
        self._etapa_sim = (curto[:28] + "…") if len(curto) > 29 else curto
        self._set_status(msg)

    def _on_sim_failed(self, msg: str) -> None:
        self._sim_ready = False
        self._para_relogio()
        self._run_btn.config(state=tk.NORMAL)
        self._set_status(f"Falha na simulação — {msg}")
        try:
            self._stats_var.set(f"FALHA\n{msg}\n\n"
                                "Detalhe completo no terminal.")
        except Exception:
            pass

    def _compute_sim(self) -> None:
        ign_idxs = list(self._ignition_idxs)
        s        = CIDADES[self._station_idx]
        sta_lat, sta_lon = s[3], s[4]
        _, sta_hex_idx = self._hex_tree.query([sta_lon, sta_lat])
        self._sta_hex_idx = int(sta_hex_idx)

        # Propagação do fogo — multi-fonte (todos os focos partem em t=0)
        fire_csr  = self._build_fire_adj(
            self._moist_var.get(),
            wind_mult=self._wind_mult, ros_mult=self._ros_mult)
        fire_time = dijkstra_csr_multi(*fire_csr, ign_idxs, self._N)

        # Dijkstra do efetivo (para visualização da área protegida)
        ff_csr  = self._build_ff_adj(self._speed_var.get())
        ff_time = dijkstra_csr(*ff_csr, self._sta_hex_idx, self._N)

        # Instante em que o fogo atinge a 1ª área protegida (cidade / território)
        def _threat_time(mask) -> float:
            if mask is not None and mask.any():
                tt = fire_time[mask]
                tt = tt[np.isfinite(tt)]
                return float(tt.min()) if len(tt) else np.inf
            return np.inf
        t_urb  = _threat_time(self._protected_urb)
        t_terr = _threat_time(self._protected_terr)
        self._T_threat = min(t_urb, t_terr)
        if not np.isfinite(self._T_threat):
            self._threat_kind = ""
        else:
            self._threat_kind = "cidade" if t_urb <= t_terr else "território/UC"

        # ── Despacho: ATAQUE ESTENDIDO [EA] ───────────────────────────────────
        # O despacho é o do modelo de múltiplos ataques e reaproveitamento
        # (Alvelos, Marto & Mendes). Quem decide o que queima é o MESMO
        # avaliador que pontua os métodos nas campanhas -- a GUI não recalcula
        # barreiras por conta própria, senão a animação contaria uma história
        # diferente da dos números.
        from wildfire.databridge.ea_gui import resolve as _resolve_ea

        self._fire_time_free = fire_time          # baseline "sem intervenção"
        horizonte = float(self._horizonte_var.get())
        saida = _resolve_ea(
            self, ign_idxs, fire_time,
            metodo=self._metodo_var.get(), g_r=int(self._gr_var.get()),
            horizon=horizonte, budget_s=float(self._budget_var.get()),
            diretas=int(self._maxunits_var.get()), indiretas=0,
            cores=UNIT_COLORS, ros_mult=self._ros_mult,
            progresso=self._progresso_sim)
        units = saida["legs"]
        fire_time = saida["fire_time"]
        self._controlled = saida["controlled"]
        self._ea = saida                      # instância, plano e objetivos
        self._set_status(saida["resumo"])

        u0 = units[0] if units else None
        self._units          = units
        # [EA] não dimensiona guarnições por foco (o antigo _dispatch_multi
        # fazia); o teto é g^r por unidade. Campo mantido, sem leitor.
        self._need_by_foco   = {}
        self._dispatch_perim = 0.0
        self._fire_time      = fire_time
        self._ff_time        = ff_time
        self._path_geo       = u0["path_geo"] if u0 else []
        self._path_times     = u0["path_times"] if u0 else []
        self._contain_idx    = u0["contain_idx"] if u0 else 0
        # No ataque estendido o fogo não "congela" na chegada: ele segue
        # atrasado pelos t^fr até o horizonte, que é onde a área queimada é
        # contabilizada. É o horizonte, portanto, que limita a animação.
        self._T_contain      = horizonte
        # "Defendido" deixa de ser uma corrida contra o relógio (chegar antes do
        # fogo) e passa a ser o que o avaliador diz: nenhuma célula protegida
        # queimou dentro do horizonte.
        _prot_loc = np.asarray(saida["inst"]["protected"], dtype=bool)
        if not _prot_loc.any():
            self._defended = None
        else:
            self._defended = not any(_prot_loc[i] for i in saida["res"].burned)
        self._road_names_last = u0.get("road_names", []) if u0 else []
        self._seg_names_last  = u0.get("seg_names", []) if u0 else []
        self._sim_ready       = True

        self.root.after(0, self._on_sim_done)

    def _build_t_secure(self, units: list) -> np.ndarray:
        """Instante em que cada célula é assegurada por uma linha de contenção.

        Cada guarnição controla as células dentro do alcance REAL da linha que
        constrói (raio do círculo que conseguiria cercar = L/2π, com L =
        v_line·serviço), com piso de ~1 célula p/ garantir bloqueio na grade
        atual. Mais guarnições bem distribuídas → mais células bloqueadas →
        menor área queimada."""
        t_secure = np.full(self._N, np.inf)
        spacing_m = HEX_R * _sqrt3 * 111_320.0
        for u in units:
            L = u["v_line"] * u.get("service", SERVICE_MIN)   # metros de linha
            # barreira que bloqueia uma frente de largura ~L (raio ~L/2),
            # com piso de ~1 célula para garantir bloqueio na grade atual
            r_hold = max(L / 2.0, 0.6 * spacing_m)
            cx, cy = u["work_pt"]
            dlon = (self._lons - cx) * m_per_lon
            dlat = (self._lats - cy) * m_per_lat
            within = (dlon * dlon + dlat * dlat) <= r_hold * r_hold
            np.minimum(t_secure, np.where(within, u["arrival"], np.inf),
                       out=t_secure)
        return t_secure

    def _dispatch_units(
        self,
        ign_idx: int,
        fire_time: np.ndarray,
        spd_mul: float,
        max_units: int,
    ) -> tuple[list[dict], float, int]:
        """Despacha 1+ guarnições com rota própria (multi-roteamento).

        Dimensiona a resposta pelo perímetro do fogo na chegada da 1ª guarnição
        (cada guarnição sustenta UNIT_FIRELINE_KM de linha) e acrescenta uma
        guarnição de defesa se houver área protegida ameaçada. Devolve
        (lista de guarnições, perímetro_km, nº necessário)."""
        fire_lon = float(self._lons[ign_idx])
        fire_lat = float(self._lats[ign_idx])
        base = self._fuel_ids > 0

        # Postos ordenados por distância ao fogo
        d2 = ((STA_LATS - fire_lat) ** 2 +
              ((STA_LONS - fire_lon) * np.cos(np.radians(fire_lat))) ** 2)
        order = np.argsort(d2)

        def route_for(sta_idx: int, tgt_lon: float, tgt_lat: float,
                      color: str, role: str) -> dict:
            """Roteia uma guarnição do posto sta_idx até (tgt_lon, tgt_lat).

            role: "ataque" (vai ao foco) ou "defesa" (vai à área protegida)."""
            s = CIDADES[sta_idx]
            sta_lat, sta_lon = s[3], s[4]
            rr = self._road_network_path(sta_lon, sta_lat, tgt_lon, tgt_lat)
            if rr is not None:
                raw_geo, raw_times, road_names, seg_names = rr
                pg = raw_geo
                pt = [t / spd_mul for t in raw_times]
            else:
                dlat   = (tgt_lat - sta_lat) * m_per_lat
                dlon   = (tgt_lon - sta_lon) * m_per_lon
                dist_m = np.hypot(dlat, dlon)
                pg = [(sta_lon, sta_lat), (tgt_lon, tgt_lat)]
                pt = [0.0, dist_m / SPEED_OFFROAD_BASE / spd_mul]
                road_names, seg_names = [], []
            contain_idx = max(len(pg) - 1, 0)
            T_contain   = pt[-1] if pt else 0.0
            for i, ((lon, lat), crew_t) in enumerate(zip(pg, pt)):
                _, h = self._hex_tree.query([lon, lat])
                if crew_t < fire_time[int(h)]:
                    contain_idx = i
                    T_contain   = crew_t
                else:
                    break
            # Ponto de trabalho + combustível local → velocidade de linha
            work_pt = pg[contain_idx]
            _, hw   = self._hex_tree.query([work_pt[0], work_pt[1]])
            v_line  = fuel_line_rate_m_per_min(self._fuel_ids[int(hw)])
            # Rota de aproximação (posto → ponto de trabalho), p/ ida/volta
            ci = max(contain_idx, 1) if len(pg) > 1 else 0
            approach_geo   = pg[:ci + 1] if pg else [(0.0, 0.0)]
            approach_times = pt[:ci + 1] if pt else [0.0]
            return dict(
                station_idx=sta_idx, station=s,
                path_geo=pg, path_times=pt,
                contain_idx=contain_idx, T_contain=T_contain,
                road_names=road_names, seg_names=seg_names,
                arrival=pt[-1] if pt else 0.0,
                color=color, role=role,
                work_pt=work_pt, v_line=v_line,
                approach_geo=approach_geo, approach_times=approach_times,
                travel_min=approach_times[-1] if approach_times else 0.0,
                work_min=WATER_TANK_L / WATER_USE_LPM)

        used: set[int] = set()

        # ── (1) Ataque ao foco — 1ª guarnição (posto mais próximo do fogo) ──────
        units = [route_for(int(order[0]), fire_lon, fire_lat, UNIT_COLORS[0], "ataque")]
        used.add(int(order[0]))
        first_arrival = units[0]["arrival"]

        # Perímetro do fogo na chegada → nº de guarnições p/ sustentar a linha
        burned1  = np.isfinite(fire_time) & (fire_time <= first_arrival) & base
        A1       = float(burned1.sum()) * HEX_AREA_KM2          # km²
        perim_km = 2.0 * np.sqrt(np.pi * A1) if A1 > 0 else 0.0
        need     = int(np.clip(np.ceil(perim_km / UNIT_FIRELINE_KM), 1, max_units))

        for k in range(1, len(order)):
            if len(units) >= need:
                break
            si = int(order[k])
            if si in used:
                continue
            u = route_for(si, fire_lon, fire_lat,
                          UNIT_COLORS[len(units) % len(UNIT_COLORS)], "ataque")
            used.add(si)
            units.append(u)

        # Contenção coletiva do perímetro = chegada da guarnição de ataque mais lenta
        T_attack = max(u["T_contain"] for u in units)

        # ── (2) Defesa da área protegida ───────────────────────────────────────
        self._defended = None
        if np.isfinite(self._T_threat):
            # Hexágono protegido que o fogo atinge primeiro
            ft_prot = np.where(self._protected_mask, fire_time, np.inf)
            thx     = int(np.argmin(ft_prot))
            tgt_lon = float(self._lons[thx])
            tgt_lat = float(self._lats[thx])

            if self._T_threat > T_attack:
                # Perímetro contido antes de o fogo alcançar a área protegida
                self._defended = True
            else:
                # Área protegida em risco: despacha guarnições de DEFESA que
                # correm até ela e tentam interpor-se antes do fogo.
                self._defended = False
                dd = ((STA_LATS - tgt_lat) ** 2 +
                      ((STA_LONS - tgt_lon) * np.cos(np.radians(tgt_lat))) ** 2)
                for si in np.argsort(dd):
                    if len(units) >= max_units:
                        break
                    si = int(si)
                    if si in used:
                        continue
                    u = route_for(si, tgt_lon, tgt_lat,
                                  UNIT_COLORS[len(units) % len(UNIT_COLORS)], "defesa")
                    used.add(si)
                    units.append(u)
                    need += 1
                    if u["arrival"] < self._T_threat:   # chegou antes do fogo
                        self._defended = True
                        break

        return units, perim_km, need

    def _dispatch_multi(
        self,
        ign_idxs: list[int],
        fire_time: np.ndarray,
        spd_mul: float,
        max_units: int,
    ) -> tuple[list[dict], dict]:
        """Despacha um POOL de até max_units guarnições para vários focos.

        Cada guarnição que termina o serviço num foco fica livre e é redirecionada
        ao próximo foco mais próximo ainda carente (reaproveitamento). Cada
        atribuição vira uma "perna" (unit) com start_time/serviço para a animação.
        Devolve (lista de pernas, nº necessário por foco)."""
        base = self._fuel_ids > 0
        cos  = np.cos(np.radians(float(self._lats[ign_idxs[0]])))

        # Cache de rotas entre pontos (postos/focos) — evita recomputar Dijkstra
        route_cache: dict = {}
        def route(a_lon, a_lat, b_lon, b_lat):
            key = (round(a_lon, 4), round(a_lat, 4), round(b_lon, 4), round(b_lat, 4))
            if key in route_cache:
                return route_cache[key]
            rr = self._road_network_path(a_lon, a_lat, b_lon, b_lat)
            if rr is not None:
                geo, times, _, _ = rr
                pg = geo
                pt = [t / spd_mul for t in times]
            else:
                dlat = (b_lat - a_lat) * m_per_lat
                dlon = (b_lon - a_lon) * m_per_lon
                dist_m = np.hypot(dlat, dlon)
                pg = [(a_lon, a_lat), (b_lon, b_lat)]
                pt = [0.0, dist_m / SPEED_OFFROAD_BASE / spd_mul]
            route_cache[key] = (pg, pt)
            return pg, pt

        igns = [{"idx": int(g), "lon": float(self._lons[g]),
                 "lat": float(self._lats[g])} for g in ign_idxs]

        # Atribui cada hexágono ao foco mais próximo (p/ dimensionar perímetro)
        ign_xy = np.column_stack([[g["lon"] for g in igns],
                                  [g["lat"] for g in igns]])
        _, near_ign = cKDTree(ign_xy).query(
            np.column_stack([self._lons, self._lats]))

        def nearest_station(lon, lat, used):
            d2 = (STA_LATS - lat) ** 2 + ((STA_LONS - lon) * cos) ** 2
            for si in np.argsort(d2):
                if int(si) not in used:
                    return int(si)
            return None

        # Nº de guarnições por foco = perímetro do fogo na 1ª chegada / linha
        need = {}
        for gi, g in enumerate(igns):
            st0 = nearest_station(g["lon"], g["lat"], set())
            _, pt0 = route(CIDADES[st0][4], CIDADES[st0][3], g["lon"], g["lat"])
            arr0 = pt0[-1]
            burned = base & (near_ign == gi) & (fire_time <= arr0)
            A = float(burned.sum()) * HEX_AREA_KM2
            perim = 2.0 * np.sqrt(np.pi * A) if A > 0 else 0.0
            need[gi] = int(np.clip(np.ceil(perim / UNIT_FIRELINE_KM), 1, max_units))

        def make_leg(prev_lon, prev_lat, g, start_time, color, st_idx, station):
            pg, pt = route(prev_lon, prev_lat, g["lon"], g["lat"])
            contain_idx = len(pg) - 1
            for i, ((lon, lat), ct) in enumerate(zip(pg, pt)):
                _, h = self._hex_tree.query([lon, lat])
                if start_time + ct < fire_time[int(h)]:
                    contain_idx = i
                else:
                    break
            work_pt = pg[contain_idx]
            _, hw   = self._hex_tree.query([work_pt[0], work_pt[1]])
            v_line  = fuel_line_rate_m_per_min(self._fuel_ids[int(hw)])
            ci = max(contain_idx, 1) if len(pg) > 1 else 0
            ag, at = pg[:ci + 1], pt[:ci + 1]
            travel = at[-1] if at else 0.0
            arrival = start_time + travel
            return dict(
                station_idx=st_idx, station=station, color=color, role="ataque",
                path_geo=ag, path_times=at, approach_geo=ag, approach_times=at,
                contain_idx=len(ag) - 1, work_pt=work_pt, v_line=v_line,
                travel_min=travel, work_min=WATER_TANK_L / WATER_USE_LPM,
                start_time=start_time, service=SERVICE_MIN, arrival=arrival,
                end_time=arrival + SERVICE_MIN, T_contain=arrival,
                ign_idx=g["idx"], road_names=[], seg_names=[])

        crews: list[dict] = []     # guarnições ativas reaproveitáveis
        used_st: set = set()
        units: list[dict] = []
        remaining = dict(need)
        total = sum(need.values())
        guard = 0
        while sum(remaining.values()) > 0 and guard < total * 4 + 20:
            guard += 1
            # 'best' = guarnição nova ou reuso para OUTRO foco (preferência);
            # 'best_same' = reuso no mesmo foco (só se não houver outra opção).
            best = best_same = None
            for gi, g in enumerate(igns):
                if remaining[gi] <= 0:
                    continue
                for c in crews:                       # reaproveitar guarnição livre
                    _, pt = route(c["pos"][0], c["pos"][1], g["lon"], g["lat"])
                    arr = c["free"] + pt[-1]
                    cand = {"arr": arr, "kind": "reuse", "crew": c, "gi": gi}
                    if c.get("cur_ign") == g["idx"]:   # voltaria ao mesmo foco
                        if best_same is None or arr < best_same["arr"]:
                            best_same = cand
                    elif best is None or arr < best["arr"]:
                        best = cand
                if len(crews) < max_units:            # criar guarnição nova
                    st = nearest_station(g["lon"], g["lat"], used_st)
                    if st is not None:
                        _, pt = route(CIDADES[st][4], CIDADES[st][3],
                                      g["lon"], g["lat"])
                        if best is None or pt[-1] < best["arr"]:
                            best = {"arr": pt[-1], "kind": "new", "st": st, "gi": gi}
            chosen = best if best is not None else best_same
            if chosen is None:
                break
            gi = chosen["gi"]; g = igns[gi]
            if chosen["kind"] == "reuse":
                c = chosen["crew"]
                leg = make_leg(c["pos"][0], c["pos"][1], g, c["free"],
                               c["color"], c["station_idx"], c["station"])
                c["pos"]  = (g["lon"], g["lat"])
                c["free"] = leg["end_time"]
                c["cur_ign"] = g["idx"]
            else:
                st = chosen["st"]; used_st.add(st); s = CIDADES[st]
                color = UNIT_COLORS[len(crews) % len(UNIT_COLORS)]
                leg = make_leg(s[4], s[3], g, 0.0, color, st, s)
                crews.append({"pos": (g["lon"], g["lat"]), "free": leg["end_time"],
                              "station_idx": st, "station": s, "color": color,
                              "cur_ign": g["idx"]})
            units.append(leg)
            remaining[gi] -= 1

        return units, need

    def _on_sim_done(self) -> None:
        self._clear_unit_artists()
        units    = self._units
        path_geo = self._path_geo
        cx_pt = cy_pt = 0.0
        if path_geo:
            lons_p, lats_p = zip(*path_geo)
            self._path_artist.set_data(lons_p, lats_p)
            cx_pt, cy_pt = path_geo[self._contain_idx]
            self._contain_pt.set_data([cx_pt], [cy_pt])

        # Focos de ignição (todos) e postos despachados (únicos)
        self._marker_ign.set_data([float(self._lons[g]) for g in self._ignition_idxs],
                                  [float(self._lats[g]) for g in self._ignition_idxs])
        st_seen = {u["station_idx"] for u in units}
        self._marker_sta.set_data([CIDADES[i][4] for i in st_seen],
                                  [CIDADES[i][3] for i in st_seen])

        # Rotas e marcadores das guarnições adicionais (units[1:]) no eixo principal
        for u in units[1:]:
            lp, la = zip(*u["path_geo"])
            ls = "--" if u.get("role") == "defesa" else "-"
            art, = self._ax.plot(lp, la, ls, color=u["color"], lw=1.4,
                                 alpha=0.85, zorder=6)
            self._extra_path_artists.append(art)
            ucx, ucy = u["path_geo"][u["contain_idx"]]
            cpt, = self._ax.plot([ucx], [ucy], "D", color="lime", ms=8, zorder=14,
                                 markeredgecolor="white", markeredgewidth=0.6)
            self._extra_contain_pts.append(cpt)
            ff, = self._ax.plot([], [], "o", color=u["color"], ms=8, zorder=13,
                                markeredgecolor="white", markeredgewidth=0.5)
            self._extra_ff_markers.append(ff)

        # Discos de área de supressão (1 por guarnição) no eixo principal
        for u in units:
            el = mpatches.Ellipse((0, 0), 0, 0, facecolor=u["color"], alpha=0.16,
                                  edgecolor=u["color"], lw=1.1, zorder=7)
            self._ax.add_patch(el)
            self._supp_ellipses.append(el)

        # Inset de detalhe. Enquadra pelos FOCOS, não pelas rotas: um plano
        # sem ataques (grade grossa demais, ou nada a salvar) tem de mostrar o
        # incêndio ampliado do mesmo jeito -- do contrário a janela não muda
        # nada ao executar e parece travada.
        if self._ax_zoom is not None and self._ignition_idxs:
            self._clear_zoom()
            ign_xy = [(float(self._lons[g]), float(self._lats[g]))
                      for g in self._ignition_idxs]
            # Enquadra a ZONA DOS FOCOS + pontos de trabalho das guarnições (não as
            # rotas inteiras até postos distantes), p/ o inset ficar bem ampliado.
            action_pts = list(ign_xy)
            for u in units:
                action_pts.append(u["work_pt"])
            lons_a = [p[0] for p in action_pts]
            lats_a = [p[1] for p in action_pts]
            span   = max(max(lons_a) - min(lons_a), max(lats_a) - min(lats_a), 0.25)
            pad    = span * 0.30 + 0.10
            zl = max(min(lons_a) - pad, LON_W)
            zr = min(max(lons_a) + pad, LON_E)
            zb = max(min(lats_a) - pad, LAT_S)
            zt = min(max(lats_a) + pad, LAT_N)

            axz = self._ax_zoom
            lon_c    = sum(lons_a) / len(lons_a)
            lat_c    = sum(lats_a) / len(lats_a)
            lon_frac = (lon_c - LON_W) / (LON_E - LON_W)
            lat_frac = (lat_c - LAT_S) / (LAT_N - LAT_S)
            iw, ih, mg = 0.38, 0.44, 0.02
            ax_l = mg if lon_frac > 0.5 else (1.0 - iw - mg)
            ax_b = mg if lat_frac > 0.5 else (1.0 - ih - mg)
            axz.set_axes_locator(None)
            ap = self._ax.get_position()
            axz.set_position([ap.x0 + ax_l * ap.width,
                              ap.y0 + ax_b * ap.height,
                              iw * ap.width,
                              ih * ap.height])
            axz.set_xlim(zl, zr)
            axz.set_ylim(zb, zt)
            # O título diz o que se está vendo. Sem isto, um plano sem ataques
            # produz um inset idêntico ao mapa base e parece que a simulação
            # não rodou — quando na verdade rodou e concluiu que não há o que
            # fazer com as posições alcançáveis.
            ea_d = getattr(self, "_ea", None)
            if not units:
                dg = ea_d["diagnostico"] if ea_d else {}
                motivo = ("nenhuma posição alcança o fogo"
                          if dg.get("degenerado")
                          else f"nenhum ataque compensou "
                               f"({dg.get('n_alcancaveis', 0)}/"
                               f"{dg.get('n_ameacadas', 0)} alcançáveis)")
                axz.set_title(f"SEM AÇÃO — {motivo}", fontsize=7,
                              color="#a00", pad=2)
            else:
                axz.set_title(f"Detalhe da ação — {len(units)} ataques",
                              fontsize=7, color="#333", pad=2)
            axz.set_visible(True)

            self._marker_ign_zoom.set_data([p[0] for p in ign_xy],
                                           [p[1] for p in ign_xy])
            self._marker_sta_zoom.set_data([CIDADES[i][4] for i in st_seen],
                                           [CIDADES[i][3] for i in st_seen])
            if path_geo:
                self._path_artist_zoom.set_data(lons_p, lats_p)
                self._contain_pt_zoom.set_data([cx_pt], [cy_pt])

            # Guarnições adicionais no inset
            for u in units[1:]:
                lp, la = zip(*u["path_geo"])
                ls = "--" if u.get("role") == "defesa" else "-"
                art, = axz.plot(lp, la, ls, color=u["color"], lw=1.4,
                                alpha=0.85, zorder=6)
                self._extra_path_artists_zoom.append(art)
                ucx, ucy = u["path_geo"][u["contain_idx"]]
                cpt, = axz.plot([ucx], [ucy], "D", color="lime", ms=9, zorder=14,
                                markeredgecolor="white", markeredgewidth=0.7)
                self._extra_contain_pts_zoom.append(cpt)
                ff, = axz.plot([], [], "o", color=u["color"], ms=8, zorder=13,
                               markeredgecolor="white", markeredgewidth=0.5)
                self._extra_ff_markers_zoom.append(ff)

            # Discos de área de supressão no inset
            for u in units:
                elz = mpatches.Ellipse((0, 0), 0, 0, facecolor=u["color"],
                                       alpha=0.16, edgecolor=u["color"],
                                       lw=1.1, zorder=7)
                axz.add_patch(elz)
                self._supp_ellipses_zoom.append(elz)

            zoom_rect = mpatches.Rectangle(
                (zl, zb), zr - zl, zt - zb,
                linewidth=1.5, edgecolor="#444444", facecolor="none",
                linestyle="--", zorder=9, transform=self._ax.transData)
            self._ax.add_patch(zoom_rect)
            self._zoom_indicator_rect  = zoom_rect
            self._zoom_indicator_lines = []

        # O fogo congela na contenção global; a animação segue até o fim do
        # serviço de todas as guarnições (rescaldo/redistribuição entre focos).
        T          = self._T_contain
        end_max    = max((u.get("end_time", u["arrival"]) for u in self._units),
                         default=T)
        self._t_fire_freeze = T
        t_sim_max  = max(T, end_max, 15.0)
        self._t_sim_max = t_sim_max

        # Estatísticas — área com BARREIRA (depende da decisão) e área evitada
        base = self._fuel_ids > 0
        ctrl = (self._controlled if self._controlled is not None
                else np.zeros(self._N, dtype=bool))
        burned_at_T = int(np.sum(np.isfinite(self._fire_time) &
                                 (self._fire_time <= T) & base & ~ctrl))
        area_T   = burned_at_T * HEX_AREA_KM2
        area_sim = 0.0   # fogo extinto ao fim da operação
        # Fogo livre (sem intervenção) p/ medir o quanto a contenção evitou
        free = (self._fire_time_free if self._fire_time_free is not None
                else self._fire_time)
        burned_free = int(np.sum(np.isfinite(free) & (free <= T) & base))
        area_free    = burned_free * HEX_AREA_KM2
        area_avoided = max(area_free - area_T, 0.0)

        crew_arrival    = min((u["arrival"] for u in self._units), default=0.0)

        # Contagens de focos / guarnições / reaproveitamentos
        n_foci   = len(self._ignition_idxs)
        n_units  = len(self._units)
        n_crews  = len({u["station_idx"] for u in self._units})
        n_reuse  = n_units - n_crews
        if not np.isfinite(self._T_threat):
            threat_str = "nenhuma no alcance ✔"
        else:
            ico = "✔ DEFENDIDA" if self._defended else "✖ AMEAÇADA"
            threat_str = f"{self._threat_kind} {self._T_threat:.0f}min [{ico}]"

        # Os números são os do AVALIADOR de [EA] — os mesmos que as campanhas
        # reportam. "Atendimentos" são ataques: no ataque estendido uma mesma
        # guarnição faz até g^r deles, e é isso que "reaproveitados" conta.
        ea = getattr(self, "_ea", None)
        if ea is not None:
            r, b, dg = ea["res"], ea["base"], ea["diagnostico"]
            ganho = (100.0 * (b.Z1 - r.Z1) / b.Z1) if b.Z1 > 0 else 0.0
            cab = (f"{self._metodo_var.get()}   g^r={int(self._gr_var.get())}\n"
                   f"Focos: {n_foci}   Guarnições: {n_crews}\n"
                   f"Ataques: {n_units} ({n_reuse} além do 1º por guarnição)\n"
                   f"Z1 peso queimado  : {r.Z1:.0f}  (sem ação {b.Z1:.0f}, "
                   f"−{ganho:.0f}%)\n"
                   f"Z2 área queimada  : {r.Z2:.1f} km²\n"
                   f"Z3 custo recursos : {r.Z3:.0f}\n"
                   f"Z4 duração rotas  : {r.Z4:.0f} min\n"
                   # Teto do que QUALQUER método pode fazer nesta instância:
                   # célula ameaçada que nenhuma posição de estrada alcança
                   # está fora do alcance de todos. É o que distingue "o
                   # método foi mal" de "não havia o que fazer" — medido, a
                   # 2 km isso separa os incêndios em que se corta 50% dos
                   # em que não se corta nada.
                   f"Alcance da malha  : {dg['n_alcancaveis']}/"
                   f"{dg['n_ameacadas']} células ameaçadas, "
                   f"{dg['n_candidatas']} posições\n")
            if dg["degenerado"]:
                cab += ("SEM ALCANCE — nenhuma posição cobre célula ameaçada; "
                        "grade grossa ou sem estradas perto\n")
            if not r.feasible:
                cab += "PLANO INVIÁVEL — ver violações\n"
        else:
            cab = (f"Focos: {n_foci}   Guarnições: {n_crews}\n"
                   f"Atendimentos: {n_units} ({n_reuse} reaproveitados)\n")
        self._stats_var.set(
            cab +
            f"Horizonte T       : {T:.0f} min ({T/60:.1f} h)\n"
            f"Área sem interv.  : {area_free:.1f} km²\n"
            f"Área evitada      : {area_avoided:.1f} km²\n"
            f"1ª guarnição chega: {crew_arrival:.0f} min\n"
            f"Área protegida    : {threat_str}\n"
            f"Fim da operação   : {t_sim_max:.0f} min"
        )

        self._dt = max(5.0, t_sim_max / 375.0)
        self._t_slider.config(to=int(t_sim_max))
        self._para_relogio()
        self._run_btn.config(state=tk.NORMAL)
        self._play_btn.config(state=tk.NORMAL)
        threat_note = ("" if not np.isfinite(self._T_threat)
                       else (" — área protegida DEFENDIDA" if self._defended
                             else " — ALERTA: área protegida AMEAÇADA"))
        self._set_status(
            f"Simulação pronta. {n_units} guarnição(ões), contenção em "
            f"{T:.0f} min{threat_note}. Pressione Play.")
        self._t = 0.0
        self._t_var.set(0.0)
        self._render_frame(0.0)
        self._toggle_play()

    # ── Animação ──────────────────────────────────────────────────────────────
    def _toggle_play(self) -> None:
        if not self._sim_ready:
            return
        self._running = not self._running
        if self._running:
            self._animate_step()

    def _clear_unit_artists(self) -> None:
        """Remove os artistas das guarnições adicionais (rotas/marcadores extras)."""
        for lst in (self._extra_path_artists, self._extra_ff_markers,
                    self._extra_contain_pts, self._extra_path_artists_zoom,
                    self._extra_ff_markers_zoom, self._extra_contain_pts_zoom,
                    self._supp_ellipses, self._supp_ellipses_zoom):
            for a in lst:
                try:
                    a.remove()
                except Exception:
                    pass
            lst.clear()

    def _clear_zoom(self) -> None:
        try:
            if self._zoom_indicator_rect is not None:
                self._zoom_indicator_rect.remove()
                self._zoom_indicator_rect = None
            for ln in self._zoom_indicator_lines:
                ln.remove()
            self._zoom_indicator_lines = []
        except Exception:
            pass
        if self._ax_zoom is not None:
            self._ax_zoom.set_visible(False)

    def _reset_anim(self) -> None:
        self._running = False
        self._t = 0.0
        self._t_var.set(0.0)
        if self._hex_coll is not None and self._face_colors_base is not None:
            self._hex_coll.set_facecolors(self._face_colors_base.copy())
            if self._hex_coll_zoom is not None:
                self._hex_coll_zoom.set_facecolors(self._face_colors_base.copy())
        if self._marker_ff is not None:
            self._marker_ff.set_data([], [])
        if self._marker_ff_zoom is not None:
            self._marker_ff_zoom.set_data([], [])
        for ff in self._extra_ff_markers + self._extra_ff_markers_zoom:
            ff.set_data([], [])
        for el in self._supp_ellipses + self._supp_ellipses_zoom:
            el.width = el.height = 0.0
            el.set_visible(False)
        self._canvas.draw_idle()

    def _seek(self, t: float) -> None:
        if self._sim_ready:
            self._t = t
            self._render_frame(t)

    def _animate_step(self) -> None:
        if not self._running or not self._sim_ready:
            return
        self._t += self._dt
        self._t_var.set(self._t)
        self._render_frame(self._t)
        if self._t < self._t_sim_max:
            self.root.after(80, self._animate_step)
        else:
            self._running = False
            self._set_status("Simulação concluída.")

    @staticmethod
    def _pos_on_route(pg: list, pt: list, tt: float):
        """Posição interpolada (lon, lat) ao longo de uma rota no instante tt."""
        if not pg:
            return None
        if tt <= pt[0]:
            return pg[0]
        if tt >= pt[-1]:
            return pg[-1]
        i = int(np.searchsorted(pt, tt, side="right"))
        i = min(max(i, 1), len(pg) - 1)
        t0, t1 = pt[i - 1], pt[i]
        f = 0.0 if t1 <= t0 else (tt - t0) / (t1 - t0)
        (x0, y0), (x1, y1) = pg[i - 1], pg[i]
        return (x0 + f * (x1 - x0), y0 + f * (y1 - y0))

    def _unit_state(self, u: dict, t: float):
        """Estado de uma perna de guarnição em t: (pos, min_ativos, água, rótulo).

        Cada perna: parte em start_time, desloca-se até o foco e suprime por
        'service' minutos; depois a guarnição segue para a próxima perna (outro
        foco). pos=None esconde o marcador (antes de partir / após concluir); os
        minutos ativos persistem após o serviço para a área extinta permanecer."""
        start   = u.get("start_time", 0.0)
        travel  = max(u["travel_min"], 0.0)
        service = max(u.get("service", u.get("work_min", SERVICE_MIN)), 1e-6)
        arrival = start + travel
        end     = arrival + service
        ag, at  = u["approach_geo"], u["approach_times"]
        work_pt = u["work_pt"]

        if t < start:
            return None, 0.0, 1.0, "aguardando"
        if t <= arrival:
            return self._pos_on_route(ag, at, t - start), 0.0, 1.0, "deslocando"
        work_elapsed = t - arrival
        active = min(work_elapsed, service)            # cresce e depois persiste
        W = max(u.get("work_min", service), 1e-6)
        water = max(0.0, 1.0 - (work_elapsed % W) / W)
        if t <= end:
            return work_pt, active, water, "suprimindo"
        return None, active, 1.0, "concluído"          # seguiu p/ outro foco

    def _supp_radius_deg(self, u: dict, active_min: float, lat: float):
        """Raio da área de supressão (graus lon, graus lat) p/ active_min."""
        r_m   = u["v_line"] * active_min * SUPP_DISPLAY_MULT   # borda assegurada
        r_lat = r_m / 111_320.0
        r_lon = r_m / (111_320.0 * max(np.cos(np.radians(lat)), 0.1))
        return r_lon, r_lat

    def _render_frame(self, t: float) -> None:
        """Atualiza a PolyCollection hexagonal para o instante t [min]."""
        if self._fire_time is None or self._hex_coll is None:
            return
        t = min(t, self._t_sim_max)
        # O fogo cresce até a contenção global; depois congela e é extinto. As
        # guarnições continuam animando (rescaldo/redistribuição) até t_sim_max.
        t_fire = min(t, self._t_fire_freeze) if self._t_fire_freeze > 0 else t

        fire = self._fire_time
        face_colors = self._face_colors_base.copy()
        ctrl = (self._controlled if self._controlled is not None
                else np.zeros(self._N, dtype=bool))
        # Células seguras pela linha de contenção não queimam (bloqueio)
        burned = (np.isfinite(fire) & (fire <= t_fire)
                  & (self._fuel_ids > 0) & ~ctrl)

        # Estado de cada guarnição neste instante (posição, min ativos, água)
        unit_states = [self._unit_state(u, t) for u in self._units]

        # Extinção do fogo pelas guarnições:
        #  (a) toda célula queimada dentro do disco de supressão de cada perna;
        #  (b) rescaldo global: da frente p/ dentro, zerando o fogo ao fim da op.
        extinguished = np.zeros(self._N, dtype=bool)
        if burned.any():
            for u, (pos, active, _w, _s) in zip(self._units, unit_states):
                if active <= 0:
                    continue
                r_m  = u["v_line"] * active * SUPP_DISPLAY_MULT
                cx, cy = u["work_pt"]
                dlon = (self._lons - cx) * m_per_lon
                dlat = (self._lats - cy) * m_per_lat
                extinguished |= burned & ((dlon * dlon + dlat * dlat) <= r_m * r_m)
            Tc = self._t_sim_max
            freeze = self._t_fire_freeze if self._t_fire_freeze > 0 else Tc
            ext_frac = np.clip((t - 0.6 * Tc) / max(0.4 * Tc, 1e-6), 0.0, 1.0)
            if ext_frac > 0:
                extinguished |= burned & (fire >= (1.0 - ext_frac) * freeze)

        show_fire = burned & ~extinguished
        if show_fire.any():
            age = np.clip((t - fire[show_fire]) / max(t, 1), 0, 1)
            face_colors[show_fire, 0] = 1.0 - 0.55 * age
            face_colors[show_fire, 1] = np.maximum(0.5 - 0.55 * age, 0.0)
            face_colors[show_fire, 2] = 0.0
            face_colors[show_fire, 3] = 0.90

        # Frente ativa (amarelo-laranja brilhante)
        front = show_fire & (fire >= max(0.0, t - self._dt * 2))
        if front.any():
            face_colors[front] = [1.0, 0.78, 0.0, 1.0]

        # Cicatriz extinta — fogo apagado pelas guarnições (cinza esmaecido)
        if extinguished.any():
            face_colors[extinguished] = [0.40, 0.40, 0.42, 0.55]

        # Linha de contenção sustentada (bloqueio do fogo) — azul-escuro
        if ctrl.any():
            reached_line = ctrl & np.isfinite(fire) & (fire <= t_fire)
            if reached_line.any():
                face_colors[reached_line] = [0.10, 0.35, 0.75, 0.85]

        self._hex_coll.set_facecolors(face_colors)

        # Guarnições: posição (com ciclo de reabastecimento) + área de supressão.
        # markers[k] e supp ellipses[k] correspondem a self._units[k].
        zoom_on  = self._ax_zoom is not None and self._ax_zoom.get_visible()
        markers   = [self._marker_ff] + self._extra_ff_markers
        markers_z = [self._marker_ff_zoom] + self._extra_ff_markers_zoom
        lon_ff = lat_ff = None
        for k, (u, (pos, active, _water, _state)) in enumerate(
                zip(self._units, unit_states)):
            # Marcador da guarnição (some quando pos=None: ainda não partiu ou já
            # seguiu para o próximo foco)
            if pos is not None:
                if k == 0:
                    lon_ff, lat_ff = pos
                if k < len(markers):
                    markers[k].set_data([pos[0]], [pos[1]])
                if zoom_on and k < len(markers_z):
                    markers_z[k].set_data([pos[0]], [pos[1]])
            else:
                if k < len(markers):
                    markers[k].set_data([], [])
                if zoom_on and k < len(markers_z):
                    markers_z[k].set_data([], [])

            # Disco de supressão (persiste após o serviço — área extinta fica)
            cx, cy = u["work_pt"]
            r_lon, r_lat = self._supp_radius_deg(u, active, cy)
            if k < len(self._supp_ellipses):
                el = self._supp_ellipses[k]
                el.set_center((cx, cy)); el.width = 2 * r_lon; el.height = 2 * r_lat
                el.set_visible(active > 0)
            if zoom_on and k < len(self._supp_ellipses_zoom):
                elz = self._supp_ellipses_zoom[k]
                elz.set_center((cx, cy)); elz.width = 2 * r_lon; elz.height = 2 * r_lat
                elz.set_visible(active > 0)

        # Inset — grade de fogo
        if zoom_on and self._hex_coll_zoom is not None:
            self._hex_coll_zoom.set_facecolors(face_colors)

        # Janelas de mapa abertas animam junto
        self._update_live_windows(face_colors, unit_states)

        self._canvas.draw_idle()

    def _update_live_windows(self, face_colors, unit_states) -> None:
        """Replica o frame atual nas janelas de mapa abertas (_open_map_window)."""
        if not self._live_windows:
            return
        dead = []
        for entry in self._live_windows:
            try:
                if entry["hex_coll"] is not None:
                    entry["hex_coll"].set_facecolors(face_colors)
                # Marcadores/discos só batem se o nº de guarnições não mudou
                if entry["n_units"] == len(self._units):
                    for k, (u, (pos, active, _w, _s)) in enumerate(
                            zip(self._units, unit_states)):
                        if k < len(entry["markers"]):
                            if pos is not None:
                                entry["markers"][k].set_data([pos[0]], [pos[1]])
                            else:
                                entry["markers"][k].set_data([], [])
                        if k < len(entry["ellipses"]):
                            el = entry["ellipses"][k]
                            cx, cy = u["work_pt"]
                            r_lon, r_lat = self._supp_radius_deg(u, active, cy)
                            el.set_center((cx, cy))
                            el.width = 2 * r_lon
                            el.height = 2 * r_lat
                            el.set_visible(active > 0)
                entry["canvas"].draw_idle()
            except (tk.TclError, KeyError):
                dead.append(entry)
        for d in dead:
            if d in self._live_windows:
                self._live_windows.remove(d)

    # ── Mapa em janela separada (zoom com scroll) ──────────────────────────────
    def _open_map_window(self) -> None:
        """Abre o mapa atual numa janela própria com zoom pelo scroll do mouse,
        pan por arraste e duplo-clique para resetar a visão."""
        if not self._data_ready:
            messagebox.showinfo("Aguarde", "Os dados ainda estão carregando.")
            return
        from matplotlib.backends.backend_tkagg import NavigationToolbar2Tk

        win = tk.Toplevel(self.root)
        win.title("Mapa — zoom com o scroll do mouse")
        win.configure(bg=BG_DARK)
        win.geometry("1100x900")

        fig = Figure(facecolor=BG_DARK)
        ax  = fig.add_subplot(111)
        ax.set_facecolor("#f5f0e8")

        # Camadas de fundo
        self._mg_gdf.plot(ax=ax, color="#f5f0e8", edgecolor="#333333",
                          lw=1.0, zorder=1)
        if self._water_gdf is not None and not self._water_gdf.empty:
            self._water_gdf.plot(ax=ax, color="#1a78c2", edgecolor="#1a78c2",
                                 linewidth=0.3, alpha=0.55, zorder=2)
        if self._road2_segs:
            ax.add_collection(LineCollection(
                self._road2_segs, colors="#e8a000", linewidths=0.45,
                alpha=0.70, zorder=3))
        if self._road_segs:
            ax.add_collection(LineCollection(
                self._road_segs, colors="#c47a00", linewidths=0.65,
                alpha=0.85, zorder=4))

        # Grade hexagonal — reflete o estado atual e ANIMA junto com a simulação
        live_hex = None
        if self._all_verts:
            face = None
            if self._hex_coll is not None:
                face = np.array(self._hex_coll.get_facecolors())
            if face is None or face.shape[0] != self._N:
                face = (self._face_colors_base.copy()
                        if self._face_colors_base is not None else None)
            if face is not None:
                live_hex = PolyCollection(
                    self._all_verts, facecolors=face,
                    edgecolors="white", linewidths=0.18, zorder=3)
                ax.add_collection(live_hex)

        # Mancha urbana das cidades
        _vis = getattr(self, "_layer_vars", {})
        if (self._urb_gdf is not None and not self._urb_gdf.empty
                and (("urb" not in _vis) or _vis["urb"].get())):
            self._urb_gdf.plot(ax=ax, facecolor="#bdc3c7", edgecolor="#2c3e50",
                               linewidth=0.5, alpha=0.85, zorder=8)

        # Limites municipais + territórios (respeitam os botões de CAMADAS)
        if (self._munis_gdf is not None and not self._munis_gdf.empty
                and (("munis" not in _vis) or _vis["munis"].get())):
            self._munis_gdf.boundary.plot(
                ax=ax, color="#555555", linewidth=0.35, alpha=0.55, zorder=8)
        if ("terr" not in _vis) or _vis["terr"].get():
            self._draw_territorios(ax, lw_fill=0.4, alpha_fill=0.12, lw_edge=0.7)

        # Postos CBMMG
        for classe, color in ICON_COLORS.items():
            lats = [c[3] for c in CIDADES if c[2] == classe]
            lons = [c[4] for c in CIDADES if c[2] == classe]
            if lats:
                ax.scatter(lons, lats, c=color, s=18, marker="^",
                           edgecolors="white", linewidths=0.3, zorder=11, alpha=0.9)

        self._mg_gdf.plot(ax=ax, color="none", edgecolor="#222222", lw=1.3, zorder=10)

        # Rotas / contenção / postos de todas as guarnições (multi-roteamento).
        # As rotas/contenção são estáticas; marcadores e discos animam.
        live_markers: list = []
        live_ellipses: list = []
        if self._units:
            for u in self._units:
                lp, la = zip(*u["path_geo"])
                ls = "--" if u.get("role") == "defesa" else "-"
                ax.plot(lp, la, ls, color=u["color"], lw=1.5, alpha=0.85, zorder=6)
                cx, cy = u["path_geo"][u["contain_idx"]]
                ax.plot([cx], [cy], "D", color="lime", ms=8, zorder=13,
                        markeredgecolor="white", markeredgewidth=0.6)
                ax.plot([u["station"][4]], [u["station"][3]], "bs", ms=9,
                        zorder=11, markeredgecolor="white", markeredgewidth=0.5)
                # Disco de supressão (animável) e marcador da guarnição (animável)
                el = mpatches.Ellipse((0, 0), 0, 0, facecolor=u["color"],
                                      alpha=0.16, edgecolor=u["color"],
                                      lw=1.1, zorder=7)
                ax.add_patch(el)
                live_ellipses.append(el)
                mk, = ax.plot([], [], "o", color=u["color"], ms=8, zorder=13,
                              markeredgecolor="white", markeredgewidth=0.5)
                live_markers.append(mk)
        elif self._path_geo:
            lons_p, lats_p = zip(*self._path_geo)
            ax.plot(lons_p, lats_p, "-", color="#00bfff", lw=1.5, alpha=0.8, zorder=6)
            cx, cy = self._path_geo[self._contain_idx]
            ax.plot([cx], [cy], "D", color="lime", ms=8, zorder=13,
                    markeredgecolor="white", markeredgewidth=0.6)
            if self._station_idx is not None:
                s = CIDADES[self._station_idx]
                ax.plot([s[4]], [s[3]], "bs", ms=9, zorder=11,
                        markeredgecolor="white", markeredgewidth=0.5)

        # Focos POR ÚLTIMO e no topo, para não serem escondidos pelos marcadores
        ign_xy = [(float(self._lons[g]), float(self._lats[g]))
                  for g in (self._ignition_idxs or [])]
        if ign_xy:
            ax.plot([p[0] for p in ign_xy], [p[1] for p in ign_xy], "*",
                    color="red", ms=22, zorder=30,
                    markeredgecolor="white", markeredgewidth=1.2, ls="")

        # Janela inicial: enquadra a zona dos focos e as guarnições (não o estado
        # inteiro), para que os focos fiquem visíveis ao abrir.
        focus = list(ign_xy)
        for u in (self._units or []):
            focus.append(u["work_pt"])
        if focus:
            xs = [p[0] for p in focus]
            ys = [p[1] for p in focus]
            span = max(max(xs) - min(xs), max(ys) - min(ys), 0.45)
            pad  = span * 0.30 + 0.12
            cxm  = (max(xs) + min(xs)) / 2
            cym  = (max(ys) + min(ys)) / 2
            half = span / 2 + pad
            home_xlim = (max(cxm - half, LON_W), min(cxm + half, LON_E))
            home_ylim = (max(cym - half, LAT_S), min(cym + half, LAT_N))
        else:
            home_xlim, home_ylim = (LON_W, LON_E), (LAT_S, LAT_N)
        ax.set_xlim(*home_xlim)
        ax.set_ylim(*home_ylim)
        ax.tick_params(colors=FG_DIM, labelsize=7)
        ax.set_title("Role o scroll para dar zoom • arraste para mover • "
                     "duplo-clique para resetar",
                     fontsize=10, color="#111111", pad=6)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        toolbar = NavigationToolbar2Tk(canvas, win)
        toolbar.update()

        # ── Interação: zoom com scroll + pan com arraste ──────────────────────
        state = {"pan": None, "bbox": None}

        def on_scroll(event) -> None:
            if event.inaxes != ax or event.xdata is None:
                return
            base = 1.2
            if event.button == "up":        # aproximar
                scale = 1.0 / base
            elif event.button == "down":    # afastar
                scale = base
            else:
                return
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            xd, yd = event.xdata, event.ydata
            nw = (xlim[1] - xlim[0]) * scale
            nh = (ylim[1] - ylim[0]) * scale
            rx = (xlim[1] - xd) / (xlim[1] - xlim[0])
            ry = (ylim[1] - yd) / (ylim[1] - ylim[0])
            ax.set_xlim(xd - nw * (1 - rx), xd + nw * rx)
            ax.set_ylim(yd - nh * (1 - ry), yd + nh * ry)
            canvas.draw_idle()

        def on_press(event) -> None:
            if event.dblclick:
                ax.set_xlim(*home_xlim)
                ax.set_ylim(*home_ylim)
                canvas.draw_idle()
                return
            if event.button == 1 and event.inaxes == ax and not toolbar.mode:
                state["pan"]  = (event.x, event.y, ax.get_xlim(), ax.get_ylim())
                state["bbox"] = ax.get_window_extent()

        def on_motion(event) -> None:
            if state["pan"] is None:
                return
            x0, y0, xlim, ylim = state["pan"]
            bb = state["bbox"]
            sx = (xlim[1] - xlim[0]) / bb.width
            sy = (ylim[1] - ylim[0]) / bb.height
            dxp = event.x - x0
            dyp = event.y - y0
            ax.set_xlim(xlim[0] - dxp * sx, xlim[1] - dxp * sx)
            ax.set_ylim(ylim[0] - dyp * sy, ylim[1] - dyp * sy)
            canvas.draw_idle()

        def on_release(_event) -> None:
            state["pan"] = None

        canvas.mpl_connect("scroll_event", on_scroll)
        canvas.mpl_connect("button_press_event", on_press)
        canvas.mpl_connect("motion_notify_event", on_motion)
        canvas.mpl_connect("button_release_event", on_release)
        canvas.draw()

        # Registra a janela para animar junto com a simulação (_render_frame)
        entry = {
            "canvas":   canvas,
            "hex_coll": live_hex,
            "markers":  live_markers,
            "ellipses": live_ellipses,
            "n_units":  len(self._units),
        }
        self._live_windows.append(entry)

        def _on_close() -> None:
            if entry in self._live_windows:
                self._live_windows.remove(entry)
            win.destroy()
        win.protocol("WM_DELETE_WINDOW", _on_close)

        # Mostra o frame atual imediatamente (se já houver simulação)
        if self._sim_ready:
            self._render_frame(self._t)

    # ── Exportar ──────────────────────────────────────────────────────────────
    def _export(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Salvar PNG", initialdir=str(OUT_PNG.parent),
            initialfile=OUT_PNG.name, defaultextension=".png",
            filetypes=[("PNG", "*.png")])
        if not path:
            return
        self._fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
        self._set_status(f"Salvo: {Path(path).name}")

    # ── Simulação em Lote ────────────────────────────────────────────────────
    def _open_batch_dialog(self) -> None:
        if not self._data_ready:
            messagebox.showwarning("Dados não carregados",
                                   "Aguarde o carregamento antes de iniciar o lote.")
            return
        win = tk.Toplevel(self.root)
        win.title("Simulação em Lote — Hexagonal")
        win.configure(bg=BG_DARK)
        win.geometry("430x320")
        win.resizable(False, False)
        win.grab_set()

        def lbl(text, **kw):
            tk.Label(win, text=text, bg=BG_DARK, fg=FG,
                     font=("Segoe UI", 9), **kw).pack(anchor="w", padx=16, pady=(10, 0))

        lbl("Número de simulações:")
        n_var = tk.IntVar(value=200)
        tk.Entry(win, textvariable=n_var, bg=BG_WIDGET, fg=FG,
                 font=("Segoe UI", 9), width=10).pack(anchor="w", padx=16)

        lbl("Diretório de saída:")
        default_out = str(Path(OUT_PNG.parent) / "batch_hex")
        out_var = tk.StringVar(value=default_out)
        row_out = tk.Frame(win, bg=BG_DARK)
        row_out.pack(fill=tk.X, padx=16, pady=(2, 0))
        tk.Entry(row_out, textvariable=out_var, bg=BG_WIDGET, fg=FG,
                 font=("Segoe UI", 8), width=38).pack(side=tk.LEFT)
        tk.Button(row_out, text="…",
                  command=lambda: out_var.set(
                      filedialog.askdirectory(initialdir=out_var.get()) or out_var.get()),
                  bg=BG_WIDGET, fg=FG, relief=tk.FLAT, padx=4
                  ).pack(side=tk.LEFT, padx=(4, 0))

        img_var = tk.BooleanVar(value=True)
        tk.Checkbutton(win, text="Salvar imagens de cada simulação",
                       variable=img_var, bg=BG_DARK, fg=FG,
                       selectcolor=BG_WIDGET, activebackground=BG_DARK,
                       font=("Segoe UI", 9)).pack(anchor="w", padx=16, pady=(12, 0))

        tk.Label(win,
                 text="Aleatório por simulação: focos, vento (vel+dir),\n"
                      "umidade e velocidade do efetivo.\n"
                      "Usa os ajustes atuais: Nº de focos, Máx. guarnições\n"
                      "e Cenário. Imagens mostram todos os focos e guarnições.",
                 bg=BG_DARK, fg=FG_DIM, font=("Segoe UI", 8), justify=tk.LEFT
                 ).pack(anchor="w", padx=16, pady=(8, 0))

        btn_row = tk.Frame(win, bg=BG_DARK)
        btn_row.pack(fill=tk.X, padx=16, pady=16)

        def _start():
            try:
                n = int(n_var.get())
                if n < 1:
                    raise ValueError
            except (ValueError, tk.TclError):
                messagebox.showerror("Erro", "Número de simulações inválido.")
                return
            out = Path(out_var.get().strip())
            win.destroy()
            self._batch_cancel = False
            threading.Thread(
                target=self._run_batch,
                args=(n, out, img_var.get()),
                daemon=True,
            ).start()

        tk.Button(btn_row, text="Iniciar", command=_start,
                  bg=ACCENT, fg="white", relief=tk.FLAT,
                  font=("Segoe UI", 9, "bold"), padx=12, pady=5,
                  cursor="hand2").pack(side=tk.LEFT)
        tk.Button(btn_row, text="Cancelar", command=win.destroy,
                  bg=BG_WIDGET, fg=FG, relief=tk.FLAT,
                  font=("Segoe UI", 9), padx=12, pady=5
                  ).pack(side=tk.LEFT, padx=(8, 0))

    def _run_batch(self, n_sims: int, out_dir: Path, save_imgs: bool) -> None:
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            img_dir = out_dir / "images"
            if save_imgs:
                img_dir.mkdir(exist_ok=True)
        except OSError as exc:
            self._set_status(f"Lote: erro ao criar diretório — {exc}")
            return

        csv_path = out_dir / "results.csv"
        fieldnames = [
            "sim_id", "timestamp",
            "n_foci", "n_crews", "n_atendimentos", "n_reaproveitados", "max_units",
            "foci_json",
            "wind_speed_ms", "wind_from_deg",
            "fuel_moisture_mult", "crew_speed_mult",
            "first_crew_arrival_min", "containment_time_min", "t_sim_max_min",
            "area_contain_km2", "area_final_km2",
            "n_hexes_burned_contain", "n_hexes_burned_final",
            "units_json",
            "img_contain", "img_final",
        ]

        rng      = np.random.default_rng()
        mid_fpm  = 0.4 * 196.85
        valid_cells = np.where(self._fuel_ids > 0)[0]
        if len(valid_cells) == 0:
            self._set_status("Lote: nenhum hexágono combustível encontrado.")
            return

        write_header = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as fcsv:
            writer = csv.DictWriter(fcsv, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()

            for sim_id in range(n_sims):
                if getattr(self, "_batch_cancel", False):
                    self._set_status(f"Lote cancelado após {sim_id} simulações.")
                    return

                self._set_status(f"Lote: {sim_id + 1}/{n_sims}…")

                # Parâmetros aleatórios — usa os ajustes atuais da UI p/ nº de
                # focos, teto de guarnições e cenário de severidade.
                n_foci     = min(int(self._nfoci_var.get()), len(valid_cells))
                max_units  = int(self._maxunits_var.get())
                wind_speed = float(rng.uniform(0.0, 15.0))
                wind_from  = float(rng.uniform(0.0, 360.0))
                wind_rad   = np.radians(wind_from)
                U_ms       = -wind_speed * np.sin(wind_rad)
                V_ms       = -wind_speed * np.cos(wind_rad)
                U_fpm_b    = np.full(self._N, U_ms * mid_fpm)
                V_fpm_b    = np.full(self._N, V_ms * mid_fpm)
                moist_mult = float(rng.uniform(0.5, 2.0))
                speed_mult = float(rng.uniform(0.7, 1.5))
                ign_idxs   = [int(x) for x in rng.choice(
                    valid_cells, size=n_foci, replace=False)]

                # Fogo multi-fonte + despacho com reaproveitamento de guarnições
                try:
                    fire_csr  = self._build_fire_adj(
                        moist_mult, U_fpm_b, V_fpm_b,
                        wind_mult=self._wind_mult, ros_mult=self._ros_mult)
                    fire_time = dijkstra_csr_multi(*fire_csr, ign_idxs, self._N)
                    units, _need = self._dispatch_multi(
                        ign_idxs, fire_time, speed_mult, max_units)
                except Exception:
                    continue
                if not units:
                    continue

                T_contain = max(u["arrival"] for u in units)

                # Janela "sem intervenção" (fogo livre) p/ a imagem comparativa
                ft_fin = fire_time[self._fuel_ids > 0]
                ft_fin = ft_fin[np.isfinite(ft_fin)]
                N_CEL  = 200
                if len(ft_fin) >= N_CEL:
                    t_sim = float(np.sort(ft_fin)[N_CEL - 1]) * 1.05
                elif len(ft_fin) > 0:
                    t_sim = float(ft_fin.max()) * 1.05
                else:
                    t_sim = T_contain * 3.0
                t_sim = max(t_sim, T_contain * 1.3, 60.0)

                base  = self._fuel_ids > 0
                n_c   = int(np.sum(np.isfinite(fire_time) & (fire_time <= T_contain) & base))
                n_f   = int(np.sum(np.isfinite(fire_time) & (fire_time <= t_sim) & base))
                area_c = n_c * HEX_AREA_KM2
                area_f = n_f * HEX_AREA_KM2

                # Enquadramento PRÓXIMO: focos + pontos de trabalho (sem as rotas
                # inteiras até postos distantes).
                focus_pts = [(float(self._lons[g]), float(self._lats[g]))
                             for g in ign_idxs] + [u["work_pt"] for u in units]
                xs = [p[0] for p in focus_pts]; ys = [p[1] for p in focus_pts]
                span = max(max(xs) - min(xs), max(ys) - min(ys), 0.25)
                pad  = span * 0.30 + 0.10
                cxm  = (max(xs) + min(xs)) / 2; cym = (max(ys) + min(ys)) / 2
                half = span / 2 + pad
                bounds = (max(cxm - half, LON_W), min(cxm + half, LON_E),
                          max(cym - half, LAT_S), min(cym + half, LAT_N))

                n_crews = len({u["station_idx"] for u in units})
                n_reuse = len(units) - n_crews

                img_contain_rel = img_final_rel = ""
                if save_imgs:
                    img_c = img_dir / f"sim_{sim_id:05d}_contain.png"
                    img_f = img_dir / f"sim_{sim_id:05d}_final.png"
                    try:
                        self._save_batch_frame(
                            fire_time, units, ign_idxs, T_contain, bounds, img_c,
                            f"Sim {sim_id} — {n_foci} foco(s), {n_crews} guarn. "
                            f"— contenção t={T_contain:.0f} min")
                        self._save_batch_frame(
                            fire_time, [], ign_idxs, t_sim, bounds, img_f,
                            f"Sim {sim_id} — sem intervenção t={t_sim:.0f} min")
                    except Exception:
                        pass
                    img_contain_rel = str(img_c.relative_to(out_dir))
                    img_final_rel   = str(img_f.relative_to(out_dir))

                foci_json = [{"lat": round(float(self._lats[g]), 5),
                              "lon": round(float(self._lons[g]), 5), "hex": int(g)}
                             for g in ign_idxs]
                units_json = [{"station_id": CIDADES[u["station_idx"]][0],
                               "ign_hex": int(u["ign_idx"]),
                               "start_min": round(u["start_time"], 1),
                               "arrival_min": round(u["arrival"], 1)} for u in units]

                row = {
                    "sim_id":              sim_id,
                    "timestamp":           datetime.datetime.now().isoformat(timespec="seconds"),
                    "n_foci":              n_foci,
                    "n_crews":             n_crews,
                    "n_atendimentos":      len(units),
                    "n_reaproveitados":    n_reuse,
                    "max_units":           max_units,
                    "foci_json":           json.dumps(foci_json, ensure_ascii=False),
                    "wind_speed_ms":       round(wind_speed, 3),
                    "wind_from_deg":       round(wind_from, 2),
                    "fuel_moisture_mult":  round(moist_mult, 3),
                    "crew_speed_mult":     round(speed_mult, 3),
                    "first_crew_arrival_min": round(min(u["arrival"] for u in units), 2),
                    "containment_time_min": round(T_contain, 2),
                    "t_sim_max_min":       round(t_sim, 2),
                    "area_contain_km2":    round(area_c, 3),
                    "area_final_km2":      round(area_f, 3),
                    "n_hexes_burned_contain": n_c,
                    "n_hexes_burned_final":   n_f,
                    "units_json":          json.dumps(units_json, ensure_ascii=False),
                    "img_contain":         img_contain_rel,
                    "img_final":           img_final_rel,
                }
                writer.writerow(row)
                fcsv.flush()

        self._set_status(f"Lote concluído: {n_sims} simulações → {csv_path}")

    def _save_batch_frame(
        self,
        fire_time: np.ndarray,
        units: list,
        ign_idxs: list,
        t_snap: float,
        zoom_bounds: tuple,
        out_path: Path,
        title: str,
    ) -> None:
        """Salva um quadro do lote: fogo em t_snap + TODAS as guarnições e focos.

        units=[] gera o quadro "sem intervenção" (só a propagação do fogo)."""
        from matplotlib.figure import Figure as _Fig
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from shapely.geometry import box as _box

        zl, zr, zb, zt = zoom_bounds
        fig = _Fig(figsize=(7, 6), facecolor="white")
        ax  = fig.add_subplot(111)
        ax.set_facecolor("#f5f0e8")

        self._mg_gdf.plot(ax=ax, color="#f5f0e8", edgecolor="#333333",
                          lw=0.8, zorder=1)
        if self._water_gdf is not None and not self._water_gdf.empty:
            try:
                wc = gpd.clip(self._water_gdf, _box(zl, zb, zr, zt))
                if not wc.empty:
                    wc.plot(ax=ax, color="#1a78c2", alpha=0.5, zorder=2)
            except Exception:
                pass
        if self._road_segs:
            ax.add_collection(LineCollection(
                self._road_segs, colors="#c47a00", linewidths=0.6,
                alpha=0.7, zorder=3))

        # Estado do fogo + extinção pelas guarnições (discos de supressão)
        face_colors = self._face_colors_base.copy()
        burned = np.isfinite(fire_time) & (fire_time <= t_snap) & (self._fuel_ids > 0)
        extinguished = np.zeros(self._N, dtype=bool)
        for u in units:
            _p, active, _w, _s = self._unit_state(u, t_snap)
            if active <= 0:
                continue
            r_m = u["v_line"] * active * SUPP_DISPLAY_MULT
            cx, cy = u["work_pt"]
            dlon = (self._lons - cx) * m_per_lon
            dlat = (self._lats - cy) * m_per_lat
            extinguished |= burned & ((dlon * dlon + dlat * dlat) <= r_m * r_m)
        show_fire = burned & ~extinguished
        if show_fire.any():
            age = np.clip((t_snap - fire_time[show_fire]) / max(t_snap, 1), 0, 1)
            face_colors[show_fire, 0] = 1.0 - 0.55 * age
            face_colors[show_fire, 1] = np.maximum(0.5 - 0.55 * age, 0.0)
            face_colors[show_fire, 2] = 0.0
            face_colors[show_fire, 3] = 0.9
        if extinguished.any():
            face_colors[extinguished] = [0.40, 0.40, 0.42, 0.55]

        ax.add_collection(PolyCollection(
            self._all_verts, facecolors=face_colors,
            edgecolors="white", linewidths=0.15, zorder=4))

        _vis = getattr(self, "_layer_vars", {})
        if self._urb_gdf is not None and not self._urb_gdf.empty:
            try:
                uc = gpd.clip(self._urb_gdf, _box(zl, zb, zr, zt))
                if not uc.empty:
                    uc.plot(ax=ax, facecolor="#bdc3c7", edgecolor="#2c3e50",
                            linewidth=0.5, alpha=0.85, zorder=5)
            except Exception:
                pass
        if (self._munis_gdf is not None and not self._munis_gdf.empty
                and (("munis" not in _vis) or _vis["munis"].get())):
            try:
                mc = gpd.clip(self._munis_gdf, _box(zl, zb, zr, zt))
                if not mc.empty:
                    mc.boundary.plot(ax=ax, color="#555555",
                                     linewidth=0.5, alpha=0.7, zorder=5)
            except Exception:
                pass
        if ("terr" not in _vis) or _vis["terr"].get():
            self._draw_territorios(ax, lw_fill=0.4, alpha_fill=0.13, lw_edge=0.8,
                                   clip_box=(zl, zb, zr, zt))

        # Guarnições: rota, disco de supressão, contenção, posto, posição
        for u in units:
            lp, la = zip(*u["path_geo"])
            ls = "--" if u.get("role") == "defesa" else "-"
            ax.plot(lp, la, ls, color=u["color"], lw=1.6, alpha=0.9, zorder=6)
            pos, active, _w, _s = self._unit_state(u, t_snap)
            if active > 0:
                wx, wy = u["work_pt"]
                r_lon, r_lat = self._supp_radius_deg(u, active, wy)
                ax.add_patch(mpatches.Ellipse(
                    (wx, wy), 2 * r_lon, 2 * r_lat, facecolor=u["color"],
                    alpha=0.16, edgecolor=u["color"], lw=1.0, zorder=7))
            cx, cy = u["path_geo"][u["contain_idx"]]
            ax.plot([cx], [cy], "D", color="lime", ms=8, zorder=8,
                    markeredgecolor="white", markeredgewidth=0.6)
            ax.plot([u["station"][4]], [u["station"][3]], "bs", ms=8, zorder=8,
                    markeredgecolor="white", markeredgewidth=0.5)
            if pos is not None:
                ax.plot([pos[0]], [pos[1]], "o", color=u["color"], ms=7, zorder=9,
                        markeredgecolor="white", markeredgewidth=0.4)

        # Focos de ignição no topo
        ax.plot([float(self._lons[g]) for g in ign_idxs],
                [float(self._lats[g]) for g in ign_idxs], "*", color="red",
                ms=15, ls="", zorder=30, markeredgecolor="white", markeredgewidth=0.8)

        ax.set_xlim(zl, zr)
        ax.set_ylim(zb, zt)
        ax.set_xlabel("Longitude", fontsize=7)
        ax.set_ylabel("Latitude",  fontsize=7)
        ax.set_title(title, fontsize=8)
        ax.tick_params(labelsize=6)

        canvas = FigureCanvasAgg(fig)
        canvas.print_figure(str(out_path), dpi=110, bbox_inches="tight")
        fig.clear()

    # ── Utilitários ───────────────────────────────────────────────────────────
    def _set_status(self, msg: str) -> None:
        self.root.after(0, lambda: self._status_var.set(msg))


def main() -> None:
    root = tk.Tk()
    HexFireSimApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
