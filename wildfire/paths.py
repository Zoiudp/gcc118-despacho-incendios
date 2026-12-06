"""Caminhos centrais do projeto.

Fonte única de verdade para a raiz, os dados e as figuras, de modo que os módulos
não dependam da própria posição dentro do pacote. Importe daqui em vez de montar
caminhos relativos a ``__file__``:

    from wildfire.paths import RL_DATA, FIGURES_DIR
"""
import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent          # .../wildfire
PROJECT_ROOT = PACKAGE_DIR.parent                      # .../Mestrado
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Subpastas de dados (ver README na raiz)
RL_DATA = DATA_DIR / "rl_data"          # instâncias, modelos treinados, CSV/PNG de comparação
WIND_CACHE = DATA_DIR / "wind_cache"    # cache diário de vento do ECMWF
CACHE_DIR = DATA_DIR / "cache"          # caches diversos
TERRITORIOS = DATA_DIR / "territorios"  # shapefiles/gpkg de cidades, TIs, UCs
ALTIMETRIA = DATA_DIR / "altimetria"    # DEM em cache
VEGE_MG = DATA_DIR / "vege_mg"          # recortes de vegetação
POP_IBGE = DATA_DIR / "pop_ibge"        # grade populacional de 1 km do IBGE (BR1KM)
POSTOS_CBM = DATA_DIR / "postos_cbm"    # unidades dos corpos de bombeiros estaduais


# ── Bases geoespaciais externas (não versionadas) ─────────────────────────────
# Os shapefiles do BC250/IBGE e o recorte de vegetação são grandes demais para o
# repositório e viviam em C:\Users\drodm\Downloads, fora dele — se a pasta é
# limpa, NADA de novo pode ser construído (a grade não carrega). A resolução
# passa a ser, nesta ordem:
#   1. variável de ambiente (WILDFIRE_BC250_DIR / WILDFIRE_VEGE_SHP);
#   2. dentro do repositório, em data/bc250 e data/vege_area;
#   3. o caminho histórico em Downloads.
# Assim a base pode ser restaurada em qualquer um dos três lugares.
_LEGACY_BC250 = Path(r"C:\Users\drodm\Downloads\bc_250_shapefiles_2026_03_03")
_LEGACY_VEGE = Path(r"C:\Users\drodm\Downloads\vegetações\vege_area\vege_area.shp")


def _first_existing(*candidates: Path | None) -> Path:
    """Primeiro caminho que existe; se nenhum existir, devolve o primeiro
    candidato válido — assim a mensagem de erro aponta o lugar preferencial,
    e não o histórico."""
    opts = [c for c in candidates if c is not None]
    for c in opts:
        if c.exists():
            return c
    return opts[0]


def bc250_dir() -> Path:
    env = os.environ.get("WILDFIRE_BC250_DIR")
    return _first_existing(Path(env) if env else None,
                           DATA_DIR / "bc250", _LEGACY_BC250)


def vege_shp() -> Path:
    env = os.environ.get("WILDFIRE_VEGE_SHP")
    return _first_existing(Path(env) if env else None,
                           DATA_DIR / "vege_area" / "vege_area.shp",
                           _LEGACY_VEGE)


def vege_ponto_shp() -> Path:
    """Pontos do levantamento fitogeográfico (IBGE/Radambrasil) — camada irmã
    da de áreas, usada pelo recorte tabular em geoprep."""
    env = os.environ.get("WILDFIRE_VEGE_PONTO_SHP")
    return _first_existing(
        Path(env) if env else None,
        DATA_DIR / "vege_ponto" / "vege_ponto.shp",
        Path(r"C:\Users\drodm\Downloads\vegetações\vege_ponto\vege_ponto.shp"))


BC250_DIR = bc250_dir()
VEGE_SHP = vege_shp()
VEGE_PONTO_SHP = vege_ponto_shp()
