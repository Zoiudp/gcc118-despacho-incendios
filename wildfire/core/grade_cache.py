#!/usr/bin/env python3
"""
grade_cache.py — a grade de Minas Gerais em disco, para não pagá-la duas vezes.

Construir a grade custa ~4 minutos: lêem-se centenas de MB de shapefiles do
IBGE, recorta-se tudo para MG, faz-se o `sjoin` de combustível por hexágono,
monta-se o grafo viário e pré-calcula-se Rothermel. Nada disso muda entre uma
execução e a seguinte. Lê-se do disco em ~3 s.

O VENTO FICA DE FORA, DE PROPÓSITO
    O campo do ECMWF muda todo dia. Servir vento velho a partir de um cache
    seria um erro de correção disfarçado de otimização: a simulação pareceria
    normal e estaria errada. Por isso `_wind_grid`, `_U_fpm` e `_V_fpm` são
    descartados ao gravar e recalculados ao carregar, a partir do vento que a
    aplicação tiver buscado. Como o vento só entra na interpolação final sobre
    os hexágonos, recalculá-lo custa milissegundos.

CHAVE E VERSÃO
    A chave inclui a resolução da grade; a versão do formato invalida caches
    antigos quando o conteúdo gravado muda. Um cache que não casa é ignorado e
    reconstruído — nunca lido "mais ou menos".
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

from wildfire.paths import CACHE_DIR

# Suba ao mudar o QUE se grava. Caches de versão anterior são ignorados.
VERSAO = 3

DIR_GRADE = CACHE_DIR / "grade"

# ══════════════════════════════════════════════════════════════════════════════
# LISTA DE INCLUSÃO, não de exclusão
# ══════════════════════════════════════════════════════════════════════════════
# A primeira versão excluía uma lista de atributos e gravava o resto. Isso
# funcionava para o app headless e QUEBRAVA o simulador gráfico: figuras e
# artistas do matplotlib SÃO serializáveis, então iam para o cache junto com os
# 59.639 polígonos de hexágono e o cache de instâncias — e, ao carregar,
# `__dict__.update` trocava a figura VIVA por uma cópia morta, desligada do
# canvas. O sintoma era a janela travar ao reconstruir a grade.
#
# Com lista de inclusão, um atributo novo fica de fora por omissão, que é o lado
# seguro do erro: no máximo se reconstrói algo à toa. Estes são exatamente os
# campos que `_load_sources` + `_build_grid` produzem — nada de interface, nada
# de estado de simulação.
CHAVES = frozenset({
    # grade
    "_N", "_lons", "_lats", "_hex_tree", "_hex_neighbors",
    # atributos por hexágono
    "_fuel_ids", "_elev", "_ff_speed", "_hex_precomp", "_node_pop",
    "_protected_mask", "_protected_urb", "_protected_terr",
    # arestas pré-computadas (CSR)
    "_e_src", "_e_dst", "_e_dist", "_e_hatx", "_e_haty", "_e_tan", "_e_indptr",
    # camadas geográficas
    "_mg_gdf", "_mg_poly", "_munis_gdf", "_urb_gdf", "_water_gdf", "_veg_mg",
    "_territorios", "_pop_gdf",
    # malha viária
    "_road_segs", "_road2_segs", "_roads_merged",
    "_road_graph", "_road_nodes_arr", "_road_tree",
    # relevo bruto
    "_dem_grid",
})

# Sem estes o app não simula. Um cache que não os traga é recusado inteiro, em
# vez de deixar o app meio construído e quebrar mais tarde, longe da causa.
ESSENCIAIS = frozenset({
    "_N", "_lons", "_lats", "_hex_tree", "_fuel_ids", "_elev", "_hex_precomp",
    "_e_indptr", "_e_src", "_e_dst", "_mg_poly",
})

# Derivados do vento: recalculados após a carga (ver cabeçalho). Não estão em
# CHAVES, e esta tupla existe para zerá-los explicitamente ao carregar.
_DO_VENTO = ("_wind_grid", "_U_fpm", "_V_fpm")


def caminho(resolucao_label: str) -> Path:
    etiqueta = (resolucao_label.split("(")[0].strip().lower()
                .replace(" ", "_"))
    for de, para in (("á", "a"), ("é", "e"), ("í", "i"), ("ó", "o"),
                     ("ú", "u"), ("ã", "a"), ("ç", "c")):
        etiqueta = etiqueta.replace(de, para)
    return DIR_GRADE / f"{etiqueta}_v{VERSAO}.pkl"


def existe(resolucao_label: str) -> bool:
    return caminho(resolucao_label).exists()


def salvar(app, resolucao_label: str) -> tuple[Path, list[str]]:
    """Grava o estado do app, menos o que não serializa e menos o vento.

    Devolve (arquivo, atributos descartados). Um atributo que não serialize é
    descartado com registro, não silenciosamente: se algo essencial cair, quem
    carregar falha alto na primeira utilização, e a lista diz o quê.
    """
    estado = {k: v for k, v in app.__dict__.items() if k in CHAVES}
    descartados: list[str] = []
    for chave in list(estado):
        try:
            pickle.dumps(estado[chave])
        except Exception:
            descartados.append(chave)
            del estado[chave]
    alvo = caminho(resolucao_label)
    alvo.parent.mkdir(parents=True, exist_ok=True)
    tmp = alvo.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(estado, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(alvo)          # troca atômica: nunca se lê um cache pela metade
    return alvo, descartados


def carregar(app, resolucao_label: str) -> float | None:
    """Restaura o estado no `app`. Devolve os segundos gastos, ou None se não há
    cache utilizável. NÃO define o vento — ver `aplicar_vento`."""
    alvo = caminho(resolucao_label)
    if not alvo.exists():
        return None
    t0 = time.perf_counter()
    try:
        estado = pickle.loads(alvo.read_bytes())
    except Exception:
        return None                     # corrompido: reconstrói-se
    # Filtra TAMBÉM na leitura: um cache gravado por uma versão permissiva do
    # código não pode injetar figura, artista ou widget dentro de um app vivo.
    # A restrição vale nas duas pontas, não só na gravação.
    util = {k: v for k, v in estado.items() if k in CHAVES}
    # Um cache PARCIAL é pior que nenhum: o app ficaria meio construído e só
    # quebraria depois, longe da causa. Exige-se o essencial ou reconstrói-se.
    if not ESSENCIAIS <= util.keys():
        return None
    app.__dict__.update(util)
    # ZERA o vento, não `setdefault`: se o app já tivesse um campo de uma carga
    # anterior no mesmo processo (trocar de resolução, por exemplo), o valor
    # velho sobreviveria à troca de grade e seria interpolado sobre hexágonos
    # que não são os dele. Quem carrega é obrigado a chamar `aplicar_vento`.
    for k in _DO_VENTO:
        app.__dict__[k] = None
    return time.perf_counter() - t0


def aplicar_vento(app, wind_grid) -> None:
    """Interpola o campo de vento sobre os hexágonos (o passo que o cache pula).

    `wind_grid` é (lat, lon, u10, v10) como `_load_sources` monta, ou None para
    campo nulo. É a ÚNICA parte da grade que depende do vento, e por isso a
    única que precisa correr depois de uma carga de cache.
    """
    from scipy.interpolate import RegularGridInterpolator

    app._wind_grid = wind_grid
    n = int(getattr(app, "_N", 0) or 0)
    if not n:
        return
    if wind_grid is None:
        app._U_fpm = np.zeros(n)
        app._V_fpm = np.zeros(n)
        return
    pts = np.column_stack([app._lats, app._lons])
    lat_w, lon_w, u10, v10 = wind_grid
    mid = 0.4 * 196.85                  # m/s -> ft/min de meia-chama
    app._U_fpm = RegularGridInterpolator(
        (lat_w, lon_w), u10, bounds_error=False, fill_value=0)(pts) * mid
    app._V_fpm = RegularGridInterpolator(
        (lat_w, lon_w), v10, bounds_error=False, fill_value=0)(pts) * mid


def descreve(resolucao_label: str) -> str:
    alvo = caminho(resolucao_label)
    if not alvo.exists():
        return f"sem cache para {resolucao_label}"
    mb = alvo.stat().st_size / 1e6
    idade = (time.time() - alvo.stat().st_mtime) / 3600.0
    return f"{alvo.name} ({mb:.0f} MB, {idade:.1f} h)"


if __name__ == "__main__":
    import wildfire.core.simulador_hexagonal as S
    print(f"cache em {DIR_GRADE}")
    for rot in S.RESOLUTIONS:
        print(f"  {rot:<20} {descreve(rot)}")
