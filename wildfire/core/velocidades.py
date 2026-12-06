# -*- coding: utf-8 -*-
"""Velocidade das guarnições por tipo de via (perfis de velocidade).

O PROBLEMA
    Até 06/12/2026, toda aresta da malha viária usava 80 km/h
    (`simulador_hexagonal.SPEED_ROAD_BASE`), fosse rodovia federal ou estrada
    de terra. O autor pediu dois conjuntos de velocidade por tipo de via:
    um estimado para o Brasil e um tomado de planos municipais portugueses
    (Bragança), ambos informados por ele e ainda não conferidos na fonte.
A REGRA
    1. Cada aresta do grafo viário recebe uma CLASSE, tirada dos atributos do
       BC250 (`rod_trecho_rodoviario_l`): tipovia, jurisdicao, revestimen. A
       aresta cujo ponto médio cai na mancha urbana (área densamente
       edificada do BC250) é "urbano". O atributo "em perímetro urbano" do
       BC250 está vazio em Minas Gerais e o limite de velocidade também.
    2. Um PERFIL dá uma velocidade [km/h] por classe. O tempo da aresta é a
       distância dividida por ela. Fora da malha continua valendo
       `SPEED_OFFROAD_BASE` (15 km/h): nenhum dos conjuntos a define.
    3. O perfil entra por `build_instance(perfil_velocidade=...)`, que é None
       por padrão: sem ele a instância é a de sempre, bit a bit.
O MAPEAMENTO CLASSE -> TIPO DE VIA é decisão deste trabalho (ver PERFIS).
O QUE NÃO É
    Não usa declividade, tráfego nem tipo de viatura. O fator de declividade
    pede uma relação velocidade-rampa com fonte e um relevo mais fino que o
    DEM do projeto (~300 m); fica de fora até haver os dois.

Medido em 06/12/2026 na malha do BC250 em Minas Gerais (261 mil km):
revestimento primário 58%, pavimentado 33%, leito natural 9%; autoestrada
2,8 mil km; jurisdição desconhecida em 44% da extensão.
"""
from __future__ import annotations

import numpy as np

# Classes base, da mais rápida à mais lenta. A ordem resolve conflito quando
# dois trechos do BC250 dão a mesma aresta arredondada: vale a melhor via.
CLASSES = ("autoestrada", "pav_federal", "pav_estadual", "pav_municipal",
           "primario", "leito_natural", "desconhecido", "urbano")

# Velocidades [km/h] por classe. "urbano" vale para qualquer via dentro da
# mancha urbana. Valores informados pelo autor em 06/12/2026.
PERFIS: dict[str, dict[str, float]] = {
    # Brasil estimado: área urbana 35, rodovia pavimentada 80, estrada rural 45,
    # estrada florestal 25. Decisões de mapeamento: pavimentada municipal e
    # revestimento primário (cascalho) = estrada rural; leito natural (terra) =
    # estrada florestal; desconhecido = estrada rural.
    "brasil_estimado": {"autoestrada": 80.0, "pav_federal": 80.0,
                        "pav_estadual": 80.0, "pav_municipal": 45.0,
                        "primario": 45.0, "leito_natural": 25.0,
                        "desconhecido": 45.0, "urbano": 35.0},
    # Bragança (Portugal), plano municipal de defesa da floresta: autoestrada
    # 85, itinerário principal 80, estrada nacional 45, estrada municipal 35,
    # via florestal 30. Decisões de mapeamento: pavimentada federal =
    # itinerário principal; pavimentada estadual ou de jurisdição desconhecida
    # = estrada nacional; pavimentada municipal e área urbana = estrada
    # municipal; sem pavimento (primário ou leito natural) = via florestal.
    "braganca": {"autoestrada": 85.0, "pav_federal": 80.0, "pav_estadual": 45.0,
                 "pav_municipal": 35.0, "primario": 30.0, "leito_natural": 30.0,
                 "desconhecido": 35.0, "urbano": 35.0},
    # Controle: tudo a 80 km/h. Tem de reproduzir o padrão (perfil None) bit a
    # bit; é a verificação de que a troca do peso não muda mais nada.
    "uniforme_80": {c: 80.0 for c in CLASSES},
}


def classe_da_via(tipovia, jurisdicao, revestimento) -> str:
    """Classe base de um trecho do BC250 (sem considerar a mancha urbana)."""
    tipovia = str(tipovia or "")
    jur = str(jurisdicao or "")
    rev = str(revestimento or "")
    if tipovia == "Autoestrada":
        return "autoestrada"
    if rev == "Pavimentado":
        if jur == "Federal":
            return "pav_federal"
        if jur == "Municipal":
            return "pav_municipal"
        return "pav_estadual"
    if rev.startswith("Revestimento prim"):
        return "primario"
    if rev.startswith("Sem revestimento"):
        return "leito_natural"
    return "desconhecido"


def _chave(a, b):
    return (a, b) if a <= b else (b, a)


def anota_classes(app) -> dict:
    """Classe de cada aresta do grafo viário do app, memorizada em
    `app._road_classes`. Percorre os trechos do BC250 com o MESMO
    arredondamento de `HexFireSimApp._build_road_graph` (3 casas decimais) e
    só classifica arestas que existem no grafo. Devolve também a cobertura."""
    if getattr(app, "_road_classes", None) is not None:
        return app._road_classes
    import geopandas as gpd
    import shapely
    from shapely.strtree import STRtree

    from wildfire.core import simulador_hexagonal as S

    G = app._road_graph
    rdf = gpd.read_file(S.ROAD_SHP, bbox=(S.LON_W, S.LAT_S, S.LON_E, S.LAT_N))
    alvo = getattr(app, "_mg_gdf", None)
    if alvo is not None and rdf.crs != alvo.crs:
        rdf = rdf.to_crs(alvo.crs)
    rank = {c: k for k, c in enumerate(CLASSES)}
    classes: dict[tuple, str] = {}
    exp = rdf.explode(index_parts=False)
    cls_linha = [classe_da_via(t, j, r) for t, j, r in
                 zip(exp["tipovia"], exp["jurisdicao"], exp["revestimen"])]
    for geom, cls in zip(exp.geometry.values, cls_linha):
        if geom is None or shapely.is_empty(geom):
            continue
        xy = shapely.get_coordinates(geom)
        for k in range(len(xy) - 1):
            a = (round(float(xy[k, 0]), 3), round(float(xy[k, 1]), 3))
            b = (round(float(xy[k + 1, 0]), 3), round(float(xy[k + 1, 1]), 3))
            if a == b or not G.has_edge(a, b):
                continue
            key = _chave(a, b)
            if key not in classes or rank[cls] < rank[classes[key]]:
                classes[key] = cls
    # mancha urbana: ponto médio da aresta dentro de área densamente edificada
    urb = getattr(app, "_urb_gdf", None)
    n_urb = 0
    if urb is not None and len(urb):
        arvore = STRtree(list(urb.geometry.values))
        chaves = [_chave(u, v) for u, v in G.edges]
        meio = shapely.points([((u[0] + v[0]) / 2, (u[1] + v[1]) / 2) for u, v in chaves])
        par = arvore.query(meio, predicate="within")
        for i in np.unique(par[0]):
            classes[chaves[int(i)]] = "urbano"
            n_urb += 1
    n_g = G.number_of_edges()
    app._road_classes = classes
    app._road_classes_cobertura = dict(
        arestas=n_g, classificadas=len(classes), urbanas=n_urb,
        sem_classe=n_g - len(classes))
    return classes


def funcao_peso(app, perfil: str):
    """Peso [min] de uma aresta (u, v, d) do grafo viário sob o perfil."""
    from wildfire.core import simulador_hexagonal as S
    if perfil not in PERFIS:
        raise KeyError("perfil de velocidade desconhecido: %r" % perfil)
    classes = anota_classes(app)
    vel = {c: v * 1000.0 / 60.0 for c, v in PERFIS[perfil].items()}   # m/min
    padrao = vel["desconhecido"]

    def peso(u, v, d):
        dist = d.get("dist")
        if dist is None:
            dist = float(d["weight"]) * S.SPEED_ROAD_BASE
        return float(dist) / vel.get(classes.get(_chave(u, v), "desconhecido"), padrao)
    return peso
