#!/usr/bin/env python3
"""
dpr_instance.py — Ponte de dados (Fase 0) para o MIP de Despacho, Posicionamento
e Roteamento (DPR).

Extrai uma INSTÂNCIA PEQUENA do problema a partir do simulador hexagonal já
construído (HexFireSimApp com a grade carregada), recortada a um retângulo
(bbox) e, opcionalmente, reamostrada para uma grade mais grossa — para caber num
solver exato (Gurobi). NÃO altera o simulador: apenas LÊ seus arrays.

A instância reúne tudo que o MIP (mip_dpr.py, Fase 2) precisa:
  - nós (hexágonos) do recorte;
  - arcos de fogo + tempo de travessia (peso de Rothermel, dist/ROS) — a mesma
    física do simulador, restrita ao recorte;
  - rede de recursos: tempos de viagem posto→nó pela malha rodoviária real;
  - focos de ignição locais;
  - peso de proteção por nó (cidades/territórios/UCs) p/ o objetivo;
  - parâmetros de recurso (água, produção de linha, serviço, velocidades).

Uso típico (com o app já com dados prontos):
    from wildfire.databridge.dpr_instance import build_instance
    inst = build_instance(app, bbox=(-44.6, -20.4, -43.4, -19.4),
                          ign_idxs=app._ignition_idxs, n_stations=8)
"""
from __future__ import annotations
import numpy as np

# Reaproveita constantes/funções do simulador (sem efeitos colaterais de import)
import wildfire.core.simulador_hexagonal as S


def _bucket_representatives(nodes, cell_m: float) -> dict:
    """Agrupa nós da malha viária em células quadradas de `cell_m` e elege um
    representante por célula — o nó mais próximo do centro da célula.

    É a tradução do "roads resolution" de [EA] (lá, 1000 m): sem isto, um
    recorte traz dezenas de milhares de posições de ataque, contra as poucas
    centenas das instâncias do artigo de referência.
    """
    if cell_m <= 0 or not nodes:
        return {v: v for v in nodes}
    buckets: dict[tuple[int, int], list] = {}
    for v in nodes:
        key = (int(round(v[0] * S.m_per_lon / cell_m)),
               int(round(v[1] * S.m_per_lat / cell_m)))
        buckets.setdefault(key, []).append(v)
    out = {}
    for (kx, ky), members in buckets.items():
        cx = kx * cell_m / S.m_per_lon
        cy = ky * cell_m / S.m_per_lat
        rep = min(members, key=lambda v: (v[0] - cx) ** 2 + (v[1] - cy) ** 2)
        for v in members:
            out[v] = rep
    return out


def build_instance(
    app,
    bbox: tuple[float, float, float, float],
    ign_idxs,
    n_stations: int = 8,
    moist_mult: float = 1.0,
    wind_mult: float = 1.0,
    ros_mult: float = 1.0,
    spd_mul: float = 1.0,
    protect_weight: float = 50.0,
    base_weight: float = 1.0,
    road_resolution_m: float = 1000.0,   # amostragem da malha ([EA]: 1000 m)
    heat_per_area: float = 18000.0,      # kJ/m² — calor por unidade de área (Byram)
    perfil_velocidade: str | None = None,
) -> dict:
    """Monta a instância do DPR recortada ao bbox = (lon_w, lat_s, lon_e, lat_n).

    Reaproveita os pesos de fogo já vetorizados (app._build_fire_adj) e o grafo
    rodoviário (app._road_network_path). Devolve um dicionário autocontido.

    perfil_velocidade : None (PADRÃO, todas as campanhas até 06/12/2026) usa
        80 km/h em toda aresta da malha. Um nome de `velocidades.PERFIS` usa a
        velocidade da classe de cada via. O cache de distâncias por posto
        inclui o perfil na chave, para um perfil não herdar as do outro.
    """
    if perfil_velocidade is None:
        peso_dijkstra = "weight"

        def peso_aresta(u, v, d):
            return float(d.get("weight", 0.0))

        def chave_cache(sid):
            return sid
    else:
        from wildfire.core.velocidades import funcao_peso
        peso_aresta = peso_dijkstra = funcao_peso(app, perfil_velocidade)

        def chave_cache(sid):
            return (sid, perfil_velocidade)
    lon_w, lat_s, lon_e, lat_n = bbox
    lons, lats = app._lons, app._lats
    N = app._N

    inside = (lons >= lon_w) & (lons <= lon_e) & (lats >= lat_s) & (lats <= lat_n)
    nodes = np.where(inside)[0]
    if len(nodes) == 0:
        raise ValueError("bbox não contém nenhum hexágono da grade atual.")

    # Remapeia índices globais → locais [0..n-1]
    remap = -np.ones(N, dtype=np.int64)
    remap[nodes] = np.arange(len(nodes))
    n = len(nodes)

    # ── Arcos de fogo (tempo de travessia) restritos ao recorte ────────────────
    indptr, dst, w = app._build_fire_adj(
        moist_mult, wind_mult=wind_mult, ros_mult=ros_mult)
    fire_arcs: list[tuple[int, int, float]] = []
    for gi in nodes:
        li = int(remap[gi])
        for k in range(int(indptr[gi]), int(indptr[gi + 1])):
            gj = int(dst[k])
            wk = float(w[k])
            if remap[gj] >= 0 and np.isfinite(wk):
                fire_arcs.append((li, int(remap[gj]), wk))

    # ── Focos locais ───────────────────────────────────────────────────────────
    foci = [int(remap[g]) for g in ign_idxs if remap[int(g)] >= 0]
    if not foci:
        # se nenhum foco cai no recorte, usa o hexágono central
        cxm, cym = (lon_w + lon_e) / 2, (lat_s + lat_n) / 2
        foci = [int(np.argmin((lons[nodes] - cxm) ** 2 + (lats[nodes] - cym) ** 2))]

    # ── Peso de proteção por nó (objetivo) ─────────────────────────────────────
    prot = (app._protected_mask[nodes] if app._protected_mask is not None
            else np.zeros(n, dtype=bool))
    node_weight = np.where(prot, protect_weight, base_weight).astype(float)

    # ── Rede de recursos: postos candidatos + tempos posto→nó (rodoviário) ─────
    # Escolhe os n_stations postos mais próximos do centro do recorte.
    cxm, cym = (lon_w + lon_e) / 2, (lat_s + lat_n) / 2
    d2 = ((S.STA_LATS - cym) ** 2 +
          ((S.STA_LONS - cxm) * np.cos(np.radians(cym))) ** 2)
    station_ids = [int(i) for i in np.argsort(d2)[:n_stations]]

    # Tempos posto→nó: UMA Dijkstra single-source por posto na malha viária
    # (O(postos) em vez de O(postos×nós)), + entrada/saída fora de estrada.
    def _offroad(lon1, lat1, lon2, lat2):
        dlat = (lat2 - lat1) * S.m_per_lat
        dlon = (lon2 - lon1) * S.m_per_lon
        return np.hypot(dlat, dlon) / S.SPEED_OFFROAD_BASE

    travel = {}            # (station_id, local_node) -> minutos
    G    = app._road_graph
    narr = app._road_nodes_arr
    tree = app._road_tree
    if G is not None and tree is not None:
        import networkx as nx
        # cache por posto das distâncias rodoviárias (grafo é estático) —
        # essencial p/ amostrar muitas instâncias (treino RL) sem recomputar
        if not hasattr(app, "_station_dlen_cache"):
            app._station_dlen_cache = {}
        # nó rodoviário mais próximo de cada nó da grade (1 consulta vetorizada)
        _, road_of_node = tree.query(np.column_stack([lons[nodes], lats[nodes]]))
        for sid in station_ids:
            s = S.CIDADES[sid]
            _, i_sta = tree.query([s[4], s[3]])
            sta_node = tuple(narr[i_sta])
            dlen = app._station_dlen_cache.get(chave_cache(sid))
            if dlen is None:
                dlen = nx.single_source_dijkstra_path_length(
                    G, sta_node, weight=peso_dijkstra)
                app._station_dlen_cache[chave_cache(sid)] = dlen
            t_entry = _offroad(s[4], s[3], sta_node[0], sta_node[1])
            for li, gi in enumerate(nodes):
                rnode = tuple(narr[road_of_node[li]])
                t_road = dlen.get(rnode, np.inf)
                t_exit = _offroad(rnode[0], rnode[1], float(lons[gi]), float(lats[gi]))
                if np.isfinite(t_road):
                    t_min = (t_entry + t_road + t_exit) / spd_mul
                else:
                    t_min = _offroad(s[4], s[3], float(lons[gi]),
                                     float(lats[gi])) / spd_mul
                travel[(sid, li)] = float(t_min)
    else:
        for sid in station_ids:
            s = S.CIDADES[sid]
            for li, gi in enumerate(nodes):
                travel[(sid, li)] = float(
                    _offroad(s[4], s[3], float(lons[gi]), float(lats[gi])) / spd_mul)

    # ── Rede de recursos G^r: posições de ataque sobre a malha viária ─────────
    # Fidelidade a [EA]: as posições de ataque são nós da malha viária (lá,
    # amostrada a 1000 m), NÃO células da grade de fogo — a guarnição só ataca
    # de onde consegue chegar. Constrói-se o subgrafo viário dentro do recorte,
    # com os tempos de percurso dos arcos, e os tempos posto→posição.
    res_net = None
    station_pos: dict[int, int] = {}
    travel_pos: dict[tuple[int, int], float] = {}
    if G is not None and tree is not None:
        import networkx as nx
        raw_nodes = [v for v in G.nodes
                     if lon_w <= v[0] <= lon_e and lat_s <= v[1] <= lat_n]
        # AMOSTRAGEM da malha (como [EA], "roads resolution 1000 m"): os
        # vértices das polilinhas do BC250 são densos demais — um recorte de
        # 0,35° traz ~10 mil nós, contra os 252 da instância de [EA], e nenhum
        # método fecharia. Agrupam-se os nós em células de `road_resolution_m`
        # e mantém-se um representante por célula; cada arco original vira um
        # arco entre os representantes das pontas, guardando o MENOR tempo.
        pos_of = _bucket_representatives(raw_nodes, road_resolution_m)
        road_nodes = sorted({pos_of[v] for v in raw_nodes},
                            key=lambda r: (r[1], r[0]))
        if road_nodes:
            idx_of = {v: k for k, v in enumerate(road_nodes)}
            best: dict[tuple[int, int], float] = {}
            for u, v, d in G.edges(data=True):
                if u not in pos_of or v not in pos_of:
                    continue
                a, b = idx_of[pos_of[u]], idx_of[pos_of[v]]
                if a == b:                      # arco interno a uma célula
                    continue
                key = (a, b) if a < b else (b, a)
                w = peso_aresta(u, v, d) / spd_mul
                if key not in best or w < best[key]:
                    best[key] = w
            res_arcs = [(a, b, w) for (a, b), w in best.items()]
            pos_of = {v: idx_of[r] for v, r in pos_of.items()}
            res_net = {
                "lons": np.array([v[0] for v in road_nodes], dtype=float),
                "lats": np.array([v[1] for v in road_nodes], dtype=float),
                "arcs": res_arcs,
            }
            # posto → posição: a Dijkstra por posto já está memorizada acima.
            # Guarda-se também o NÓ DE ENTRADA de cada posto na malha: sem ele
            # não existe caminho da base até a primeira posição de ataque, e a
            # segurança da primeira perna fica impossível de verificar — foi
            # essa a razão técnica da isenção que [EA] e [IA] não têm.
            for sid in station_ids:
                s = S.CIDADES[sid]
                _, i_sta = tree.query([s[4], s[3]])
                sta_node = tuple(narr[i_sta])
                dlen = app._station_dlen_cache.get(chave_cache(sid))
                if dlen is None:
                    dlen = nx.single_source_dijkstra_path_length(
                        G, sta_node, weight=peso_dijkstra)
                    app._station_dlen_cache[chave_cache(sid)] = dlen
                t_entry = _offroad(s[4], s[3], sta_node[0], sta_node[1])
                # No de entrada do posto DENTRO do recorte. Usar o vizinho
                # da malha inteira (`sta_node`) nao serve: postos cujo acesso
                # fica fora da janela nao tem representante amostrado, e o
                # mapa sairia vazio — foi o que aconteceu na 1a tentativa.
                # Toma-se o no de G^r mais proximo do posto.
                d2 = [(v[0] - s[4]) ** 2 + (v[1] - s[3]) ** 2
                      for v in road_nodes]
                if d2:
                    station_pos[int(sid)] = int(min(range(len(d2)),
                                                    key=d2.__getitem__))
                for k, v in enumerate(road_nodes):
                    t_road = dlen.get(v, np.inf)
                    travel_pos[(sid, k)] = float(
                        (t_entry + t_road) / spd_mul if np.isfinite(t_road)
                        else _offroad(s[4], s[3], v[0], v[1]) / spd_mul)

    fuel_local = app._fuel_ids[nodes].astype(int)

    # ── Comprimento de chama por célula (Byram) — insumo de segurança ─────────────
    # ROS por nó = maior taxa entre os arcos incidentes (frente de cabeça).
    # Intensidade de linha de fogo I = HA·R [kW/m] (forma de Byram usada por
    # Alvelos/pyO3F); comprimento de chama L = 0,0775·I^0,46 [m] (Byram, 1959).
    loc_lon = lons[nodes].astype(float); loc_lat = lats[nodes].astype(float)
    node_ros = np.zeros(n)               # m/min
    for (i, j, t) in fire_arcs:
        if t > 0:
            dlat = (loc_lat[j] - loc_lat[i]) * S.m_per_lat
            dlon = (loc_lon[j] - loc_lon[i]) * S.m_per_lon
            ros = float(np.hypot(dlat, dlon)) / t
            if ros > node_ros[i]: node_ros[i] = ros
            if ros > node_ros[j]: node_ros[j] = ros
    fireline_kw = heat_per_area * (node_ros / 60.0)     # I [kW/m], R em m/s
    node_flame = 0.0775 * np.power(np.maximum(fireline_kw, 0.0), 0.46)  # L [m]

    # ── Porte da instância (T4 do plano; alimenta a Tabela `tab:redes`) ────────
    # |N^f|,|A^f| da rede de fogo recortada e |N^r|,|A^r| da rede de recursos.
    # O porte declarado tem de ser o da rede que os métodos REALMENTE usam, isto
    # é, a malha já amostrada a `road_resolution_m` — e não a contagem bruta dos
    # vértices do BC250, que é uma ordem de grandeza maior e não corresponde a
    # posição de ataque alguma.
    n_road_nodes = len(res_net["lons"]) if res_net else 0
    n_road_arcs = len(res_net["arcs"]) if res_net else 0

    inst = {
        "n_nodes":     n,
        "node_global": nodes.tolist(),
        "lons":        lons[nodes].astype(float),
        "lats":        lats[nodes].astype(float),
        "fuel_id":     fuel_local,
        "fire_arcs":   fire_arcs,            # (i, j, tempo_min)
        "foci":        foci,                 # nós locais de ignição
        "node_weight": node_weight,          # peso no objetivo (proteção)
        # população por célula (IBGE 1 km agregado). Objetivo PRÓPRIO
        # ("pessoas em risco"), separado do peso de proteção.
        "node_pop":    (app._node_pop[nodes].astype(float)
                        if getattr(app, "_node_pop", None) is not None
                        else np.zeros(n, dtype=float)),
        "protected":   prot.astype(bool),
        "node_flame":  node_flame.astype(float),   # comprimento de chama [m]
        "stations":    station_ids,          # ids globais em CIDADES
        "travel":      travel,               # posto → CÉLULA [min] (legado)
        "travel_pos":  travel_pos,           # posto → POSIÇÃO de G^r [min]
        "res_net":     res_net,              # G^r: posições e arcos de [EA]
        # nó de G^r por onde cada posto entra na malha viária
        "station_pos": station_pos,
        # Porte explícito da instância (parecer: "indicar o tamanho da rede")
        "sizes": {
            "N_f": n,                        # nós da rede de fogo
            "A_f": len(fire_arcs),           # arcos da rede de fogo
            "N_r": n_road_nodes,             # nós da malha viária no recorte
            "A_r": n_road_arcs,              # arcos da malha viária no recorte
            "n_stations": len(station_ids),
        },
        "params": {
            "hex_area_km2":   S.HEX_AREA_KM2,
            "fireline_km":    S.UNIT_FIRELINE_KM,
            "water_tank_l":   S.WATER_TANK_L,
            "water_use_lpm":  S.WATER_USE_LPM,
            "refill_min":     S.REFILL_TIME_MIN,
            "service_min":    S.SERVICE_MIN,
            "horizon_min":    90.0,          # janela de ataque inicial (Alvelos)
            # ── Parâmetros do ataque estendido [EA] (T4) ──────────────────────
            # Valores por omissão; cada Resource pode sobrepô-los. Ficam aqui
            # para que a instância gravada seja autocontida.
            "ea_horizon_min": 360.0,         # T do ataque estendido
            "ea_g_r":         3.0,           # máx. de ataques por unidade
            "ea_prep_direct_min":   30.0,    # n^r, [EA] Tab. 2
            "ea_prep_indirect_min":  5.0,
            "ea_attack_min":  15.0,          # d^r (engajamento deste projeto)
            "ea_fire_delay_min": 180.0,      # t^fr, [EA] Tab. 2
            # a^r preenchido LOGO ABAIXO, derivado do espaçamento da grade.
            # O 1000.0 aqui é só o valor de [EA] Tab. 2, mantido como registro
            # — ele vale para a grade de 2000 m do capítulo, não para a nossa.
            "ea_attack_radius_m":  1000.0,   # a^r — SOBRESCRITO adiante
            "ea_safety_radius_m":   500.0,   # s^r
            # geometria, para que o avaliador não dependa do simulador
            "m_per_lat":       S.m_per_lat,
            "m_per_lon":       S.m_per_lon,
            "speed_offroad_mpm": S.SPEED_OFFROAD_BASE,
            "perfil_velocidade": perfil_velocidade,
        },
        "bbox": bbox,
    }
    # a^r DERIVADO da geometria — uma definição só, aqui, de onde os cinco
    # leitores do parâmetro (candidatas, PRH, ALNS, GUI, rl_env) o herdam.
    # Copiar os 1000 m de [EA] sobre a nossa grade de 3471 m fazia 66% das
    # posições de G^r não cobrirem célula alguma. Ver `ea_model.raio_ataque`.
    from wildfire.core.ea_model import raio_ataque
    inst["params"]["ea_attack_radius_m"] = raio_ataque(inst)
    return inst


if __name__ == "__main__":   # teste rápido de fumaça (requer app com grade)
    print("dpr_instance: módulo de ponte de dados (Fase 0). "
          "Importe build_instance a partir de um HexFireSimApp já carregado.")
