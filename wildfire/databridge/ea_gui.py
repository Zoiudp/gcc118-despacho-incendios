#!/usr/bin/env python3
"""
ea_gui.py — ponte entre os métodos de ataque estendido e o simulador gráfico.

O simulador hexagonal foi escrito antes do modelo de [EA] e tem despacho
próprio (`_dispatch_multi`), com semântica diferente: sem teto $g^r$, sem
posições de ataque sobre a rede viária $G^r$, sem janelas de ataque direto e
indireto, sem conjuntos de segurança e sem a cascata $Z_1 \\to Z_3 \\to Z_4$.
Este módulo faz a tradução nos dois sentidos para que a GUI anime os planos
produzidos por PRH, GRASP, ALNS e busca em feixe:

    GUI  --(foco + recorte)-->  instância de [EA]
    plano de [EA]  --(pernas + tempos de chegada do fogo)-->  GUI

DOIS PONTOS DE CUIDADO

  1. A GEOMETRIA vem da malha viária; os TEMPOS vêm do avaliador. O traçado de
     uma perna é o caminho real sobre as estradas, mas os instantes são
     reescalados para terminar exatamente no `t_arrive` que o avaliador
     calculou. Sem isso a animação contaria uma história diferente da dos
     números — e este projeto já teve esse problema quando cada componente
     mantinha seu próprio relógio.

  2. O fogo exibido é o `t_fire` DO AVALIADOR nas células da instância, e o
     fogo livre da GUI fora dela. A GUI não recalcula barreiras: quem decide o
     que queima é o mesmo avaliador que pontua os métodos.

Fica em `databridge` porque é exatamente isso: adaptação entre o simulador e o
modelo, sem lógica de decisão própria.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Sequence

import numpy as np

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import (BARRIER_DIRECT, EA_INDIRECT, EvalResult,
                                    Plan, Unit, evaluate, free_arrival,
                                    make_units)

KW = dict(water_capacity=False)

# Nome exibido -> chave interna. A PRH encabeça por ser a referência da
# literatura (Alvelos et al.), contra a qual tudo o mais é comparado.
METODOS_GUI = {
    "PRH (referência)":  "prh",
    "gulosa-regret":     "regret",
    "GRASP":             "grasp",
    "ALNS":              "alns",
    "feixe iterado":     "beam",
    "sem intervenção":   "nada",
}


def _resolvedor(chave: str) -> Callable:
    """Devolve fn(inst, units, horizon, budget_s, seed) -> EvalResult."""
    if chave == "nada":
        return lambda i, u, h, b, s: evaluate(i, Plan(u, {}), h, **KW)
    if chave == "prh":
        from wildfire.heuristics import prh as PRH
        return lambda i, u, h, b, s: PRH.solve_prh(i, u, h, **KW)[1]
    if chave == "regret":
        from wildfire.heuristics.ea.construct import greedy_regret
        return lambda i, u, h, b, s: greedy_regret(i, u, h, **KW).res
    if chave == "grasp":
        from wildfire.heuristics.ea import grasp
        return lambda i, u, h, b, s: grasp.solve(i, u, h, b, s, **KW).res
    if chave == "alns":
        from wildfire.heuristics.ea import alns
        return lambda i, u, h, b, s: alns.solve(i, u, h, b, s, **KW).res
    if chave == "beam":
        from wildfire.heuristics.ea import beam
        return lambda i, u, h, b, s: beam.solve(i, u, h, b, s, **KW).res
    raise ValueError(f"método desconhecido: {chave}")


# ══════════════════════════════════════════════════════════════════════════════
# Geometria e tempos das pernas
# ══════════════════════════════════════════════════════════════════════════════
def _tempos_ao_longo(coords: Sequence[tuple[float, float]], inicio: float,
                     total: float) -> list[float]:
    """Distribui `total` minutos ao longo da polilinha, por comprimento.

    O avaliador dá o tempo da perna inteira, não de cada segmento. Repartir
    proporcionalmente ao comprimento é a leitura mais simples que preserva o
    instante de chegada -- que é o que precisa bater com os números.
    """
    if len(coords) < 2:
        return [inicio]
    lat_m = float(np.mean([c[1] for c in coords]))
    cos = max(np.cos(np.radians(lat_m)), 0.1)
    d = [0.0]
    for (x0, y0), (x1, y1) in zip(coords, coords[1:]):
        d.append(d[-1] + float(np.hypot((x1 - x0) * cos, y1 - y0)))
    if d[-1] <= 0:
        return [inicio + total * k / (len(coords) - 1)
                for k in range(len(coords))]
    return [inicio + total * (v / d[-1]) for v in d]


def _geo_posto_ate(app, sta_lon: float, sta_lat: float,
                   lon: float, lat: float) -> list[tuple[float, float]]:
    """Traçado do posto até a primeira posição de ataque, pelas estradas."""
    try:
        rr = app._road_network_path(sta_lon, sta_lat, lon, lat)
    except Exception:
        rr = None
    if rr is None:
        return [(sta_lon, sta_lat), (lon, lat)]
    geo = [(float(a), float(b)) for a, b in rr[0]]
    return geo if len(geo) >= 2 else [(sta_lon, sta_lat), (lon, lat)]


def pernas(app, inst: dict, res: EvalResult, units: Sequence[Unit],
           ign_idx: int, cores: Sequence[str]) -> list[dict]:
    """Plano de [EA] -> lista de "pernas" no formato que a animação consome.

    Uma perna por ATAQUE (não por unidade): é assim que a GUI já representa o
    reaproveitamento de guarnições, e casa naturalmente com o múltiplo ataque.
    """
    import wildfire.core.simulador_hexagonal as S

    plons, plats = EA.position_coords(inst)
    por_unidade = {u.idx: u for u in units}
    legs: list[dict] = []

    for k, (uid, seq) in enumerate(sorted(res.plan.routes.items())):
        if not seq:
            continue
        unidade = por_unidade[uid]
        recurso = unidade.resource
        sta = S.CIDADES[int(unidade.station_id)]
        sta_lon, sta_lat = float(sta[4]), float(sta[3])
        cor = cores[k % len(cores)]
        anterior: int | None = None
        t_livre = float(recurso.n_r)          # sai do posto após a preparação

        for atq in seq:
            lon, lat = float(plons[atq.pos]), float(plats[atq.pos])
            if anterior is None:
                geo = _geo_posto_ate(app, sta_lon, sta_lat, lon, lat)
            else:
                caminho = EA.move_path(inst, anterior, atq.pos)
                geo = [(float(plons[q]), float(plats[q])) for q in caminho]
                if len(geo) < 2:
                    geo = [(float(plons[anterior]), float(plats[anterior])),
                           (lon, lat)]

            chegada = float(atq.t_arrive if atq.t_arrive is not None else t_livre)
            partida = float(atq.t_depart if atq.t_depart is not None
                            else chegada + recurso.d_r)
            viagem = max(chegada - t_livre, 0.0)
            tempos = _tempos_ao_longo(geo, 0.0, viagem)

            _, h = app._hex_tree.query([lon, lat])
            v_line = S.fuel_line_rate_m_per_min(app._fuel_ids[int(h)])
            servico = max(partida - chegada, 1e-6)

            legs.append(dict(
                station_idx=int(unidade.station_id), station=sta, color=cor,
                role=("ataque direto" if recurso.attack == "D"
                      else "ataque indireto"),
                path_geo=geo, path_times=tempos,
                approach_geo=geo, approach_times=tempos,
                contain_idx=len(geo) - 1, work_pt=(lon, lat), v_line=v_line,
                travel_min=viagem, work_min=max(servico, 1e-6),
                start_time=t_livre, service=servico, arrival=chegada,
                end_time=partida, T_contain=chegada, ign_idx=int(ign_idx),
                road_names=[], seg_names=[],
                # extras de [EA], para rótulos e depuração
                ea_unit=int(uid), ea_pos=int(atq.pos),
                ea_ordem=len(legs) + 1))
            anterior = atq.pos
            t_livre = partida

    return legs


# ══════════════════════════════════════════════════════════════════════════════
# Resolução completa, a partir do estado da GUI
# ══════════════════════════════════════════════════════════════════════════════
def diagnostico_cobertura(inst: dict, horizon: float) -> dict:
    """A instância tem o que decidir, ou o modelo degenerou nesta resolução?

    [EA] pressupõe que um ataque faça diferença em pelo menos uma célula. Numa
    grade grossa a célula fica muito maior que o alcance a^r = 1000 m (~3,1 km²)
    e quase nenhuma posição de estrada cobre centro de célula algum: nenhum
    método acha o que fazer, o plano sai vazio e a janela parece travada.

    O GATILHO É A COBERTURA MEDIDA, NÃO A RAZÃO DE ÁREAS. Medir por área foi a
    primeira tentativa e deu falso positivo: o rótulo "~2 km" é o CIRCUNRAIO,
    então a célula tem 10,4 km² e a razão passa de 3, embora ali o modelo
    funcione bem (52 candidatas, redução de 83%). O que decide é se existe
    alguma posição capaz de cobrir alguma célula ameaçada.

    Escalar a^r com a célula "resolveria" o sintoma e falsificaria o modelo: um
    ataque passaria a salvar a célula inteira com uma linha de 3,1 km².
    Prefere-se avisar.
    """
    from wildfire.heuristics.ea.construct import candidatas

    a_r = float(inst["params"].get("ea_attack_radius_m", 1000.0))
    n_pos = EA.n_positions(inst)
    amostra = range(min(n_pos, 400))
    cob = [len(EA.covered_cells(inst, p, a_r)) for p in amostra]
    cand = candidatas(inst, horizon)
    # células ameaçadas que ALGUMA candidata alcança: é o teto do que qualquer
    # método pode salvar nesta instância
    b0 = free_arrival(inst)
    ameacadas = {i for i in range(inst["n_nodes"]) if b0[i] <= horizon}
    alcancaveis = set()
    for p in cand:
        alcancaveis |= {int(c) for c in EA.covered_cells(inst, p, a_r)}
    alcancaveis &= ameacadas
    area_celula = float(inst["params"].get("hex_area_km2", 0.0))
    area_ataque = np.pi * (a_r / 1000.0) ** 2
    return dict(
        n_candidatas=len(cand), n_posicoes=n_pos,
        cobertura_mediana=float(np.median(cob)) if cob else 0.0,
        cobertura_max=int(max(cob)) if cob else 0,
        n_ameacadas=len(ameacadas), n_alcancaveis=len(alcancaveis),
        area_celula_km2=area_celula, area_ataque_km2=area_ataque,
        razao=(area_celula / area_ataque if area_ataque > 0 else float("inf")),
        degenerado=(len(alcancaveis) == 0))


def _instancia(app, ign_idxs, half, n_postos, ros_mult):
    """Instância do recorte, MEMORIZADA no app.

    Construí-la custa ~15-25 s (recorte, malha viária amostrada a 1000 m e um
    Dijkstra por posto). Trocar de método no mesmo incêndio não muda nada
    disso, e era esse recálculo que fazia cada clique custar meia dúzia de
    vezes o que custava antes.
    """
    from wildfire.databridge.dpr_instance import build_instance
    import wildfire.core.simulador_hexagonal as S

    cache = getattr(app, "_ea_inst_cache", None)
    if cache is None:
        cache = app._ea_inst_cache = {}
    chave = (tuple(int(i) for i in ign_idxs), round(float(half), 6),
             round(float(S.HEX_R), 6), int(n_postos), round(float(ros_mult), 4))
    achado = cache.get(chave)
    if achado is not None:
        return achado, True
    foco = int(ign_idxs[0])
    cx, cy = float(app._lons[foco]), float(app._lats[foco])
    inst = build_instance(app, (cx - half, cy - half, cx + half, cy + half),
                          [int(i) for i in ign_idxs], n_stations=n_postos,
                          ros_mult=ros_mult)
    cache.clear()                    # uma instância por vez basta; são pesadas
    cache[chave] = inst
    return inst, False


def resolve(app, ign_idxs: Sequence[int], fire_time_livre: np.ndarray, *,
            metodo: str = "PRH (referência)", g_r: int = 3,
            horizon: float = 360.0, budget_s: float = 10.0,
            half: float = 0.15, diretas: int = 3, indiretas: int = 0,
            seed: int = 0, n_postos: int = 8, ros_mult: float = 2.0,
            cores: Sequence[str] | None = None,
            progresso: Callable[[str], None] | None = None) -> dict:
    """Roda um método de [EA] no incêndio que a GUI tem na tela.

    Devolve tudo o que `_compute_sim` precisa para seguir: as pernas, o tempo
    de chegada do fogo NA GRADE INTEIRA (o do avaliador dentro do recorte, o
    livre fora) e a máscara de células controladas.
    """
    import wildfire.core.simulador_hexagonal as S

    aviso = progresso or (lambda _m: None)
    if metodo not in METODOS_GUI:
        raise ValueError(f"método desconhecido: {metodo}")
    cores = list(cores or S.UNIT_COLORS)
    foco = int(ign_idxs[0])

    aviso("Recortando a instância (malha viária e posições de ataque)…")
    inst, do_cache = _instancia(app, ign_idxs, half, n_postos, ros_mult)
    if do_cache:
        aviso("Instância reaproveitada do cache.")

    diag = diagnostico_cobertura(inst, horizon)
    if diag["degenerado"]:
        aviso("ATENÇÃO: nenhuma posição de ataque alcança célula ameaçada "
              f"({diag['n_ameacadas']} ameaçadas, {diag['n_candidatas']} "
              "candidatas)")

    direto = replace(BARRIER_DIRECT, g_r=int(g_r))
    indireto = replace(EA_INDIRECT, g_r=int(g_r), t_fr=float("inf"))
    units = make_units(inst, n_direct=int(diretas), n_indirect=int(indiretas),
                       direct=direto, indirect=indireto)

    base = evaluate(inst, Plan(units, {}), horizon, **KW)
    aviso(f"Resolvendo com {metodo}…")
    res = _resolvedor(METODOS_GUI[metodo])(inst, units, horizon,
                                           float(budget_s), int(seed))

    # ── de volta para a grade cheia ──────────────────────────────────────────
    glob = np.asarray(inst["node_global"], dtype=int)
    fire_time = np.array(fire_time_livre, dtype=float, copy=True)
    fire_time[glob] = np.asarray(res.t_fire, dtype=float)

    b0 = free_arrival(inst)
    controlled = np.zeros(len(fire_time), dtype=bool)
    salvas = (b0 <= horizon) & (np.asarray(res.t_fire, float) > horizon)
    controlled[glob[salvas]] = True

    legs = pernas(app, inst, res, units, foco, cores)

    if not legs:
        # Plano vazio não é falha silenciosa: ou a grade é grossa demais para o
        # raio de ataque, ou o incêndio não ameaça nada no horizonte. Sem esta
        # mensagem a janela apenas "não faz nada", que foi o sintoma relatado.
        if diag["degenerado"]:
            resumo = (f"{metodo}: NENHUM ATAQUE POSSÍVEL — nenhuma das "
                      f"{diag['n_posicoes']} posições alcança alguma das "
                      f"{diag['n_ameacadas']} células ameaçadas "
                      f"(célula {diag['area_celula_km2']:.1f} km², alcance "
                      f"a^r {diag['area_ataque_km2']:.1f} km²). "
                      f"Use uma grade mais fina.")
        else:
            resumo = (f"{metodo}: nenhum ataque compensou — "
                      f"{diag['n_candidatas']} candidatas alcançam "
                      f"{diag['n_alcancaveis']} de {diag['n_ameacadas']} "
                      f"células ameaçadas; peso em risco {base.Z1:.0f}.")
    else:
        resumo = (f"{metodo}: Z1={res.Z1:.0f} (sem ação {base.Z1:.0f}), "
                  f"{res.Z2:.1f} km², {res.n_attacks} ataques, "
                  f"Z4={res.Z4:.0f} min"
                  + ("" if res.feasible else "  [INVIÁVEL]"))
    aviso(resumo)
    return dict(inst=inst, units=units, res=res, base=base, legs=legs,
                fire_time=fire_time, controlled=controlled,
                horizon=float(horizon), diagnostico=diag, resumo=resumo)


if __name__ == "__main__":
    print("ea_gui: ponte simulador <-> ataque estendido. "
          "resolve(app, ign_idxs, fire_time_livre, metodo=...)")
