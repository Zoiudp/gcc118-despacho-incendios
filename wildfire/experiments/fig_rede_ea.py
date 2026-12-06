#!/usr/bin/env python3
"""
fig_rede_ea.py — as duas redes do modelo, sobre uma instância deste trabalho.

SOBRE A SEMELHANÇA COM A FIG. 4 DE [EA], E COMO TRATÁ-LA
    Esta figura SEGUE A CONVENÇÃO DE REPRESENTAÇÃO da Fig. 4 do capítulo de
    Alvelos, Marto e Mendes (p. 85): duas redes sobrepostas, árvore de
    propagação, isócronas, rotas por guarnição e discos de raio a^r.

    Os elementos não são escolha expressiva daqueles autores — são o que o
    modelo tem. Uma figura que exiba o modelo precisa exibi-los, como um
    diagrama de caminho mínimo precisa de nós e arcos. Os dados, o código e as
    decisões de desenho são deste trabalho.

    Ainda assim, a semelhança é reconhecível, e por isso a figura CARREGA
    ATRIBUIÇÃO EXPLÍCITA no rodapé. Atribuir converte a semelhança de passivo
    em engajamento declarado com a literatura; não atribuir deixa ao leitor a
    tarefa de decidir se foi descuido ou cópia.

    Uma decisão de desenho é nossa e muda a leitura: desenham-se apenas os
    arcos ABANDONADOS — o caminho que o fogo deixou de percorrer —, enquanto a
    figura original traça a árvore livre inteira. Sobrepostas por completo, a
    amarela desaparece sob a laranja.

POR QUE ELA IMPORTA MAIS QUE UMA ILUSTRAÇÃO
    É a figura que permite CONFERIR o modelo contra a literatura, elemento por
    elemento. Olhando para ela dá para responder, sem abrir o código:

    - o atraso incide sobre os arcos que SAEM da célula coberta? (compare a
      árvore laranja com a amarela no entorno de cada disco)
    - a célula sob a guarnição arde? (sim — é o padrão de [EA] e de toda a
      literatura que revisamos: Delazeri & Ritt somam o atraso aos *outgoing
      arcs*, nunca ao vértice)
    - a guarnição chegou antes do fogo? (compare o número da rota com a
      isócrona sob o disco)
    - quantas células cada área de supressão cobre? (a^r = 0,5 x espaçamento
      = 1.735 m; o centro vizinho fica a ~3,5 km, o DOBRO do raio — conte no
      desenho)

CAMADAS, de baixo para cima
    arcos potenciais de fogo (toda a malha G^f, cinza)
    isócronas de chegada COM recursos
    árvore de propagação SEM recursos (o que arderia sem despacho)
    árvore de propagação COM recursos
    nós sensíveis e focos
    por guarnição: área de supressão, rota sobre G^r, posições, posto

Uso:
    python -m wildfire.experiments.fig_rede_ea --foco 55553
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import (EA_DIRECT, EA_INDIRECT, Plan, evaluate,
                                    make_units)
from wildfire.databridge.dpr_instance import build_instance
from wildfire.experiments.run_gr import (HALF, HORIZONTE, N_DIRETAS,
                                         N_INDIRETAS, N_POSTOS, ROS_MULT)
from wildfire.heuristics.ea import beam
from wildfire.paths import FIGURES_DIR

KW = dict(water_capacity=False)
G_R = 3

TINTA, FRACA = "#1a1a1a", "#6b6b6b"
MALHA, NO_FOGO = "#dcdcdc", "#bdbdbd"
SEM_REC = "#e8c56a"          # árvore sem recursos: presente, mas recessiva
COM_REC = "#D55E00"          # árvore com recursos: o que de fato acontece
SENSIVEL, FOCO_COR = "#f4a0ad", "#c1121f"
# Paleta por FAMÍLIA, como no capítulo: diretas em azul, indiretas em verde.
# Validada por scripts/validate_palette.js --pairs all: CVD ΔE mín. 11,0;
# visão normal 18,4. O azul claro fica em 2,25:1 de contraste — abaixo de 3:1 —
# e por isso leva rótulo direto obrigatório (número da perna + legenda).
CORES_DIR = ["#0072B2", "#56B4E9"]
CORES_IND = ["#009E73", "#5ec9a7"]

# Purples começa em RGB (0,988; 0,984; 0,992) — branco. Usada inteira, ela apaga
# os três primeiros níveis (0, 30, 60 min), que são as isócronas JUNTO AO FOCO,
# onde as guarnições chegam e onde a figura precisa ser lida. Cortar o trecho
# claro preserva o sequencial de uma cor sem perder o início da série.
ROXO_ISO = LinearSegmentedColormap.from_list(
    "roxo_iso", plt.get_cmap("Purples")(np.linspace(0.38, 1.0, 256)))


def _arvore(inst: dict, t: np.ndarray, atraso: np.ndarray,
            horizonte: float) -> set:
    """Arcos que realizam o tempo de chegada, DENTRO do horizonte.

    Para cada nó alcançado, guarda-se o arco do predecessor que explica o seu
    instante. É o que o capítulo chama de 'spread arcs': não a malha toda, só o
    caminho por onde o fogo passou.

    O corte no horizonte não é cosmético. Sem ele a árvore inclui nós que ardem
    aos milhares de minutos — alcançáveis, mas irrelevantes para um problema
    avaliado em T — e o desenho cobre o quadro inteiro, sugerindo que tudo arde.
    """
    melhor: dict[int, tuple[float, int]] = {}
    for (i, j, m) in inst["fire_arcs"]:
        i, j = int(i), int(j)
        if not (t[i] <= horizonte and t[j] <= horizonte):
            continue
        cand = t[i] + m + (atraso[i] if np.isfinite(atraso[i]) else np.inf)
        if abs(cand - t[j]) <= 1e-6 and (j not in melhor or cand < melhor[j][0]):
            melhor[j] = (cand, i)
    return {(i, j) for j, (_c, i) in melhor.items()}


def _segmentos(lons, lats, arcos):
    return [[(lons[i], lats[i]), (lons[j], lats[j])] for i, j in arcos]


# Textos por idioma. A figura do artigo em ingles (redes_mecanismo_en.png) sai
# de: --foco 55553 --lang en --out figures/artigo/redes_mecanismo_en.png
TXT = {
    "pt": dict(com="propagação COM recursos",
               aband="caminho ABANDONADO (só sem recursos)",
               malha="arcos potenciais de fogo", iso="isócronas [min]",
               foco="foco na detecção", sens="células sensíveis",
               dir="Direta {k}", ind="Indireta {k}",
               unid="{rot} — {n} ataque(s), a$^r$={a:.2f} km",
               tit="Redes de fogo e de recursos — foco {g}\n"
                   "peso queimado {b:.0f} sem despacho → {z:.0f} com {n} ataques "
                   "· horizonte {h:.0f} min",
               rod="Representação construída segundo a convenção de Alvelos, "
                   "Marto e Mendes (2026), Fig. 4, com dados deste trabalho."),
    "en": dict(com="spread WITH resources",
               aband="ABANDONED path (without resources only)",
               malha="potential fire arcs", iso="isochrones [min]",
               foco="ignition at detection", sens="sensitive cells",
               dir="Direct {k}", ind="Indirect {k}",
               unid="{rot} — {n} attack(s), a$^r$={a:.2f} km",
               tit="Fire and resource networks — ignition {g}\n"
                   "burned weight {b:.0f} without dispatch → {z:.0f} with {n} "
                   "attacks · horizon {h:.0f} min",
               rod="Drawn following the convention of Alvelos, Marto and Mendes "
                   "(2026), Fig. 4, with data from this work."),
}


def desenha(foco: int, out: Path, budget_s: float, lang: str = "pt") -> Path:
    from matplotlib.collections import LineCollection
    T = TXT[lang]

    from wildfire.experiments.bancada import carrega_app
    app = carrega_app("Detalhada (~2 km)", vento_ms=12.0, vento_de=90.0)
    cx, cy = float(app._lons[foco]), float(app._lats[foco])
    inst = build_instance(app, (cx - HALF, cy - HALF, cx + HALF, cy + HALF),
                          [foco], n_stations=N_POSTOS, ros_mult=ROS_MULT)
    units = make_units(inst, n_direct=N_DIRETAS, n_indirect=N_INDIRETAS,
                       direct=replace(EA_DIRECT, g_r=G_R),
                       indirect=replace(EA_INDIRECT, g_r=G_R))
    res = beam.solve(inst, units, HORIZONTE, budget_s, 0, **KW).res
    base = evaluate(inst, Plan(units, {}), HORIZONTE, **KW)

    lons = np.asarray(inst["lons"], float)
    lats = np.asarray(inst["lats"], float)
    plons, plats = EA.position_coords(inst)
    b0 = EA.free_arrival(inst)
    tf = res.t_fire
    uni = {u.idx: u for u in units}

    # campo de atraso: soma de t^fr dos ataques que cobrem cada célula (16)
    atraso = np.zeros(inst["n_nodes"])
    for seq in res.plan.routes.values():
        for a in seq:
            rec = uni[a.unit].resource
            for c in EA.covered_cells(inst, a.pos, rec.a_r_m):
                atraso[int(c)] += rec.t_fr

    fig, ax = plt.subplots(figsize=(13.5, 10.5))

    # ── malha completa de fogo ────────────────────────────────────────────────
    ax.add_collection(LineCollection(
        _segmentos(lons, lats, [(int(i), int(j))
                                for (i, j, _t) in inst["fire_arcs"]]),
        colors=MALHA, linewidths=0.35, zorder=1))
    ax.scatter(lons, lats, s=3.5, c=NO_FOGO, zorder=2, linewidths=0)

    # ── isócronas de chegada COM recursos ─────────────────────────────────────
    fin = np.isfinite(tf) & (tf <= HORIZONTE)
    if fin.sum() > 6:
        niveis = np.linspace(0, HORIZONTE, 13)
        # Sequencial de UMA cor (roxo claro -> escuro): a chegada do fogo é
        # MAGNITUDE, e rampa multicolorida inventaria fronteiras onde só há
        # gradiente. Roxo não colide com o laranja da árvore, o amarelo dos
        # abandonados nem o azul/verde das rotas.
        cs = ax.tricontour(lons[fin], lats[fin], tf[fin], levels=niveis,
                           cmap=ROXO_ISO, linewidths=0.8, zorder=3,
                           alpha=0.9)
        ax.clabel(cs, cs.levels[::3], fmt="%.0f", fontsize=7, colors=FRACA)

    # ── árvores de propagação ────────────────────────────────────────────────
    # Desenha-se a árvore livre APENAS onde ela difere da árvore com recursos.
    # Sobrepostas por inteiro, a amarela fica escondida sob a laranja e não
    # informa nada; o que interessa é justamente o caminho que DEIXOU de ser
    # usado por causa do despacho.
    arv_livre = _arvore(inst, b0, np.zeros_like(atraso), HORIZONTE)
    arv_com = _arvore(inst, tf, atraso, HORIZONTE)
    ax.add_collection(LineCollection(
        _segmentos(lons, lats, sorted(arv_livre - arv_com)),
        colors=SEM_REC, linewidths=2.4, zorder=4))
    ax.add_collection(LineCollection(
        _segmentos(lons, lats, sorted(arv_com)),
        colors=COM_REC, linewidths=2.6, zorder=5))

    # ── nós notáveis ─────────────────────────────────────────────────────────
    prot = np.asarray(inst.get("protected", np.zeros(len(lons))), dtype=bool)
    if prot.any():
        ax.scatter(lons[prot], lats[prot], s=95, c=SENSIVEL, zorder=6,
                   edgecolors="white", linewidths=1.0)
    fl = [int(i) for i in inst["foci"]]
    ax.scatter(lons[fl], lats[fl], s=460, c=FOCO_COR, marker="*", zorder=12,
               edgecolors="white", linewidths=1.6)

    # ── por guarnição: área de supressão, rota, posições, posto ──────────────
    P = inst["params"]
    m_lon, m_lat = float(P["m_per_lon"]), float(P["m_per_lat"])
    n_d = n_i = 0
    legenda = []
    for u in units:
        seq = res.plan.routes.get(u.idx, [])
        if not seq:
            continue
        if u.resource.attack == "direct":
            cor = CORES_DIR[n_d % len(CORES_DIR)]; n_d += 1
            rot = T["dir"].format(k=n_d)
        else:
            cor = CORES_IND[n_i % len(CORES_IND)]; n_i += 1
            rot = T["ind"].format(k=n_i)
        a_r = u.resource.a_r_m
        # áreas de supressão: o disco de raio a^r, que define F^r_i
        for a in seq:
            ax.add_patch(Ellipse((plons[a.pos], plats[a.pos]),
                                 width=2 * a_r / m_lon, height=2 * a_r / m_lat,
                                 facecolor=cor, alpha=0.20, edgecolor=cor,
                                 linewidth=0.9, zorder=7))
        # rota sobre G^r, do posto até cada posição sucessiva
        est = u.station_id
        pcs = [est] + [a.pos for a in seq]
        for p, q in zip(pcs, pcs[1:]):
            cam = EA.move_path(inst, p, q)
            ax.add_collection(LineCollection(
                _segmentos(plons, plats, list(zip(cam, cam[1:]))),
                colors=cor, linewidths=2.2, zorder=9))
        ax.scatter([plons[est]], [plats[est]], s=180, c=cor, zorder=10,
                   edgecolors="white", linewidths=1.6)
        for k, a in enumerate(seq, start=1):
            ax.scatter([plons[a.pos]], [plats[a.pos]], s=105, c=cor, zorder=11,
                       edgecolors="white", linewidths=1.4)
            # rótulo direto: ordem da perna e instante da chegada. E o alívio
            # exigido pelo WARN de contraste do azul claro.
            ax.annotate(f"{k}·{a.t_arrive:.0f}min",
                        (plons[a.pos], plats[a.pos]),
                        textcoords="offset points", xytext=(9, 6),
                        fontsize=8.5, color=TINTA, zorder=12,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                  ec=cor, lw=0.8, alpha=0.9))
        legenda.append((rot, cor, len(seq), a_r))

    ax.set_aspect(1.0 / np.cos(np.radians(float(lats.mean()))))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(FRACA); s.set_linewidth(0.8)

    itens = [
        Line2D([], [], color=COM_REC, lw=2.6, label=T["com"]),
        Line2D([], [], color=SEM_REC, lw=2.4, label=T["aband"]),
        Line2D([], [], color=MALHA, lw=1.2, label=T["malha"]),
        # A chave da legenda tem de ter a cor do que está desenhado: as
        # isócronas passaram a roxo, e a chave continuava cinza.
        Line2D([], [], color=ROXO_ISO(0.62), lw=0.9, label=T["iso"]),
        Line2D([], [], marker="*", ls="", ms=17, mfc=FOCO_COR, mec="white",
               label=T["foco"]),
        Line2D([], [], marker="o", ls="", ms=10, mfc=SENSIVEL, mec="white",
               label=T["sens"]),
    ]
    # O raio vinha cravado como "1 km" no rotulo. Ele passou a ser DERIVADO da
    # grade (0,5 x espacamento = 1,735 km a 2 km de resolucao), e a legenda
    # mentia enquanto os discos ja desenhavam o tamanho certo.
    for rot, cor, n, a_r in legenda:
        itens.append(Line2D([], [], color=cor, lw=2.2, marker="o", ms=9,
                            mfc=cor, mec="white",
                            label=T["unid"].format(rot=rot, n=n, a=a_r / 1000)))
    ax.legend(handles=itens, fontsize=9, frameon=True, framealpha=0.95,
              edgecolor=FRACA, loc="center left", bbox_to_anchor=(1.01, 0.5))

    ax.set_title(T["tit"].format(g=foco, b=base.Z1, z=res.Z1, n=res.n_attacks,
                                 h=HORIZONTE),
                 fontsize=12.5, color=TINTA, pad=14)
    fig.text(0.01, 0.005, T["rod"],
             fontsize=8, color=FRACA, style="italic", ha="left")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--foco", type=int, default=55553)
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--lang", choices=["pt", "en"], default="pt")
    a = ap.parse_args()
    out = a.out or (FIGURES_DIR / "ataque_estendido_ea180"
                    / f"7_redes_foco{a.foco}{'_en' if a.lang == 'en' else ''}.png")
    print(f"-> {desenha(a.foco, out, a.budget, a.lang)}")


if __name__ == "__main__":
    main()
