#!/usr/bin/env python3
"""
fig_metodo_grafico.py — o método gráfico das aulas 1–6, sobre uma instância REAL.

POR QUE ESTA FIGURA EXISTE
    O MIP de ataque estendido tem 161 variáveis no menor degrau da escada e
    2.969 no maior. Não há plano onde desenhar isso — o método gráfico exige
    duas variáveis de decisão. Mas a pergunta que ele responde ("por que o
    exato não fecha?") é exatamente a que a escada deixou em aberto.

    A saída é PROJETAR, não inventar: toma-se o MESMO incêndio da figura
    `5_mapa_inicial_vs_estendido.png`, restringe-se a 2 posições de ataque e
    1 guarnição, e o espaço de decisão passa a ser o quadrado (x1, x2) ∈ [0,1]².
    A paisagem é real, o modelo é o mesmo, só o espaço de decisão coube.

O QUE SE VÊ, E O QUE ISSO EXPLICA
    Painel A: a instância no terreno — o foco, as duas posições candidatas, a
    guarnição e o que arde.

    Painel B: o quadrado de decisão. O campo de cor é o valor do objetivo da
    RELAXAÇÃO LINEAR com x cravado naquele ponto — calculado ponto a ponto pelo
    próprio solver, não desenhado à mão. Em cima dele, os pontos inteiros, o
    ótimo da relaxação e o ótimo inteiro.

    MEDIDO nesta instância (foco 55553):

        ótimo inteiro        x = (0, 1)                  Z1 = 576,00
        ótimo da relaxação   x = (0,9999, 0,0001)        Z1 =  59,94
        gap de integralidade                                 861%

    O ótimo da relaxação não está no meio do quadrado: está a 0,013% de um
    vértice. Um epsilon de ataque na segunda posição basta para afrouxar as
    restrições de big-M — que usam T = 360 min — e derrubar o objetivo de 576
    para 60. É essa a razão de o limite dual ser inútil, e de o Branch & Bound
    não fechar os degraus altos da escada.

    Para a Fase 4 isso aponta um alvo concreto: big-M menores, ou um corte que
    proíba x fracionário sem efeito operacional.

Uso:
    python -m wildfire.experiments.fig_metodo_grafico --n-grade 21
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import wildfire.core.simulador_hexagonal as S
from wildfire.core.ea_model import EA_DIRECT, Unit
from wildfire.databridge.dpr_instance import build_instance
from wildfire.experiments.compare_visual import _desenha
from wildfire.experiments.run_gr import HALF, HORIZONTE, N_POSTOS, ROS_MULT
from wildfire.optimize.mip_ea import solve_ea_mip
from wildfire.paths import FIGURES_DIR

KW = dict(water_capacity=False)
FOCO = 55553                 # o mesmo de 5_mapa_inicial_vs_estendido.png

TINTA, FRACA = "#1a1a1a", "#6b6b6b"
INVIAVEL = "#f2f2ef"         # categoria, não valor alto — como no mapa de população
# Par categórico validado por scripts/validate_palette.js (light):
# CVD ΔE 11,0 (deutan) · visão normal 25,8 · contraste ≥ 3:1 · todos PASS
LP_COR, INT_COR = "#D55E00", "#009E73"
# Sequencial de uma cor, luminosidade monótona — o objetivo é MAGNITUDE
RAMPA = LinearSegmentedColormap.from_list(
    "obj", ["#dbe9f6", "#9ecae1", "#4292c6", "#2166ac", "#08306b"])


def monta_toy(app):
    """A instância real, restrita a 1 guarnição — o resto vem do `max_pos=2`."""
    cx, cy = float(app._lons[FOCO]), float(app._lats[FOCO])
    inst = build_instance(app, (cx - HALF, cy - HALF, cx + HALF, cy + HALF),
                          [FOCO], n_stations=N_POSTOS, ros_mult=ROS_MULT)
    units = [Unit(idx=0, resource=replace(EA_DIRECT, g_r=1),
                  station_id=inst["stations"][0])]
    return inst, units


def campo(inst, units, pos, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Objetivo da relaxação com x cravado, num reticulado de [0,1]².

    Cada ponto é uma resolução de verdade: crava-se x e pergunta-se ao solver
    qual o melhor valor possível com aquela decisão. Onde ele responde
    infactível, não existe plano — e isso é categoria, não valor alto.
    """
    eixo = np.linspace(0.0, 1.0, n)
    Z = np.full((n, n), np.nan)
    for i, x2 in enumerate(eixo):            # linha = x2 (eixo y)
        for j, x1 in enumerate(eixo):
            r = solve_ea_mip(inst, units, HORIZONTE, max_pos=2, time_limit=30,
                             solver="scip", relax=True,
                             fix_x={(0, pos[0]): x1, (0, pos[1]): x2}, **KW)
            if r.get("obj") is not None and "infeasible" not in str(
                    r["status"]).lower():
                Z[i, j] = r["obj"]
        print(f"  linha {i+1}/{n}", flush=True)
    return eixo, Z


def desenha(out: Path, n_grade: int) -> Path:
    from wildfire.experiments.bancada import carrega_app
    app = carrega_app("Detalhada (~2 km)", vento_ms=12.0, vento_de=90.0)
    inst, units = monta_toy(app)

    intr = solve_ea_mip(inst, units, HORIZONTE, max_pos=2, time_limit=120,
                        solver="scip", **KW)
    lp = solve_ea_mip(inst, units, HORIZONTE, max_pos=2, time_limit=120,
                      solver="scip", relax=True, **KW)
    pos = intr["pos"]
    print(f"posições {pos} | inteiro {intr['obj']:.2f} | LP {lp['obj']:.2f}")
    t0 = time.perf_counter()
    eixo, Z = campo(inst, units, pos, n_grade)
    print(f"campo {n_grade}x{n_grade} em {time.perf_counter()-t0:.0f}s")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.2, 6.0),
                                   gridspec_kw={"width_ratios": [1.0, 1.05]})

    # ── Painel A: a instância no terreno ─────────────────────────────────────
    _desenha(axA, inst, intr["plan"], intr["res"],
             f"A. A instância no terreno\n"
             f"1 guarnição, 2 posições candidatas · peso queimado "
             f"{intr['res'].Z1:.0f}",
             HORIZONTE, S.HEX_R * 0.95)

    # ── Painel B: o quadrado de decisão ──────────────────────────────────────
    axB.set_facecolor(INVIAVEL)
    ext = [-0.5 / (n_grade - 1), 1 + 0.5 / (n_grade - 1)] * 2
    im = axB.imshow(Z, origin="lower", extent=ext, cmap=RAMPA,
                    aspect="auto", interpolation="nearest")
    cb = fig.colorbar(im, ax=axB, fraction=0.045, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=FRACA, length=0, labelsize=9)
    cb.ax.set_title("peso queimado\n(relaxação)", fontsize=9, color=FRACA,
                    pad=8)

    # `ls=""` e `clip_on=False`: sem o primeiro a legenda desenha uma linha
    # tracejada em vez do marcador; sem o segundo os dois ótimos, que caem em
    # cantos do quadrado, saem cortados pela metade.
    x_lp = (lp["x_vals"][(0, pos[0])], lp["x_vals"][(0, pos[1])])
    axB.plot([x_lp[0]], [x_lp[1]], marker="o", ls="", ms=13, mfc=LP_COR,
             mec="white", mew=2.0, zorder=6, clip_on=False,
             label=f"ótimo da RELAXAÇÃO  ·  x=({x_lp[0]:.4f}, {x_lp[1]:.4f})"
                   f"  ·  {lp['obj']:.0f}")
    xi = (intr["x_vals"][(0, pos[0])], intr["x_vals"][(0, pos[1])])
    axB.plot([xi[0]], [xi[1]], marker="s", ls="", ms=13, mfc=INT_COR,
             mec="white", mew=2.0, zorder=6, clip_on=False,
             label=f"ótimo INTEIRO  ·  x=({xi[0]:.0f}, {xi[1]:.0f})"
                   f"  ·  custo real {intr['obj']:.0f}")

    for x1 in (0.0, 1.0):                    # os quatro pontos inteiros
        for x2 in (0.0, 1.0):
            axB.plot([x1], [x2], marker="+", ms=9, color=TINTA, mew=1.4,
                     zorder=4)

    axB.annotate(f"gap de integralidade  {100*(intr['obj']-lp['obj'])/lp['obj']:.0f}%\n"
                 f"a relaxação lê {lp['obj']:.0f};  o custo real é "
                 f"{intr['obj']:.0f}",
                 xy=(0.55, 0.60), fontsize=10, color=TINTA, ha="center",
                 va="center", zorder=7,
                 bbox=dict(boxstyle="round,pad=0.45", fc="white", ec=FRACA,
                           lw=0.8, alpha=0.93))
    axB.set_xlim(0, 1); axB.set_ylim(0, 1)
    axB.set_xlabel(f"$x_1$ — atacar da posição {pos[0]}", fontsize=10.5)
    axB.set_ylabel(f"$x_2$ — atacar da posição {pos[1]}", fontsize=10.5)
    # A cor é a RELAXAÇÃO, e isso precisa estar no título: no ponto do ótimo
    # inteiro o campo lê 267 enquanto o custo real é 576. A diferença entre as
    # duas leituras É o assunto da figura — não pode parecer contradição.
    # Título curto: o longo alcançava o rótulo da barra de cor. O aviso de que
    # o custo inteiro é maior migrou para a anotação do gap, que já o exibe.
    axB.set_title("B. O espaço de decisão\n"
                  "a superfície que o SOLVER enxerga",
                  fontsize=11, color=TINTA, pad=10)
    for s in axB.spines.values():
        s.set_color(FRACA); s.set_linewidth(0.8)
    axB.tick_params(colors=FRACA, labelsize=9)

    # legenda com rótulo direto: identidade nunca só pela cor
    handles, rot = axB.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="s", ls="", ms=11, mfc=INVIAVEL,
                          mec=FRACA))
    rot.append("sem plano viável")
    # abaixo do eixo: no canto superior direito a legenda tapava campo, e os
    # rótulos agora carregam os valores de x, que são longos
    axB.legend(handles, rot, fontsize=8.5, frameon=True, framealpha=0.95,
               edgecolor=FRACA, loc="upper left", bbox_to_anchor=(0.0, -0.13),
               borderaxespad=0.0)

    fig.suptitle("MÉTODO GRÁFICO sobre a instância real, projetada em 2 decisões",
                 fontsize=12.5, color=TINTA, y=0.99)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-grade", type=int, default=21)
    ap.add_argument("--out", type=Path,
                    default=FIGURES_DIR / "ataque_estendido_ea180"
                    / "6_metodo_grafico.png")
    a = ap.parse_args()
    print(f"-> {desenha(a.out, a.n_grade)}")


if __name__ == "__main__":
    main()
