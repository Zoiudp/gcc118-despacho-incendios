# -*- coding: utf-8 -*-
"""Fase 3 de GCC118: cada metodo funcionando num cenario do trabalho.

O PROBLEMA
    O relatorio descreve a construtiva, a busca local, o GRASP e o exato em
    prosa. Estas figuras mostram cada um AGINDO sobre a mesma instancia real,
    passo a passo, para o leitor ver o mecanismo, nao so o numero final.

O CENARIO
    Foco 53462 da campanha da Fase 3: 78 celulas de peso 1, 38 posicoes
    candidatas, 3 unidades (2 de ataque direto, 1 indireto), horizonte de
    360 min. Como todo peso e 1, Z1 e o numero de celulas que queimam ate o fim
    do horizonte: 29 sem despacho. E a menor das 8 instancias com exato, e a
    unica em que os metodos se separam de modo legivel: construtiva 23, busca
    local (200 sorteios) 22, GRASP 22, exato sobre 16 posicoes 25.

DE ONDE VEM CADA PASSO
    Do argumento `trace` dos proprios metodos (construct.greedy_regret,
    grasp.busca_local, grasp.solve), que so acrescenta a uma lista. Nenhuma
    regra e reimplementada aqui: a figura desenha o que o metodo fez.
    tests/test_trace_heuristicas.py confere que ligar o registro nao muda o
    resultado.

AS VERIFICACOES (a figura nao sai se falharem)
    A instancia e os metodos tem de reproduzir a campanha (fase3.csv e
    fase3_bl200.csv): construtiva 23, busca local com 200 sorteios e semente 0
    igual a 22, exato com limite 25 e plano aceito pelo avaliador. O GRASP
    para por relogio; se nao chegar a 22, a figura sai com um aviso.

O TAMANHO
    As figuras sao desenhadas na LARGURA DO TEXTO do relatorio (16,4 cm no PDF,
    6,5 pol.), para que a letra saia no tamanho em que foi escolhida. A
    primeira versao tinha 12 pol. e o PDF a reduzia a pouco mais da metade:
    letra de 4,5 pt.

USO
    python -m wildfire.experiments.fig_fase3_metodos              # calcula e desenha
    python -m wildfire.experiments.fig_fase3_metodos --so-desenha # usa o calculo gravado
"""
from __future__ import annotations

import argparse
import math
import os
import pickle
import sys
import time
from datetime import datetime

import numpy as np

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import Plan, evaluate
from wildfire.experiments.fase3_extras import SORTEIOS
from wildfire.experiments.run_fase3 import (G_R, LIMITE_MIP, MAX_POS, SOLVER,
                                            _commit)
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO, ROS_MULT
from wildfire.heuristics.ea.solution import decode
from wildfire.paths import FIGURES_DIR, RL_DATA

FOCO = 53462
ORC_GRASP = 20.0
SEMENTE = 0
PRAZO_BL = 120.0                 # o mesmo teto de fase3_extras
ESPERADO = dict(base=29.0, construtiva=23.0, busca=22.0, grasp=22.0, limite=25.0)
CACHE = RL_DATA / "fase3_ilustracao.pkl"
SAIDA = FIGURES_DIR / "artigo"
LARGURA = 6.5                    # polegadas: a largura do texto no PDF

# ── estilo: paleta validada (dataviz, 3 primeiros slots, todos os pares) ─────
TINTA, TINTA2, GRADE, SUPERF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
COR_UNID = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a"}
QUEIMA, NUNCA = "#bdbbb3", "#f1f0eb"
# tamanhos de marca (pontos^2) e letra (pt) para a largura do texto
S = dict(cand=9, cheia=12, recorte=14, ataque=52, posto=36, foco=85, anel=190,
         risco=36, num=5.4, rota=1.3, borda=0.35, titulo=7.4, nota=6.7,
         legenda=6.7)
NOME_VIZ = {"relocate_intra": "mover na\nprópria rota", "swap_inter": "trocar\nentre rotas",
            "relocate_inter": "passar a\noutra rota", "two_opt": "inverter\ntrecho",
            "shift_position": "trocar a\nposição", "remove": "retirar\nataque",
            "insert": "inserir\nposição"}
NOME_UNID = {0: "unidade 1 (direta)", 1: "unidade 2 (direta)", 2: "unidade 3 (indireta)"}


# ══════════════════════════════════════════════════════════════════════════════
# 1. calculo
# ══════════════════════════════════════════════════════════════════════════════
def calcula() -> dict:
    from wildfire.experiments.bancada import carrega_app
    from wildfire.experiments.run_mip_cenarios import _monta, _unidades
    from wildfire.heuristics.ea import grasp
    from wildfire.heuristics.ea.construct import (candidatas,
                                                  candidatas_por_ganho,
                                                  greedy_regret)
    from wildfire.optimize.mip_ea import solve_ea_mip

    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)
    inst = _monta(app, FOCO, ROS_MULT)
    units = _unidades(inst, G_R)
    base = evaluate(inst, Plan(units, {}), HORIZONTE, **KW).Z1
    cand = list(candidatas(inst, HORIZONTE))
    greedy_regret(inst, units, HORIZONTE, **KW)      # aquece os caches

    tr_c: list = []
    gul = greedy_regret(inst, units, HORIZONTE, trace=tr_c, **KW)
    tr_b: list = []
    bl = grasp.busca_local(inst, units, HORIZONTE, gul, cand,
                           np.random.default_rng(SEMENTE),
                           time.perf_counter() + PRAZO_BL,
                           tentativas_por_viz=SORTEIOS, trace=tr_b, **KW)
    tr_g: list = []
    gr = grasp.solve(inst, units, HORIZONTE, ORC_GRASP, SEMENTE, trace=tr_g, **KW)

    pool = list(candidatas_por_ganho(inst, units, HORIZONTE, MAX_POS,
                                     units[0].resource.a_r_m, **KW))
    r = solve_ea_mip(inst, units, HORIZONTE, max_pos=MAX_POS, pos_fixas=pool,
                     time_limit=LIMITE_MIP, solver=SOLVER, **KW)
    seqs_ex = {u: [int(a.pos) for a in seq] for u, seq in r["plan"].routes.items()}
    ex = decode(inst, units, seqs_ex, HORIZONTE, **KW)

    # ── reproduz a campanha? ─────────────────────────────────────────────────
    obtido = dict(base=base, construtiva=gul.Z1, busca=bl.Z1, grasp=gr.Z1,
                  limite=float(r.get("dual_bound")))
    print("obtido  :", {k: round(v, 2) for k, v in obtido.items()})
    print("campanha:", ESPERADO)
    for k in ("base", "construtiva", "busca", "limite"):
        assert abs(obtido[k] - ESPERADO[k]) < 1e-9, "%s nao reproduz a campanha" % k
    assert r["res"].feasible and abs(ex.Z1 - r["res"].Z1) < 1e-9, \
        "o plano do exato deveria ser aceito pelo avaliador, como na campanha"
    assert set(a for s in seqs_ex.values() for a in s) <= set(pool)
    if abs(gr.Z1 - ESPERADO["grasp"]) > 1e-9:
        print("AVISO: o GRASP terminou em %.0f, a campanha em %.0f (relogio)"
              % (gr.Z1, ESPERADO["grasp"]))

    dados = dict(
        meta=dict(foco=FOCO, inicio=datetime.now().isoformat(timespec="seconds"),
                  commit=_commit(), horizonte=HORIZONTE, sorteios_bl=SORTEIOS,
                  orc_grasp=ORC_GRASP, semente=SEMENTE, solver=SOLVER,
                  status=r.get("status"), tempo_exato=r.get("time")),
        inst=inst, units=units, cand=cand, pool=pool, base=base,
        construtiva=dict(seqs=gul.seqs, trace=tr_c),
        busca=dict(seqs=bl.seqs, trace=tr_b),
        grasp=dict(seqs=gr.seqs, trace=tr_g),
        exato=dict(seqs=seqs_ex, Z1=ex.Z1, limite=obtido["limite"]))
    tmp = CACHE.with_suffix(".parcial.pkl")
    with open(tmp, "wb") as f:
        pickle.dump(dados, f)
    os.replace(tmp, CACHE)
    print("-> %s" % CACHE)
    return dados


# ══════════════════════════════════════════════════════════════════════════════
# 2. desenho
# ══════════════════════════════════════════════════════════════════════════════
class Mapa:
    """Geometria da instancia em km, com o foco na origem."""

    def __init__(self, dados: dict):
        self.d = dados
        inst = dados["inst"]
        P = inst["params"]
        self.mx, self.my = float(P["m_per_lon"]) / 1000, float(P["m_per_lat"]) / 1000
        f = int(inst["foci"][0])
        self.lon0, self.lat0 = float(inst["lons"][f]), float(inst["lats"][f])
        self.cx, self.cy = self.km(inst["lons"], inst["lats"])
        pl, pa = EA.position_coords(inst)
        self.px, self.py = self.km(pl, pa)
        self.R = math.sqrt(2 * float(P["hex_area_km2"]) / (3 * math.sqrt(3)))
        # orientacao do hexagono pelo angulo ao vizinho mais proximo
        dist = np.hypot(self.cx - self.cx[0], self.cy - self.cy[0])
        dist[0] = np.inf
        j = int(np.argmin(dist))
        ang = math.degrees(math.atan2(self.cy[j] - self.cy[0],
                                      self.cx[j] - self.cx[0])) % 60
        self.orient = 0.0 if min(ang, 60 - ang) < 15 else math.pi / 6
        self.b0 = EA.free_arrival(inst)
        self.uni = {u.idx: u for u in dados["units"]}
        # ENQUADRAMENTO: so o que importa (celulas que queimariam sem despacho,
        # candidatas, postos e as rotas de todo plano desenhado). A metade
        # nordeste da instancia nao queima nem sem despacho; desenhada inteira,
        # ela encolhia o mapa a ~2 pol. na largura do texto.
        q = np.flatnonzero(self.b0 <= HORIZONTE + 1e-9)
        pos = set(dados["cand"]) | {u.station_id for u in dados["units"]}
        planos = [dados["construtiva"]["seqs"], dados["busca"]["seqs"],
                  dados["exato"]["seqs"]] + [r["seqs_busca"]
                                             for r in dados["grasp"]["trace"]]
        planos += [p["seqs"] for p in dados["construtiva"]["trace"]]
        for s in planos:
            for u, seq in s.items():
                pts = [self.uni[u].station_id] + list(seq)
                for a, b in zip(pts, pts[1:]):
                    pos.update(EA.move_path(inst, a, b))
        pos = sorted(pos)
        xs = np.concatenate([self.cx[q], self.px[pos]])
        ys = np.concatenate([self.cy[q], self.py[pos]])
        m = 0.9 * self.R
        self.xlim = (xs.min() - m, xs.max() + m)
        self.ylim = (ys.min() - m, ys.max() + m)

    def km(self, lons, lats):
        return ((np.asarray(lons, float) - self.lon0) * self.mx,
                (np.asarray(lats, float) - self.lat0) * self.my)

    def avalia(self, seqs):
        return decode(self.d["inst"], self.d["units"], seqs, HORIZONTE, **KW)

    def desenha(self, ax, seqs, *, titulo="", marcar=(), riscar=(),
                cheias=(), recorte=None, nota=None):
        """Um painel: celulas pelo estado, candidatas, postos, rotas, ataques.

        marcar  posicoes com anel (o que este passo acrescentou)
        riscar  posicoes com x (o que este passo tirou)
        cheias  candidatas desenhadas cheias (as que ainda melhoram o plano)
        recorte conjunto de posicoes do recorte do exato, desenhado a parte
        """
        from matplotlib.patches import Circle, RegularPolygon

        dec = self.avalia(seqs)
        tf = dec.res.t_fire
        base_q = self.b0 <= HORIZONTE + 1e-9
        plano_q = tf <= HORIZONTE + 1e-9
        for k in range(len(self.cx)):
            if plano_q[k]:
                kw = dict(facecolor=QUEIMA, edgecolor=SUPERF, hatch=None)
            elif base_q[k]:
                kw = dict(facecolor="white", edgecolor=TINTA2, hatch="////")
            else:
                kw = dict(facecolor=NUNCA, edgecolor=SUPERF, hatch=None)
            ax.add_patch(RegularPolygon((self.cx[k], self.cy[k]), 6,
                                        radius=self.R * 0.985, orientation=self.orient,
                                        linewidth=S["borda"], zorder=1, **kw))
        cand = self.d["cand"]
        ax.scatter(self.px[cand], self.py[cand], s=S["cand"], facecolor="white",
                   edgecolor=TINTA2, linewidth=0.5, zorder=4)
        if recorte is not None:
            ax.scatter(self.px[recorte], self.py[recorte], s=S["recorte"], marker="D",
                       facecolor=TINTA2, edgecolor="white", linewidth=0.4, zorder=5)
        if cheias:
            c = list(cheias)
            ax.scatter(self.px[c], self.py[c], s=S["cheia"], facecolor=TINTA,
                       edgecolor="white", linewidth=0.4, zorder=5)
        inst = self.d["inst"]
        for u, seq in sorted(dec.seqs.items()):
            if not seq:
                continue
            cor = COR_UNID[u]
            uu = self.uni[u]
            pts = [uu.station_id] + list(seq)
            for p, q in zip(pts, pts[1:]):
                cam = EA.move_path(inst, p, q)
                ax.plot(self.px[cam], self.py[cam], color=cor, lw=S["rota"],
                        zorder=6, solid_capstyle="round", solid_joinstyle="round")
            for n, p in enumerate(seq, start=1):
                ax.add_patch(Circle((self.px[p], self.py[p]),
                                    uu.resource.a_r_m / 1000, facecolor=cor,
                                    alpha=0.13, edgecolor=cor, lw=0.5, zorder=3))
                ax.scatter([self.px[p]], [self.py[p]], s=S["ataque"], color=cor,
                           edgecolor="white", linewidth=0.8, zorder=8)
                ax.text(self.px[p], self.py[p], str(n), color="white",
                        fontsize=S["num"], fontweight="bold", ha="center",
                        va="center", zorder=9)
        for u in self.uni.values():
            st = u.station_id
            ax.scatter([self.px[st]], [self.py[st]], s=S["posto"], marker="s",
                       color=COR_UNID[u.idx], edgecolor="white", linewidth=0.8,
                       zorder=8)
        for p in marcar:
            ax.scatter([self.px[p]], [self.py[p]], s=S["anel"], facecolor="none",
                       edgecolor=TINTA, linewidth=1.1, zorder=10)
        for p in riscar:
            ax.scatter([self.px[p]], [self.py[p]], s=S["risco"], marker="x",
                       color=TINTA, linewidth=1.2, zorder=10)
        ax.scatter([0], [0], s=S["foco"], marker="*", color=TINTA, edgecolor="white",
                   linewidth=0.6, zorder=11)
        ax.set_xlim(*self.xlim)
        ax.set_ylim(*self.ylim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if titulo:
            ax.set_title(titulo, fontsize=S["titulo"], color=TINTA, loc="left",
                         pad=3, linespacing=1.15)
        if nota:
            ax.text(0.0, -0.01, nota, transform=ax.transAxes, fontsize=S["nota"],
                    color=TINTA2, va="top", ha="left")
        return dec


def _legenda(fig, unidades, *, recorte=False, cheias=False, ncol=4, y=0.0):
    """Legenda lida por linha (o matplotlib preenche por coluna: reordena)."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    h = [Patch(facecolor=QUEIMA, edgecolor="none", label="queima até 360 min"),
         Patch(facecolor="white", edgecolor=TINTA2, hatch="////",
               label="salva pelo plano"),
         Patch(facecolor=NUNCA, edgecolor="none", label="não queima"),
         Line2D([], [], marker="*", ls="", ms=8, mfc=TINTA, mec="white",
                label="foco"),
         Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=TINTA2,
                label="posição candidata")]
    if cheias:
        h.append(Line2D([], [], marker="o", ls="", ms=4, mfc=TINTA, mec="white",
                        label="candidata que ainda melhora"))
    if recorte:
        h.append(Line2D([], [], marker="D", ls="", ms=4, mfc=TINTA2, mec="white",
                        label="uma das 16 do recorte"))
    for u in unidades:
        h.append(Line2D([], [], color=COR_UNID[u], lw=S["rota"], marker="o", ms=5,
                        mfc=COR_UNID[u], mec="white", label=NOME_UNID[u]))
    h.append(Line2D([], [], marker="s", ls="", ms=4.5, mfc=TINTA2, mec="white",
                    label="posto (cor da unidade)"))
    h.append(Line2D([], [], marker="o", ls="", ms=9, mfc=COR_UNID[0], alpha=0.25,
                    mec=COR_UNID[0], label="área coberta pelo ataque"))
    linhas = math.ceil(len(h) / ncol)
    grade = [h[i * ncol:(i + 1) * ncol] for i in range(linhas)]
    ordem = [grade[r][c] for c in range(ncol) for r in range(linhas)
             if c < len(grade[r])]
    fig.legend(handles=ordem, loc="lower center", ncol=ncol, frameon=False,
               fontsize=S["legenda"], bbox_to_anchor=(0.5, y), columnspacing=1.0,
               handletextpad=0.35, handlelength=1.6, borderaxespad=0.2)


def _usadas(*planos):
    return sorted({u for s in planos for u, q in s.items() if q})


def _salva(fig, out):
    fig.savefig(out, dpi=250, facecolor="white")
    import matplotlib.pyplot as plt
    plt.close(fig)


def fig_construtiva(m: Mapa, out):
    import matplotlib.pyplot as plt
    tr = m.d["construtiva"]["trace"]
    n = len(tr) + 1
    fig, axs = plt.subplots(1, n, figsize=(LARGURA, 3.2))
    av0 = [a[0] for a in tr[0]["avaliadas"]]
    m.desenha(axs[0], {}, cheias=av0,
              titulo="Plano vazio\n%d células queimam" % m.d["base"],
              nota="%d das %d candidatas melhoram\no plano sozinhas (cheias)"
                   % (len(av0), len(m.d["cand"])))
    for k, passo in enumerate(tr, start=1):
        prox = [a[0] for a in tr[k]["avaliadas"]] if k < len(tr) else []
        reg = passo["regret"]
        txt = ("único ponto de inserção" if not math.isfinite(reg)
               else "arrependimento %.0f" % reg)
        nota = ("%d candidatas ainda melhoram" % len(prox) if prox else
                "nenhuma candidata melhora:\na construtiva para")
        m.desenha(axs[k], passo["seqs"], cheias=prox, marcar=[passo["pos"]],
                  titulo="Passo %d: ataque da unidade %d\nZ1 = %.0f (%s)"
                         % (k, passo["unidade"] + 1, passo["Z1"], txt),
                  nota=nota)
    _legenda(fig, _usadas(tr[-1]["seqs"]), cheias=True)
    fig.tight_layout(rect=(0, 0.19, 1, 1), w_pad=0.6)
    _salva(fig, out)


def fig_busca_local(m: Mapa, out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    tr = m.d["busca"]["trace"]
    melhoras = [r for r in tr if r["melhorou"]]
    planos = [m.d["construtiva"]["seqs"]] + [r["seqs"] for r in melhoras]
    n = max(len(planos), 2)
    fig = plt.figure(figsize=(LARGURA, 5.9))
    gs = fig.add_gridspec(2, n, height_ratios=[1.0, 0.55], hspace=0.12)
    for k, s in enumerate(planos):
        ax = fig.add_subplot(gs[0, k])
        if k == 0:
            m.desenha(ax, s, titulo="Partida: o plano da construtiva\nZ1 = %.0f"
                      % m.avalia(s).Z1)
            continue
        antes = {p for q in planos[k - 1].values() for p in q}
        depois = {p for q in s.values() for p in q}
        r = melhoras[k - 1]
        m.desenha(ax, s, marcar=sorted(depois - antes), riscar=sorted(antes - depois),
                  titulo="Depois de %s (anel)\nZ1 = %.0f"
                         % (NOME_VIZ[r["viz"]].replace("\n", " "), r["Z1"]))
    # linha do tempo do VND: uma linha por passagem, de volta a 1a vizinhanca
    ax = fig.add_subplot(gs[1, :])
    passagens, atual = [], []
    for r in tr:
        atual.append(r)
        if r["melhorou"]:
            passagens.append(atual)
            atual = []
    if atual:
        passagens.append(atual)
    w, h, gap = 1.0, 0.78, 0.1
    for i, pas in enumerate(passagens):
        y = -i
        for j, r in enumerate(pas):
            x = j * (w + gap)
            ok = r["melhorou"]
            ax.add_patch(FancyBboxPatch((x, y - h / 2), w, h,
                                        boxstyle="round,pad=0.0,rounding_size=0.08",
                                        facecolor="#e9f3fc" if ok else "white",
                                        edgecolor=TINTA if ok else "#c9c8c2",
                                        linewidth=1.1 if ok else 0.7))
            ax.text(x + w / 2, y + 0.14, NOME_VIZ[r["viz"]], ha="center",
                    va="center", fontsize=5.7, color=TINTA, linespacing=0.95)
            ax.text(x + w / 2, y - 0.23,
                    ("melhora no\n%dº sorteio" % r["sorteios"]) if ok else
                    "nada em\n%d sorteios" % r["sorteios"],
                    ha="center", va="center", fontsize=5.2, linespacing=0.95,
                    color=TINTA if ok else TINTA2,
                    fontweight="bold" if ok else "normal")
        fim = ("volta à\n1ª vizinhança" if pas[-1]["melhorou"] else
               "nenhuma melhora:\na busca para")
        ax.text(len(pas) * (w + gap) + 0.02, y, fim, va="center", fontsize=6.2,
                color=TINTA2, style="italic", linespacing=1.0)
        ax.text(-0.08, y, "passagem %d" % (i + 1), va="center", ha="right",
                fontsize=6.2, color=TINTA2)
    ax.set_xlim(-1.05, 7 * (w + gap) + 1.15)
    ax.set_ylim(-len(passagens) + 0.5, 0.62)
    ax.axis("off")
    ax.set_title("Descida em vizinhanças variáveis: as 7 vizinhanças, da mais barata "
                 "à mais cara, com até %d sorteios cada" % m.d["meta"]["sorteios_bl"],
                 fontsize=S["titulo"], color=TINTA, loc="left", pad=2)
    _legenda(fig, _usadas(*planos))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.12)
    _salva(fig, out)


def _escolhe_iteracoes(tr):
    """Tres iteracoes que mostram o mecanismo, com o rotulo de cada uma."""
    best = tr[-1]["Z1_melhor"]
    esc = []
    a = next((i for i, r in enumerate(tr) if r["Z1_busca"] == best
              and r["Z1_busca"] < r["Z1_construcao"]), None)
    if a is not None:
        esc.append((a, "a busca local melhora a construção"))
    b = next((i for i, r in enumerate(tr) if r["Z1_busca"] > best
              and r["Z1_busca"] == r["Z1_construcao"]), None)
    if b is not None:
        esc.append((b, "a busca local não melhora"))
    ja = {str(tr[i]["seqs_busca"]) for i, _ in esc}
    c = next((i for i, r in enumerate(tr) if r["Z1_busca"] == best
              and str(r["seqs_busca"]) not in ja), None)
    if c is not None:
        esc.append((c, "outro plano com o mesmo valor"))
    return sorted(esc)[:3]


def fig_grasp(m: Mapa, out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    tr = m.d["grasp"]["trace"]
    zc = np.array([r["Z1_construcao"] for r in tr])
    zb = np.array([r["Z1_busca"] for r in tr])
    zm = np.array([r["Z1_melhor"] for r in tr])
    it = np.arange(1, len(tr) + 1)
    distintos = len({str(r["seqs_busca"]) for r in tr})
    fig = plt.figure(figsize=(LARGURA, 4.55))
    gs = fig.add_gridspec(2, 3, height_ratios=[0.42, 1.0], hspace=0.38)
    ax = fig.add_subplot(gs[0, :])
    cor = COR_UNID[2]
    ax.vlines(it, zb, zc, color=cor, lw=0.8, alpha=0.8, zorder=2)
    ax.scatter(it, zc, s=14, facecolor="white", edgecolor=cor, linewidth=0.8,
               zorder=3)
    ax.scatter(it, zb, s=14, color=cor, edgecolor="white", linewidth=0.4, zorder=4)
    ax.step(it, zm, where="post", color=TINTA, lw=1.2, zorder=5)
    zg = m.avalia(m.d["construtiva"]["seqs"]).Z1
    lo, hi = min(zb.min(), zm.min()), max(zc.max(), zg)
    ax.set_xlim(0, len(tr) + 1)
    ax.set_ylim(hi + 0.45, lo - 0.45)          # menor e melhor: para cima
    ax.set_yticks(range(int(lo), int(hi) + 1))
    ax.set_xlabel("iteração (%d em %.0f s); %d planos diferentes depois da busca local"
                  % (len(tr), m.d["meta"]["orc_grasp"], distintos),
                  fontsize=6.6, color=TINTA, labelpad=2)
    ax.set_ylabel("Z1 (células\nque queimam)", fontsize=6.6, color=TINTA)
    ax.grid(True, axis="y", color=GRADE, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TINTA2, labelsize=6.4, length=2)
    ax.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=4, mfc="white", mec=cor,
               label="construção aleatorizada"),
        Line2D([], [], marker="o", ls="", ms=4, mfc=cor, mec="white",
               label="depois da busca local"),
        Line2D([], [], color=TINTA, lw=1.2, label="melhor até ali"),
        Line2D([], [], color=TINTA2, lw=0, label="(construtiva pura: Z1 = %.0f)" % zg)],
        loc="upper center", bbox_to_anchor=(0.5, 1.42), ncol=4, fontsize=6.2,
        frameon=False, handletextpad=0.3, columnspacing=1.2)
    planos = []
    for c, (i, rot) in enumerate(_escolhe_iteracoes(tr)):
        a = fig.add_subplot(gs[1, c])
        r = tr[i]
        m.desenha(a, r["seqs_busca"],
                  titulo="Iteração %d: Z1 %.0f → %.0f\n%s"
                         % (i + 1, r["Z1_construcao"], r["Z1_busca"], rot))
        planos.append(r["seqs_busca"])
    _legenda(fig, _usadas(*planos))
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.15, wspace=0.06)
    _salva(fig, out)


def fig_exato(m: Mapa, out):
    import matplotlib.pyplot as plt
    pool = m.d["pool"]
    ex = m.d["exato"]
    bl = m.d["busca"]["seqs"]
    fora = sorted({p for q in bl.values() for p in q} - set(pool))
    fig, axs = plt.subplots(1, 2, figsize=(LARGURA, 4.3))
    m.desenha(axs[0], ex["seqs"], recorte=pool,
              titulo="Exato (SCIP), só com as 16 posições do recorte\n"
                     "Z1 = %.0f: o limite, atingido por um plano viável" % ex["Z1"])
    m.desenha(axs[1], bl, recorte=pool, marcar=fora,
              titulo="Busca local, com as %d candidatas\n"
                     "Z1 = %.0f; anel: ataque fora do recorte"
                     % (len(m.d["cand"]), m.avalia(bl).Z1))
    _legenda(fig, _usadas(ex["seqs"], bl), recorte=True)
    # tight_layout nao enxerga o titulo de eixo com aspecto fixo: margem explicita
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.17, wspace=0.08)
    _salva(fig, out)


def desenha(dados: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "hatch.linewidth": 0.4})
    m = Mapa(dados)
    SAIDA.mkdir(parents=True, exist_ok=True)
    for nome, f in (("construtiva", fig_construtiva), ("busca_local", fig_busca_local),
                    ("grasp", fig_grasp), ("exato", fig_exato)):
        out = SAIDA / ("fase3_ilustra_%s.png" % nome)
        f(m, out)
        print("-> %s" % out)
    # o que as legendas e o texto vao citar
    tr = dados["construtiva"]["trace"]
    print("construtiva: passos (pos, unidade, regret, Z1, n que melhoram)",
          [(p["pos"], p["unidade"] + 1, p["regret"], p["Z1"], len(p["avaliadas"]))
           for p in tr])
    tb = dados["busca"]["trace"]
    print("busca local: visitas %d, melhoras %s, sorteios totais %d"
          % (len(tb), [(r["viz"], r["sorteios"], r["Z1"]) for r in tb if r["melhorou"]],
             sum(r["sorteios"] for r in tb)))
    tg = dados["grasp"]["trace"]
    print("grasp: iteracoes %d, planos distintos %d, construcao Z1 %s, busca Z1 %s, "
          "melhor %.0f desde a iteracao %d, iteracoes desenhadas %s"
          % (len(tg), len({str(r["seqs_busca"]) for r in tg}),
             sorted({r["Z1_construcao"] for r in tg}), sorted({r["Z1_busca"] for r in tg}),
             tg[-1]["Z1_melhor"],
             1 + next(i for i, r in enumerate(tg) if r["Z1_melhor"] == tg[-1]["Z1_melhor"]),
             [(i + 1, rot) for i, rot in _escolhe_iteracoes(tg)]))
    pool = set(dados["pool"])
    print("exato: Z1 %.0f, ataques %s | busca local fora do recorte: %s"
          % (dados["exato"]["Z1"], dados["exato"]["seqs"],
             sorted({p for q in dados["busca"]["seqs"].values() for p in q} - pool)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--so-desenha", action="store_true")
    a = ap.parse_args()
    if a.so_desenha:
        with open(CACHE, "rb") as f:
            dados = pickle.load(f)
    else:
        dados = calcula()
    print("calculo de %s, commit %s" % (dados["meta"]["inicio"], dados["meta"]["commit"]))
    desenha(dados)
    return 0


if __name__ == "__main__":
    sys.exit(main())
