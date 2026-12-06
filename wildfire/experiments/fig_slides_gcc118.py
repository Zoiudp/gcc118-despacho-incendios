# -*- coding: utf-8 -*-
"""Figuras e vídeos da apresentação final de GCC118 (10-11/12/2026).

O PROBLEMA
    A apresentação explica cada restrição do modelo com uma imagem do próprio
    trabalho. As imagens saem das instâncias e dos CSVs das campanhas, pelo
    mesmo avaliador, para que mostrem o que o modelo de fato faz.
A REGRA
    Grava em TrabalhoPL/apresentacao/assets/:
      fogo.mp4 + fogo_still.png   foco 55553, sem despacho e com o plano da
                                  busca local (bl@N de fase4_incerteza.csv):
                                  fogo, guarnições andando, atraso do ataque
      redes.png                   zoom de uma posição: rede do fogo, malha
                                  viária, raio de ataque e de segurança
      seguranca.png               o mesmo trecho de rota no nominal (seguro) e
                                  com 14 m/s (inseguro), com a violação que o
                                  avaliador acusa
      escada.png, qt.png, sens.png gráficos no estilo dos slides
O QUE NÃO É
    Não roda método de otimização: os planos vêm dos CSVs.

USO
    python -m wildfire.experiments.fig_slides_gcc118
"""
from __future__ import annotations

import csv
import json
import re
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.collections import LineCollection, PatchCollection  # noqa: E402
from matplotlib.patches import Circle, RegularPolygon  # noqa: E402

from wildfire.core import ea_model as EA  # noqa: E402
from wildfire.core.ea_model import Plan, evaluate  # noqa: E402
from wildfire.experiments.bancada import carrega_app  # noqa: E402
from wildfire.experiments.fase4_incerteza import _monta_cenario  # noqa: E402
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO  # noqa: E402
from wildfire.paths import PROJECT_ROOT, RL_DATA  # noqa: E402

DEST = PROJECT_ROOT / "TrabalhoPL" / "apresentacao" / "assets"
FOCO = 55553
NOMINAL = dict(vento_ms=12.0, vento_de=90.0, atraso_min=0.0)
# paleta dos slides
INK, PAPER, PAPER2 = "#1B2330", "#F6F3EE", "#ECE6DC"
FOGO, FOGO_CLARO, AZUL, VERDE = "#C8552B", "#F2A541", "#2F6EA5", "#2A8C82"
CINZA, TEXTO, PROTEGIDA = "#B9B2A6", "#4A5160", "#6B4E9B"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 15,
                     "axes.edgecolor": "#8A8F99", "axes.labelcolor": INK,
                     "xtick.color": TEXTO, "ytick.color": TEXTO,
                     "axes.facecolor": PAPER, "figure.facecolor": PAPER,
                     "savefig.facecolor": PAPER})


# ── geometria ─────────────────────────────────────────────────────────────────
class Geo:
    """Coordenadas em km, a partir das lon/lat da instância."""

    def __init__(self, inst):
        p = inst["params"]
        self.mx, self.my = p["m_per_lon"] / 1000.0, p["m_per_lat"] / 1000.0
        self.lon0 = float(np.mean(inst["lons"]))
        self.lat0 = float(np.mean(inst["lats"]))
        self.cx = (np.asarray(inst["lons"]) - self.lon0) * self.mx
        self.cy = (np.asarray(inst["lats"]) - self.lat0) * self.my
        d = [np.hypot(self.cx[i] - self.cx[j], self.cy[i] - self.cy[j])
             for i, j, _ in inst["fire_arcs"]]
        self.raio_hex = float(np.median(d)) / np.sqrt(3)   # circunraio
        pl, pt = EA.position_coords(inst)
        self.px = (np.asarray(pl) - self.lon0) * self.mx
        self.py = (np.asarray(pt) - self.lat0) * self.my
        rn = inst["res_net"]
        self.rx = (np.asarray(rn["lons"]) - self.lon0) * self.mx
        self.ry = (np.asarray(rn["lats"]) - self.lat0) * self.my
        self.estradas = [((self.rx[a], self.ry[a]), (self.rx[b], self.ry[b]))
                         for a, b, *_ in rn["arcs"] if a < b]

    def hexes(self, **kw):
        return PatchCollection([RegularPolygon((x, y), 6, radius=self.raio_hex * 0.98)
                                for x, y in zip(self.cx, self.cy)], **kw)

    def no(self, v):
        return float(self.rx[v]), float(self.ry[v])


def _plano_nominal(foco: int, plano: str = "bl@N") -> dict[int, list[int]]:
    with open(RL_DATA / "fase4_incerteza.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["foco"]) == foco and r["plano"] == plano and r["cen"] == "N":
                return {int(k): v for k, v in json.loads(r["seqs"]).items()}
    raise KeyError(foco)


def _trajetos(inst, plan, geo):
    """Por unidade: lista de (t0, t1, polilinha) dos deslocamentos e
    (t_chegada, t_saida, posição) das paradas, com os tempos do avaliador."""
    out = {}
    for u, seq in plan.routes.items():
        if not seq:
            continue
        un = next(x for x in plan.units if x.idx == u)
        sp = inst["station_pos"][int(un.station_id)]
        pernas, paradas = [], []
        orig, t0 = sp, un.resource.n_r
        for a in seq:
            cam = EA.move_path(inst, orig, a.pos) or [orig, a.pos]
            pts = np.array([geo.no(v) for v in cam])
            pernas.append((t0, a.t_arrive, pts))
            paradas.append((a.t_arrive, a.t_depart, a.pos))
            orig, t0 = a.pos, a.t_depart
        out[u] = dict(pernas=pernas, paradas=paradas, posto=geo.no(sp),
                      tipo=un.resource.attack)
    return out


def _onde(tr, t):
    """Posição da unidade no instante t: no posto antes de sair, interpolada
    ao longo da perna em curso, parada no fim da última perna concluída."""
    if t < tr["pernas"][0][0]:
        return tr["posto"]
    ultimo = tr["posto"]
    for t0, t1, pts in tr["pernas"]:
        if t0 <= t <= t1 and len(pts) > 1 and t1 > t0:
            seg = np.hypot(*np.diff(pts, axis=0).T)
            L = seg.sum()
            if L <= 0:
                return tuple(pts[-1])
            s = (t - t0) / (t1 - t0) * L
            acc = np.concatenate([[0], np.cumsum(seg)])
            k = min(int(np.searchsorted(acc, s, side="right")) - 1, len(seg) - 1)
            f = (s - acc[k]) / seg[k] if seg[k] > 0 else 0.0
            return tuple(pts[k] + f * (pts[k + 1] - pts[k]))
        if t > t1:
            ultimo = tuple(pts[-1])
    return ultimo


# ── vídeo do fogo ─────────────────────────────────────────────────────────────
def video_fogo(app):
    inst, units = _monta_cenario(app, FOCO, NOMINAL)
    geo = Geo(inst)
    # o plano do GRASP calibrado (grasp@N): 5 ataques; o da busca local faz 3
    # e mostra pouco do atraso neste foco
    seqs = _plano_nominal(FOCO, "grasp@N")
    plan = Plan.from_sequences(units, seqs)
    res = evaluate(inst, plan, HORIZONTE, **KW)
    assert res.feasible
    b0 = EA.free_arrival(inst)
    tf = res.t_fire
    prot = np.asarray(inst["protected"], dtype=bool)
    w = np.asarray(inst["node_weight"], dtype=float)
    tr = _trajetos(inst, plan, geo)
    a_r = units[0].resource.a_r_m / 1000.0
    ataques = [(a.t_arrive, a.pos, a.unit) for a in plan.attacks]

    fig, axs = plt.subplots(1, 2, figsize=(16, 8.0), dpi=100)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.03)
    cols = []
    xmin, xmax = geo.cx.min() - 3, geo.cx.max() + 3
    ymin, ymax = geo.cy.min() - 3, geo.cy.max() + 3
    titulos = ["sem despacho", "com o plano do GRASP calibrado"]
    marcas = []
    for ax, tit in zip(axs, titulos):
        ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_aspect("equal")
        ax.axis("off")
        pc = geo.hexes(edgecolor="#D3CABA", linewidth=0.8)
        ax.add_collection(pc)
        cols.append(pc)
        ax.add_collection(LineCollection(geo.estradas, colors=CINZA, linewidths=0.9))
        ax.scatter(geo.cx[prot], geo.cy[prot], s=26, marker="s", color=PROTEGIDA,
                   zorder=3)
        f0 = int(inst["foci"][0])
        ax.scatter([geo.cx[f0]], [geo.cy[f0]], s=260, marker="*", color=INK, zorder=6)
        ax.set_title(tit, fontsize=22, color=INK, pad=6)
    for u, t in tr.items():
        x, y = t["posto"]
        axs[1].scatter([x], [y], s=110, marker="s", color=INK, zorder=5)
    circ = {}
    for ta, p, u in ataques:
        c = Circle((geo.px[p], geo.py[p]), a_r, facecolor=AZUL, alpha=0.0,
                   edgecolor=AZUL, linewidth=2.0, zorder=4)
        axs[1].add_patch(c)
        circ[(ta, p)] = c
    pontos = {u: axs[1].scatter([], [], s=150, color=(AZUL if t["tipo"] == "direct"
                                                      else VERDE),
                                edgecolors="white", linewidths=1.5, zorder=7)
              for u, t in tr.items()}
    relogio = fig.text(0.5, 0.955, "", ha="center", fontsize=24, color=INK,
                       weight="bold")
    placar = [axs[0].text(0.5, -0.0, "", transform=axs[0].transAxes, ha="center",
                          fontsize=20, color=FOGO),
              axs[1].text(0.5, -0.0, "", transform=axs[1].transAxes, ha="center",
                          fontsize=20, color=FOGO)]

    def cor(t_arr, t):
        if t_arr > t:
            return PAPER2
        return FOGO_CLARO if t - t_arr < 30 else FOGO

    tempos = list(np.arange(0, HORIZONTE + 0.1, 3.0)) + [HORIZONTE] * 24

    def quadro(t):
        for pc, arr in zip(cols, (b0, tf)):
            pc.set_facecolor([cor(a, t) for a in arr])
        for (ta, p), c in circ.items():
            c.set_alpha(0.22 if t >= ta else 0.0)
            c.set_edgecolor(AZUL if t >= ta else (0, 0, 0, 0))
        for u, trj in tr.items():
            xy = _onde(trj, t)
            pontos[u].set_offsets([xy] if xy is not None else np.empty((0, 2)))
        relogio.set_text("t = %3.0f min" % t)
        for txt, arr in zip(placar, (b0, tf)):
            q = arr <= t
            txt.set_text("peso queimado %d  ·  %d células" % (w[q].sum(), q.sum()))
        return []

    DEST.mkdir(parents=True, exist_ok=True)
    quadro(HORIZONTE)
    fig.savefig(DEST / "fogo_still.png", dpi=100)
    anim = animation.FuncAnimation(fig, quadro, frames=tempos, blit=False)
    # H.264 com yuv420p exige largura e altura pares: o pad arredonda
    anim.save(DEST / "fogo.mp4", writer=animation.FFMpegWriter(
        fps=15, codec="libx264",
        extra_args=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p",
                    "-crf", "26"]))
    plt.close(fig)
    q0, q1 = b0 <= HORIZONTE, tf <= HORIZONTE
    print("fogo: sem %d (peso %d) | com %d (peso %d) | ataques %d"
          % (q0.sum(), w[q0].sum(), q1.sum(), w[q1].sum(), len(ataques)))
    return dict(peso_sem=int(w[q0].sum()), peso_com=int(w[q1].sum()),
                cel_sem=int(q0.sum()), cel_com=int(q1.sum()),
                ataques=len(ataques), unidades=len(tr))


# ── duas redes ────────────────────────────────────────────────────────────────
def figura_redes(app):
    inst, units = _monta_cenario(app, FOCO, NOMINAL)
    geo = Geo(inst)
    # a candidata que cobre mais células (empate: a mais perto do foco), para
    # que o raio de ataque apareça cobrindo mais de uma célula
    from wildfire.heuristics.ea.construct import candidatas
    f0 = int(inst["foci"][0])
    a_r = units[0].resource.a_r_m / 1000.0
    s_r = units[0].resource.s_r_m / 1000.0
    p = max(candidatas(inst, HORIZONTE),
            key=lambda q: (len(EA.covered_cells(inst, q, units[0].resource.a_r_m)),
                           -np.hypot(geo.px[q] - geo.cx[f0], geo.py[q] - geo.cy[f0])))
    cob = set(int(c) for c in EA.covered_cells(inst, p, units[0].resource.a_r_m))
    fig, ax = plt.subplots(figsize=(9, 8), dpi=150)
    fig.subplots_adjust(0, 0, 1, 1)
    x0, y0 = geo.px[p], geo.py[p]
    ax.set_xlim(x0 - 9, x0 + 9); ax.set_ylim(y0 - 8, y0 + 8); ax.set_aspect("equal")
    ax.axis("off")
    fc = [("#F3D1BF" if i in cob else PAPER2) for i in range(inst["n_nodes"])]
    ax.add_collection(geo.hexes(facecolor=fc, edgecolor="#CFC6B6", linewidth=1.0))
    arcos = [((geo.cx[i], geo.cy[i]), (geo.cx[j], geo.cy[j]))
             for i, j, _ in inst["fire_arcs"] if i < j]
    ax.add_collection(LineCollection(arcos, colors=FOGO, linewidths=0.8, alpha=0.45))
    ax.scatter(geo.cx, geo.cy, s=14, color=FOGO, zorder=3)
    ax.add_collection(LineCollection(geo.estradas, colors="#7C7466", linewidths=1.6,
                                     zorder=4))
    ax.scatter(geo.rx, geo.ry, s=9, color="#7C7466", zorder=4)
    ax.add_patch(Circle((x0, y0), a_r, facecolor=AZUL, alpha=0.18, edgecolor=AZUL,
                        linewidth=2.5, zorder=5))
    ax.add_patch(Circle((x0, y0), s_r, facecolor="none", edgecolor=INK,
                        linewidth=2.0, linestyle="--", zorder=6))
    ax.scatter([x0], [y0], s=220, color=AZUL, edgecolors="white", linewidths=2,
               zorder=7)
    fig.savefig(DEST / "redes.png", dpi=150)
    plt.close(fig)
    print("redes: posição %d cobre %d células" % (p, len(cob)))
    return dict(cobertas=len(cob))


# ── segurança ─────────────────────────────────────────────────────────────────
PADRAO = re.compile(r"unidade (\d+): passa pelo nó (\d+) em ([\d.]+) min, com o "
                    r"fogo na célula (\d+) desde ([\d.]+) min")


def figura_seguranca(app):
    """Procura, entre as 16 instâncias, um plano nominal que fica inseguro com
    14 m/s, e desenha o trecho nos dois cenários."""
    focos = [int(r["foco"]) for r in csv.DictReader(
        open(RL_DATA / "fase3_instancias.csv", encoding="utf-8"))]
    achado = None
    for g in focos:
        seqs = _plano_nominal(g)
        if not seqs:
            continue
        i14, u14 = _monta_cenario(app, g, dict(NOMINAL, vento_ms=14.0))
        r = evaluate(i14, Plan.from_sequences(u14, seqs), HORIZONTE, **KW)
        for v in r.violations:
            m = PADRAO.search(v)
            if m:
                achado = (g, seqs, m)
                break
        if achado:
            break
    assert achado, "nenhuma violação de segurança com 14 m/s"
    g, seqs, m = achado
    u, no, t_passa, cel, t_fogo = (int(m.group(1)), int(m.group(2)),
                                   float(m.group(3)), int(m.group(4)),
                                   float(m.group(5)))
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.4), dpi=110)
    fig.subplots_adjust(0.01, 0.02, 0.99, 0.9, wspace=0.04)
    info = {}
    for ax, (rot, cen) in zip(axs, (("vento de 12 m/s (previsto)", NOMINAL),
                                    ("vento de 14 m/s", dict(NOMINAL, vento_ms=14.0)))):
        inst, units = _monta_cenario(app, g, cen)
        geo = Geo(inst)
        plan = Plan.from_sequences(units, seqs)
        res = evaluate(inst, plan, HORIZONTE, **dict(KW))
        tf = res.t_fire
        # a perna da unidade u que passa pelo nó
        un = next(x for x in units if x.idx == u)
        orig = inst["station_pos"][int(un.station_id)]
        t0, perna = un.resource.n_r, None
        for a in plan.routes[u]:
            cam = EA.move_path(inst, orig, a.pos)
            if no in cam:
                perna = (cam, t0)
                break
            orig, t0 = a.pos, a.t_depart
        assert perna is not None
        cam, t0 = perna
        xs = np.array([geo.no(v) for v in cam])
        ax.set_aspect("equal"); ax.axis("off")
        pad = 7
        ax.set_xlim(xs[:, 0].min() - pad, xs[:, 0].max() + pad)
        ax.set_ylim(xs[:, 1].min() - pad, xs[:, 1].max() + pad)
        cores = [(FOGO if t <= t_passa else (FOGO_CLARO if t <= HORIZONTE else PAPER2))
                 for t in tf]
        ax.add_collection(geo.hexes(facecolor=cores, edgecolor="#D3CABA", linewidth=0.8))
        ax.add_collection(LineCollection(geo.estradas, colors=CINZA, linewidths=0.9))
        ax.plot(xs[:, 0], xs[:, 1], color=AZUL, lw=4, zorder=5)
        ax.scatter([geo.no(no)[0]], [geo.no(no)[1]], s=380, facecolor="none",
                   edgecolor=INK, linewidths=3, zorder=6)
        ax.scatter([geo.cx[cel]], [geo.cy[cel]], s=120, marker="X", color=INK, zorder=6)
        ax.set_title(rot, fontsize=22, color=INK)
        info[rot] = round(float(tf[cel]), 1)
    fig.savefig(DEST / "seguranca.png", dpi=110)
    plt.close(fig)
    print("seguranca: foco %d unidade %d nó %d passa %.1f, fogo %.1f (nominal: %s)"
          % (g, u, no, t_passa, t_fogo, info))
    return dict(foco=g, passa=t_passa, fogo14=t_fogo,
                fogo12=info["vento de 12 m/s (previsto)"])


# ── gráficos ──────────────────────────────────────────────────────────────────
def le(nome):
    with open(RL_DATA / nome, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def grafico_escada():
    L = le("mip_escada_reparada.csv")
    por = defaultdict(list)
    for r in L:
        por[int(r["max_pos"])].append(r)
    ks = sorted(por)
    tempo = [st.median(float(r["tempo_s"]) for r in por[k]) for k in ks]
    ot = [sum(1 for r in por[k] if r["status"] == "optimal") for k in ks]
    nv = [st.median(float(r["n_vars"]) for r in por[k]) for k in ks]
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=217)
    cores = [AZUL if o == 8 else FOGO for o in ot]
    ax.bar(range(len(ks)), ot, color=cores, width=0.62)
    for i, (o, v) in enumerate(zip(ot, nv)):
        ax.text(i, o + 0.15, "%d/8" % o, ha="center", fontsize=17, color=INK,
                weight="bold")
        ax.text(i, 0.3, "%d var." % v, ha="center", fontsize=12, color="white")
    ax.set_xticks(range(len(ks)), [str(k) for k in ks], fontsize=16)
    ax.set_xlabel("posições de ataque entregues ao modelo", fontsize=17)
    ax.set_ylabel("instâncias com ótimo provado em 60 s", fontsize=16)
    ax.set_ylim(0, 9.2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DEST / "escada.png", dpi=217)
    plt.close(fig)


def grafico_qt():
    """Usa os pontos de fig_fase4 (mesmas convenções)."""
    from wildfire.experiments import fig_fase4 as F
    pa, prova = F.regime_a()
    pb = F.regime_b()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.6), dpi=190)
    xs = [0.1] + [t for t in prova for _ in (0, 1)] + [14.0]
    ys = [0] + [v for k in range(len(prova)) for v in (k, k + 1)] + [len(prova)]
    a1.plot(xs, ys, "-", color=INK, lw=3, label="exato fiel (SCIP): ótimo provado")
    est = {"Construtiva": (AZUL, "o"), "Constr.\\ + BL (12)": ("#7FA7CC", "o"),
           "Constr.\\ + BL (200)": (VERDE, "o"), "GRASP 1 s": (FOGO, "v"),
           "GRASP 3 s": (FOGO, "D"), "GRASP 10 s": (FOGO, "^"),
           "GRASP original 5 s": (FOGO, "v"), "GRASP original 20 s": (FOGO, "^"),
           "GRASP calibrado 20 s": ("#8C3A16", "*")}
    for rot, t, h in pa:
        c, mk = est[rot]
        a1.plot([t], [h], mk, color=c, ms=15, label=rot.replace("\\ ", " "),
                markeredgecolor="white")
    a1.set_xscale("log"); a1.set_xlim(0.1, 14); a1.set_ylim(-0.3, 8.7)
    a1.set_xticks([0.1, 0.3, 1, 3, 10], ["0,1", "0,3", "1", "3", "10"])
    a1.set_xlabel("tempo [s]", fontsize=17)
    a1.set_ylabel("instâncias no ótimo (de 8)", fontsize=17)
    a1.set_title("(a) 16 posições, com ótimo provado", fontsize=17, color=INK)
    gr = [(t, 100 * v) for rot, t, v in pb if rot.startswith("GRASP original")]
    a2.plot([x for x, _ in gr], [y for _, y in gr], "-", color=FOGO, lw=1.2)
    for rot, t, v in pb:
        c, mk = est[rot]
        a2.plot([t], [100 * v], mk, color=c, ms=18 if mk == "*" else 15,
                label=rot.replace("\\ ", " "), markeredgecolor="white")
    a2.set_xscale("log")
    a2.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    a2.set_xlabel("tempo [s] (mediana por instância)", fontsize=17)
    a2.set_ylabel("fogo evitado [%] (mediana)", fontsize=17)
    a2.set_title("(b) todas as candidatas, sem exato", fontsize=17, color=INK)
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False)
    # uma legenda só, abaixo dos painéis, sem cobrir dado
    vistos = {}
    for a in (a1, a2):
        for h, lab in zip(*a.get_legend_handles_labels()):
            vistos.setdefault(lab, h)
    fig.legend(list(vistos.values()), list(vistos.keys()), loc="lower center",
               ncol=4, fontsize=12.5, frameon=False, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(DEST / "qt.png", dpi=190)
    plt.close(fig)


def grafico_sens():
    L = le("fase4_oat.csv")
    nom = [x for x in L if x["fator"] == "nominal"]
    eixos = [("vento", "vento_ms", "vento [m/s]", 12.0),
             ("direcao", "vento_de", "direção de origem [graus]", 90.0),
             ("atraso", "atraso_min", "atraso de saída [min]", 0.0)]

    def ev(x):
        b = float(x["base_Z1"])
        return 100 * (b - float(x["Z1_rep"])) / b
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.6), dpi=190, sharey="row",
                           sharex="col", gridspec_kw=dict(height_ratios=[1.6, 1]))
    for k, (fator, col, rot, x0) in enumerate(eixos):
        rows = [x for x in L if x["fator"] == fator] + nom
        xs = sorted({float(x[col]) for x in rows})
        for plano, (mk, cor, leg, fill) in {
                "ws_bl": ("o", INK, "plano refeito no cenário", False),
                "bl@N": ("s", AZUL, "plano previsto, reparado", True)}.items():
            ys = [st.median(ev(x) for x in rows if x["plano"] == plano
                            and float(x[col]) == v) for v in xs]
            ax[0, k].plot(xs, ys, "-" + mk, color=cor, lw=2.5, ms=11,
                          mfc=cor if fill else PAPER, label=leg)
        inv = [sum(1 - int(x["viavel_bruto"]) for x in rows if x["plano"] == "bl@N"
                   and float(x[col]) == v) for v in xs]
        ax[1, k].bar(xs, inv, width=(xs[-1] - xs[0]) / (len(xs) * 1.8), color=FOGO)
        for a in ax[:, k]:
            a.axvline(x0, color="#8A8F99", ls=":", lw=1.2)
            a.spines[["top", "right"]].set_visible(False)
        ax[1, k].set_xlabel(rot, fontsize=17)
        marcas = [60.0, 75.0, 90.0, 105.0, 120.0] if fator == "direcao" else xs
        ax[1, k].set_xticks(marcas, ["%g" % v for v in marcas])
    ax[0, 0].set_ylabel("fogo evitado [%]", fontsize=16)
    ax[1, 0].set_ylabel("planos inviáveis\n(de 16)", fontsize=16)
    ax[1, 0].set_ylim(0, 16)
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=14, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(DEST / "sens.png", dpi=190)
    plt.close(fig)


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)
    info = {"fogo": video_fogo(app), "redes": figura_redes(app),
            "seguranca": figura_seguranca(app)}
    grafico_escada(); grafico_qt(); grafico_sens()
    json.dump(info, open(DEST / "numeros_slides.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print(json.dumps(info, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
