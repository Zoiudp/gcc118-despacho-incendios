# -*- coding: utf-8 -*-
"""Números, tabelas e figuras do relatório final de GCC118 (Fase 4).

O PROBLEMA
    O relatório final consolida as fases. Todo número dele tem de sair de um
    arquivo de resultado, por um script, para não ser digitado à mão.
A REGRA
    Lê os CSVs das campanhas e grava, em TrabalhoPL/relatorio_final/:
      numeros.tex        macros \\nXxx com cada número citado no texto
      tab_instancias.tex as linhas da tabela de instâncias
      figs/*.png         qualidade x tempo (regimes A e B) e incerteza
    Convenções: fogo evitado = (Z1 sem despacho - Z1)/Z1 sem despacho;
    métodos com várias sementes entram, por instância, com a mediana delas;
    entre instâncias, mediana por instância. Testes pareados de Wilcoxon,
    com Holm dentro de cada família.
O QUE NÃO É
    Não roda método nenhum.

USO
    python -m wildfire.experiments.fig_fase4
"""
from __future__ import annotations

import csv
import json
import statistics as st
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from wildfire.paths import PROJECT_ROOT, RL_DATA  # noqa: E402

DEST = PROJECT_ROOT / "TrabalhoPL" / "relatorio_final"
FIGS = DEST / "figs"
TOL = 1e-6
MACROS: dict[str, str] = {}


def mac(nome: str, valor, fmt: str | None = None) -> None:
    assert nome.isalpha(), nome
    if fmt is not None:
        valor = format(valor, fmt)
    MACROS[nome] = str(valor).replace(".", "{,}")


def pct(x: float, casas: int = 1) -> str:
    return format(100 * x, ".%df" % casas)


def le(nome):
    with open(RL_DATA / nome, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def holm(ps: dict) -> dict:
    ordem = sorted(ps, key=lambda k: ps[k])
    m, out, ac = len(ordem), {}, 0.0
    for r, k in enumerate(ordem):
        ac = max(ac, min(1.0, (m - r) * ps[k]))
        out[k] = ac
    return out


def wil(d: np.ndarray) -> float:
    nz = d[np.abs(d) > TOL]
    return 1.0 if len(nz) == 0 else float(wilcoxon(nz).pvalue)


# ── instâncias ────────────────────────────────────────────────────────────────
def instancias():
    L = le("fase3_instancias.csv")
    # porte do modelo FIEL (o modelo final do relatório), não o da Fase 3
    fiel = {r["foco"]: r for r in le("fase4_exato_fiel.csv") if r["tipo"] == "fiel"}
    linhas = []
    for r in sorted(L, key=lambda r: int(r["inst"])):
        f = fiel.get(r["foco"])
        linhas.append("%s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
            r["inst"], r["foco"], "A, B" if "A" in r["regimes"] else "B",
            r["N_f"], r["N_r"], r["n_cand"], r["queimam_sem_despacho"],
            r["protegidas_queimam"], r["base_Z1"].replace(".0", ""),
            "%s / %s" % (f["n_vars"], f["n_cons"]) if f else "--"))
    (DEST / "tab_instancias.tex").write_text("\n".join(linhas) + "\n",
                                             encoding="utf-8")
    nc = [int(r["n_cand"]) for r in L]
    nr = [int(r["N_r"]) for r in L]
    mac("nCandMin", min(nc)); mac("nCandMax", max(nc))
    mac("nCandMed", st.median(nc), "g")
    mac("nNrMin", min(nr)); mac("nNrMax", max(nr))
    mac("nInstProt", sum(1 for r in L if int(r["protegidas_queimam"]) > 0))


# ── regime A ──────────────────────────────────────────────────────────────────
def regime_a():
    fiel = {int(r["foco"]): r for r in le("fase4_exato_fiel.csv")}
    rs = le("fase4_exato_fiel.csv")
    otimo = {int(r["foco"]): float(r["obj"]) for r in rs if r["tipo"] == "fiel"}
    legado = {int(r["foco"]): r for r in rs if r["tipo"] == "legado"}
    fixos = [r for r in rs if r["tipo"] == "fixo"]
    tf = [float(r["tempo_s"]) for r in rs if r["tipo"] == "fiel"]
    assert all(r["status"] == "optimal" for r in rs if r["tipo"] == "fiel")
    mac("nFielTempoMed", st.median(tf), ".2f")
    mac("nFielTempoMin", min(tf), ".2f"); mac("nFielTempoMax", max(tf), ".2f")
    mac("nFielVars", st.median(int(r["n_vars"]) for r in rs if r["tipo"] == "fiel"), ".0f")
    mac("nFielCons", st.median(int(r["n_cons"]) for r in rs if r["tipo"] == "fiel"), ".0f")
    mac("nLegVars", st.median(int(r["n_vars"]) for r in legado.values()), ".0f")
    mac("nLegCons", st.median(int(r["n_cons"]) for r in legado.values()), ".0f")
    mac("nLegAceitos", sum(int(r["viavel"]) for r in legado.values()))
    mac("nFixos", len(fixos))
    mac("nFixosOk", sum(1 for r in fixos if r["obj"]
                        and abs(float(r["obj"]) - float(r["Z1_aval"])) < 1e-4))
    muda = [g for g in otimo if abs(otimo[g] - float(legado[g]["obj"])) > TOL]
    mac("nFielMuda", len(muda))
    assert muda == [46412], muda

    f3 = [r for r in le("fase3.csv") if r["regime"] == "A"]
    f3 += [r for r in le("fase3_bl200.csv") if r["regime"] == "A"]
    por = defaultdict(lambda: defaultdict(list))
    for r in f3:
        if r["metodo"] == "exato":
            continue
        chave = r["metodo"] + ("@" + r["orcamento_s"] if r["orcamento_s"] else "")
        por[chave][int(r["foco"])].append(float(r["Z1"]))
        por["t:" + chave][int(r["foco"])].append(float(r["tempo_s"]))
    metodos = [("gulosa", "Construtiva", "Constr"),
               ("gulosa+bl", "Constr.\\ + BL (12)", "BLdoze"),
               ("gulosa+bl200", "Constr.\\ + BL (200)", "BLdz"),
               ("grasp@1.0", "GRASP 1 s", "GRum"),
               ("grasp@3.0", "GRASP 3 s", "GRtres"),
               ("grasp@10.0", "GRASP 10 s", "GRdez")]
    pontos = []
    for chave, rot, tag in metodos:
        z = {g: st.median(v) for g, v in por[chave].items()}
        t = st.median(st.median(v) for v in por["t:" + chave].values())
        hit = sum(1 for g in z if abs(z[g] - otimo[g]) < TOL)
        gap = max((z[g] - otimo[g]) / otimo[g] for g in z)
        assert all(z[g] >= otimo[g] - TOL for g in z), chave   # nunca abaixo
        mac("nA%sHit" % tag, hit); mac("nA%sGap" % tag, pct(gap, 2))
        mac("nA%sT" % tag, t, ".2f")
        pontos.append((rot, t, hit))
    # curva do exato
    ex = [r for r in le("fase4_exato_tempo.csv") if r["cortes"] == "1"]
    curva = defaultdict(int)
    tempos = defaultdict(list)
    for r in ex:
        lim = float(r["limite_s"])
        tempos[lim].append(float(r["tempo_s"]))
        if r["obj"] and r["viavel"] == "1" and \
                abs(float(r["obj"]) - otimo[int(r["foco"])]) < TOL:
            curva[lim] += 1
    lims = sorted(tempos)
    # A curva do exato: instâncias com ótimo PROVADO até t, com o tempo total
    # da execução de 60 s (montagem do modelo incluída). Os limites menores são
    # execuções separadas e não formam curva monótona (medido em 01/12/2026:
    # 4 instâncias com 0,05 s e 3 com 0,1 s); ficam só no CSV.
    prova = sorted(float(r["tempo_s"]) for r in ex
                   if r["limite_s"] == "60.0" and r["status"] == "optimal")
    assert len(prova) == 8
    # cortes
    sc = {int(r["foco"]): r for r in le("fase4_exato_tempo.csv") if r["cortes"] == "0"}
    cc = {int(r["foco"]): r for r in ex if r["limite_s"] == "60.0"}
    raiz = [g for g in cc if int(cc[g]["nos"]) <= 1]
    menos = [g for g in cc if int(cc[g]["nos"]) < int(sc[g]["nos"])]
    mac("nRaiz", len(raiz)); mac("nCortesMenosNos", len(menos))
    g0 = max(cc, key=lambda g: int(sc[g]["nos"]))
    mac("nCortesFoco", g0); mac("nCortesNosCom", cc[g0]["nos"])
    mac("nCortesNosSem", sc[g0]["nos"])
    mac("nCortesTCom", float(cc[g0]["tempo_s"]), ".1f")
    mac("nCortesTSem", float(sc[g0]["tempo_s"]), ".1f")
    return pontos, prova


# ── regime B ──────────────────────────────────────────────────────────────────
def regime_b():
    base = {int(r["foco"]): float(r["base_Z1"]) for r in le("fase3_instancias.csv")}
    L = [r for r in le("fase3.csv") if r["regime"] == "B"]
    L += [r for r in le("fase3_bl200.csv") if r["regime"] == "B"]
    por = defaultdict(lambda: defaultdict(list))
    tem = defaultdict(lambda: defaultdict(list))
    for r in L:
        chave = r["metodo"] + ("@" + r["orcamento_s"] if r["orcamento_s"] else "")
        por[chave][int(r["foco"])].append(float(r["Z1"]))
        tem[chave][int(r["foco"])].append(float(r["tempo_s"]))
    for r in le("c1_grasp_calibrado.csv"):
        g = int(r["foco"])
        if r["versao"] == "calibrado" and r["g_r"] == "3" and g in base:
            assert abs(float(r["base_Z1"]) - base[g]) < TOL
            por["gcal"][g].append(float(r["Z1"]))
            tem["gcal"][g].append(float(r["t_decisao_s"]))
    assert all(len(por["gcal"][g]) == 3 for g in base)
    metodos = [("gulosa", "Construtiva", "Constr"),
               ("gulosa+bl", "Constr.\\ + BL (12)", "BLdoze"),
               ("gulosa+bl200", "Constr.\\ + BL (200)", "BLdz"),
               ("grasp@5.0", "GRASP original 5 s", "GRcinco"),
               ("grasp@20.0", "GRASP original 20 s", "GRvinte"),
               ("gcal", "GRASP calibrado 20 s", "GRcal")]
    z = {c: {g: st.median(v) for g, v in por[c].items()} for c, _, _ in metodos}
    ev = {c: {g: (base[g] - z[c][g]) / base[g] for g in base} for c, _, _ in metodos}
    pontos = []
    for c, rot, tag in metodos:
        v = [ev[c][g] for g in sorted(base)]
        t = st.median(st.median(x) for x in tem[c].values())
        mac("nB%sEv" % tag, pct(st.median(v), 2))
        mac("nB%sQa" % tag, pct(np.percentile(v, 25), 2))
        mac("nB%sQb" % tag, pct(np.percentile(v, 75), 2))
        mac("nB%sT" % tag, t, ".2f")
        pontos.append((rot, t, st.median(v)))
    trio = ("gulosa", "gulosa+bl200", "gcal")
    for c, tag in zip(trio, ("Constr", "BLdz", "GRcal")):
        mac("nB%sMelhor" % tag, sum(
            1 for g in base if z[c][g] <= min(z[k][g] for k in trio) + TOL))
    # o custo do recorte: ótimo fiel sobre 16 posições contra o melhor plano
    # conhecido com todas as candidatas, nas 8 instâncias comuns
    otimo = {int(r["foco"]): float(r["obj"]) for r in le("fase4_exato_fiel.csv")
             if r["tipo"] == "fiel"}
    melhor_todas = {g: min(min(por[c][g]) for c, _, _ in metodos) for g in otimo}
    ev_ot = [(base[g] - otimo[g]) / base[g] for g in sorted(otimo)]
    ev_td = [(base[g] - melhor_todas[g]) / base[g] for g in sorted(otimo)]
    dif = np.array(ev_td) - np.array(ev_ot)
    assert (dif >= -TOL).all(), "melhor com todas pior que o ótimo do recorte"
    mac("nRecOt", pct(st.median(ev_ot), 2)); mac("nRecTodas", pct(st.median(ev_td), 2))
    mac("nRecDif", pct(float(np.median(dif)), 2))
    mac("nRecPos", int((dif > TOL).sum()))
    pares = {"bl": ("gulosa+bl200", "gulosa"), "gr": ("gcal", "gulosa+bl200"),
             "cal": ("gcal", "grasp@20.0")}
    ps, inf = {}, {}
    for k, (a, b) in pares.items():
        d = np.array([ev[a][g] - ev[b][g] for g in sorted(base)])
        ps[k] = wil(d)
        inf[k] = d
    ph = holm(ps)
    for k, tag in (("bl", "PBL"), ("gr", "PGR"), ("cal", "PCal")):
        d = inf[k]
        mac("n%sMelhor" % tag, int((d > TOL).sum()))
        mac("n%sPior" % tag, int((d < -TOL).sum()))
        mac("n%sIgual" % tag, int((np.abs(d) <= TOL).sum()))
        mac("n%sP" % tag, ph[k], ".3f")
    return pontos


# ── calibração: teste com e sem as 16 instâncias desta fase ──────────────────
def calibracao():
    f3 = {int(r["foco"]) for r in le("fase3_instancias.csv")}
    T = defaultdict(dict)
    with open(RL_DATA / "smac" / "teste_grasp.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            T[int(r["foco"])][r["versao"]] = float(r["Z1"]) / float(r["base"])
    treino = set(json.load(open(RL_DATA / "smac" / "incumbente_grasp.json",
                                encoding="utf-8"))["treino"])
    assert not (treino & set(T)), "treino e teste se cruzam"
    assert not (treino & f3), "treino cruza as instâncias da Fase 3"
    for tag, focos in (("Todas", sorted(T)), ("Sem", sorted(set(T) - f3))):
        d = np.array([T[g]["padrao"] - T[g]["calibrado"] for g in focos])
        mac("nCal%sN" % tag, len(focos))
        mac("nCal%sMelhor" % tag, int((d > TOL).sum()))
        mac("nCal%sPior" % tag, int((d < -TOL).sum()))
        mac("nCal%sIgual" % tag, int((np.abs(d) <= TOL).sum()))
        mac("nCal%sMedia" % tag, pct(d.mean(), 2))
        mac("nCal%sP" % tag, wil(d), ".3f")
    mac("nCalInter", len(f3 & set(T)))


ESTILO = {   # o mesmo método tem a mesma cor nos dois painéis
    "Construtiva": ("#1f77b4", "s"), "Constr.\\ + BL (12)": ("#ff7f0e", "s"),
    "Constr.\\ + BL (200)": ("#2ca02c", "s"),
    "GRASP 1 s": ("#9467bd", "v"), "GRASP 3 s": ("#9467bd", "D"),
    "GRASP 10 s": ("#9467bd", "^"),
    "GRASP original 5 s": ("#9467bd", "v"), "GRASP original 20 s": ("#9467bd", "^"),
    "GRASP calibrado 20 s": ("#8c564b", "*"),
}


def escada():
    """Tratabilidade do modelo da Fase 2 (sem as correções fiéis), por degrau
    de posições: porte, tempo, gap e otimalidade provada, mais o fogo evitado
    do plano viável (o reparado onde o plano do solver era inviável)."""
    L = le("mip_escada_reparada.csv")
    por = defaultdict(list)
    for r in L:
        por[int(r["max_pos"])].append(r)
    linhas = []
    for k in sorted(por):
        rs = por[k]
        med = lambda c: st.median(float(r[c]) for r in rs if r[c] != "")
        ev = st.median((float(r["base_Z1"]) - float(r["Z1_reparado"] or r["Z1"]))
                       / float(r["base_Z1"]) for r in rs)
        n_ot = sum(1 for r in rs if r["status"] == "optimal")
        linhas.append("%d & %s & %s & %s & %s & %d/%d & %s \\\\" % (
            k, format(med("n_vars"), ".0f"), format(med("n_cons"), ".0f"),
            format(med("tempo_s"), ".2f").replace(".", "{,}"),
            format(100 * med("gap"), ".2f").replace(".", "{,}"),
            n_ot, len(rs), pct(ev, 2).replace(".", "{,}")))
    (DEST / "tab_escada.tex").write_text("\n".join(linhas) + "\n", encoding="utf-8")


def figura_qt(pa, prova, pb):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    # escada: em cada t_k (ordenado) a contagem sobe de k para k+1
    xs = [0.1] + [t for t in prova for _ in (0, 1)] + [12.0]
    ys = [0] + [v for k in range(len(prova)) for v in (k, k + 1)] + [len(prova)]
    a1.plot(xs, ys, "-", color="black", lw=1.6,
            label="exato fiel: ótimo provado até t")
    for rot, t, h in pa:
        c, mk = ESTILO[rot]
        a1.plot([t], [h], mk, color=c, ms=8, label=rot.replace("\\ ", " "))
    a1.axhline(8, ls="--", color="gray", lw=0.8)
    a1.set_xscale("log"); a1.set_xlim(0.1, 12); a1.set_ylim(-0.3, 8.6)
    a1.set_xlabel("tempo [s]")
    a1.set_ylabel("instâncias no ótimo (de 8)")
    a1.set_title("(a) regime A: 16 posições, com ótimo provado")
    a1.legend(fontsize=7, loc="lower right")
    gr = [(t, 100 * v) for rot, t, v in pb if rot.startswith("GRASP original")]
    a2.plot([x for x, _ in gr], [y for _, y in gr], "-", color="#9467bd", lw=0.8)
    for rot, t, v in pb:
        c, mk = ESTILO[rot]
        a2.plot([t], [100 * v], mk, color=c, ms=9 if mk == "*" else 8,
                label=rot.replace("\\ ", " "))
    a2.set_xscale("log")
    a2.set_xlabel("tempo [s] (mediana por instância)")
    a2.set_ylabel("fogo evitado [%] (mediana por instância)")
    a2.set_title("(b) regime B: todas as candidatas, sem exato")
    a2.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "qualidade_tempo.png", dpi=200, facecolor="white")
    plt.close(fig)


def figura_incerteza():
    """Um ponto por cenário de teste: mediana por instância do fogo evitado
    (plano nominal, plano da regra `media`, informação perfeita) contra o
    vento, e fração de instâncias com o plano nominal inviável como foi feito,
    contra o atraso. Só a busca local (bl), o método com informação perfeita."""
    esc = {(int(r["foco"]), r["metodo"], r["regra"]): r["plano"]
           for r in le("fase4_resumo.csv")}
    L = [r for r in le("fase4_incerteza.csv") if r["plano"] != "FIM"]
    d = {(int(r["foco"]), r["plano"], r["cen"]): r for r in L}
    cens = {}
    for r in L:
        if r["tipo"] == "teste":
            cens[r["cen"]] = (float(r["vento_ms"]), float(r["vento_de"]),
                              float(r["atraso_min"]))
    focos = sorted({int(r["foco"]) for r in L})

    def ev(r):
        b = float(r["base_Z1"])
        return (b - float(r["Z1_rep"])) / b

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for c, (v, dirc, atr) in sorted(cens.items(), key=lambda kv: kv[1][0]):
        nom = [ev(d[(g, esc[(g, "bl", "nominal")], c)]) for g in focos]
        med = [ev(d[(g, esc[(g, "bl", "media")], c)]) for g in focos]
        ws = [ev(d[(g, "ws_bl@" + c, c)]) for g in focos]
        a1.plot([v], [100 * st.median(ws)], "o", mfc="none", color="black", ms=7)
        a1.plot([v], [100 * st.median(nom)], "s", color="#2ca02c", ms=6)
        a1.plot([v], [100 * st.median(med)], "^", color="#d62728", ms=6)
        inv = np.mean([1 - int(d[(g, esc[(g, "bl", "nominal")], c)]["viavel_bruto"])
                       for g in focos])
        a2.plot([atr], [100 * inv], "o", color="#2ca02c" if not c.startswith("X")
                else "#d62728", ms=6)
    a1.plot([], [], "o", mfc="none", color="black", label="informação perfeita")
    a1.plot([], [], "s", color="#2ca02c", label="plano nominal")
    a1.plot([], [], "^", color="#d62728", label="melhor média no treino")
    a1.set_xlabel("vento no cenário de teste [m/s]")
    a1.set_ylabel("fogo evitado [%] (mediana por instância)")
    a1.set_title("(a) qualidade nos 14 cenários de teste")
    a1.legend(fontsize=7)
    a2.plot([], [], "o", color="#2ca02c", label="cenário sorteado")
    a2.plot([], [], "o", color="#d62728", label="canto (16 m/s, 30 min)")
    a2.set_xlabel("atraso de saída no cenário de teste [min]")
    a2.set_ylabel("instâncias com o plano inviável [%]")
    a2.set_title("(b) plano nominal, como foi feito")
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "incerteza.png", dpi=200, facecolor="white")
    plt.close(fig)


def incerteza():
    caminho = RL_DATA / "fase4_resumo.json"
    if not caminho.exists():
        print("fase4_resumo.json ausente: pulo a incerteza")
        return
    figura_incerteza()
    r = json.load(open(caminho, encoding="utf-8"))
    g = r["por_grupo"]
    nomes = {"bl/nominal": "BLNom", "bl/media": "BLMed", "bl/minimax": "BLMmx",
             "grasp/nominal": "GRNom", "grasp/media": "GRMed",
             "grasp/minimax": "GRMmx"}
    for k, tag in nomes.items():
        v = g[k]
        mac("nI%sEv" % tag, pct(v["evitado_medio"][0]))
        mac("nI%sPior" % tag, pct(v["evitado_pior"][0]))
        mac("nI%sInv" % tag, pct(v["inviavel"][0], 0))
        mac("nI%sEvDec" % tag, pct(v["evitado_dec"][0]))
        mac("nI%sInvDec" % tag, pct(v["inviavel_dec"][0], 0))
        mac("nI%sCaptura" % tag, pct(v["captura"][0], 0))
        mac("nI%sTroca" % tag, v["trocou_de_plano"])
    mac("nIWs", pct(g["bl/nominal"]["evitado_ws"][0]))
    mac("nIWsDec", pct(g["bl/nominal"]["ws_dec"][0]))
    mac("nINDec", g["bl/nominal"]["n_dec"][0], "g")
    mac("nINomNom", pct(g["bl/nominal"]["evitado_nominal_no_nominal"][0]))
    mac("nINomNomGR", pct(g["grasp/nominal"]["evitado_nominal_no_nominal"][0]))
    t = r["testes"]
    mac("nIPholmMin", min(v["p_holm"] for v in t.values()), ".2f")
    mac("nIPMin", min(v["p"] for v in t.values()), ".3f")
    inc = [x for x in le("fase4_incerteza.csv") if x["plano"].startswith("ws_")
           and x["tipo"] == "teste"]
    porf = defaultdict(int)
    for x in inc:
        porf[x["foco"]] += int(float(x["Z1_rep"]) < float(x["base_Z1"]) - TOL)
    mac("nIDecMin", min(porf.values())); mac("nIDecMax", max(porf.values()))
    figura_oat()
    borda()


def borda():
    """O recorte trunca o fogo (fase4_borda.csv)."""
    if not (RL_DATA / "fase4_borda.csv").exists():
        print("fase4_borda.csv ausente")
        return
    B = le("fase4_borda.csv")
    for d, tag in (("90.0", "Leste"), ("60.0", "Sessenta")):
        rs = [r for r in B if r["vento_de"] == d]
        tb = sorted(float(r["t_borda_min"]) for r in rs if r["t_borda_min"])
        tu = [float(r["t_ultima_min"]) for r in rs]
        mac("nBorda%sN" % tag, len(tb))
        mac("nBorda%sMed" % tag, st.median(tb), ".0f")
        mac("nBorda%sUltimaMed" % tag, st.median(tu), ".0f")
        mac("nBorda%sQueimamMed" % tag, st.median(int(r["queimam"]) for r in rs), "g")
        mac("nBorda%sNaBordaMed" % tag, st.median(int(r["queimam_borda"]) for r in rs), "g")
        # instâncias em que o fogo chega à borda na primeira hora
        mac("nBorda%sUmaHora" % tag, sum(1 for t in tb if t <= 60.0))
    mac("nCelulasRecorte", st.median(int(r["celulas"]) for r in B), "g")
    mac("nInstQuarentaTres", sum(1 for r in B if r["vento_de"] == "90.0"
                                 and r["queimam"] == "43"))


def figura_oat():
    """Sensibilidade um fator por vez (fase4_oat.csv): mediana por instância do
    fogo evitado (plano reparado) e fração de instâncias com o plano nominal
    inviável como foi feito."""
    caminho = RL_DATA / "fase4_oat.csv"
    if not caminho.exists():
        print("fase4_oat.csv ausente: pulo a sensibilidade")
        return
    L = le("fase4_oat.csv")
    nom = [x for x in L if x["fator"] == "nominal"]
    eixos = [("vento", "vento_ms", "vento [m/s]"),
             ("direcao", "vento_de", "direção de origem [graus]"),
             ("atraso", "atraso_min", "atraso de saída [min]")]
    estilo = {"ws_bl": ("o", "none", "black", "informação perfeita"),
              "grasp@N": ("^", None, "#8c564b", "GRASP calibrado, nominal"),
              "bl@N": ("s", None, "#2ca02c", "busca local, nominal")}

    def ev(x):
        b = float(x["base_Z1"])
        return (b - float(x["Z1_rep"])) / b
    fig, ax = plt.subplots(2, 3, figsize=(11, 5.2), sharey="row")
    for k, (fator, col, rot) in enumerate(eixos):
        rows = [x for x in L if x["fator"] == fator] + nom
        xs = sorted({float(x[col]) for x in rows})
        for plano, (mk, mfc, cor, leg) in estilo.items():
            ys = [100 * st.median(ev(x) for x in rows
                                  if x["plano"] == plano and float(x[col]) == v)
                  for v in xs]
            ax[0, k].plot(xs, ys, "-" + mk, color=cor, mfc=mfc or cor, ms=6,
                          label=leg, lw=1)
            if plano != "ws_bl":
                inv = [100 * np.mean([1 - int(x["viavel_bruto"]) for x in rows
                                      if x["plano"] == plano and float(x[col]) == v])
                       for v in xs]
                ax[1, k].plot(xs, inv, "-" + mk, color=cor, ms=6, lw=1, label=leg)
        nominal = {"vento": 12.0, "direcao": 90.0, "atraso": 0.0}[fator]
        for a in ax[:, k]:
            a.axvline(nominal, color="gray", ls=":", lw=0.8)
        ax[1, k].set_xlabel(rot)
    ax[0, 0].set_ylabel("fogo evitado [%]\n(mediana por instância)")
    ax[1, 0].set_ylabel("instâncias com o plano\nnominal inviável [%]")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "sensibilidade.png", dpi=200, facecolor="white")
    plt.close(fig)
    # números citados no texto: o pior de cada fator e o nominal
    for fator, col, _ in eixos:
        rows = [x for x in L if x["fator"] == fator]
        for plano, tag in (("bl@N", "BL"), ("ws_bl", "WS"), ("grasp@N", "GR")):
            vals = {}
            for v in sorted({float(x[col]) for x in rows}):
                sel = [x for x in rows if x["plano"] == plano and float(x[col]) == v]
                vals[v] = (st.median(ev(x) for x in sel),
                           np.mean([1 - int(x["viavel_bruto"]) for x in sel]))
            ftag = {"vento": "Vento", "direcao": "Dir", "atraso": "Atraso"}[fator]
            vmin = min(vals, key=lambda v: vals[v][0])
            mac("nO%s%sEvMin" % (ftag, tag), pct(vals[vmin][0]))
            mac("nO%s%sInvMax" % (ftag, tag), pct(max(i for _, i in vals.values()), 0))
    for plano, tag in (("bl@N", "BL"), ("ws_bl", "WS"), ("grasp@N", "GR")):
        mac("nONom%sEv" % tag, pct(st.median(ev(x) for x in nom if x["plano"] == plano)))
    # um valor por ponto: \nO<Fator><Valor><Plano>Ev e ...Inv (instâncias de 16)
    palavra = {8: "Oito", 10: "Dez", 14: "Catorze", 16: "Dezesseis", 20: "Vinte",
               30: "Trinta", 60: "Sessenta", 75: "Setentaecinco",
               85: "Oitentaecinco", 95: "Noventaecinco", 105: "Centoecinco",
               120: "Centoevinte"}
    for fator, col, _ in eixos:
        ftag = {"vento": "Vento", "direcao": "Dir", "atraso": "Atraso"}[fator]
        for x0 in {float(x[col]) for x in L if x["fator"] == fator}:
            sel = [x for x in L if x["fator"] == fator and float(x[col]) == x0]
            w = palavra[int(round(x0))]
            for plano, tag in (("bl@N", "BL"), ("ws_bl", "WS"), ("grasp@N", "GR")):
                s2 = [x for x in sel if x["plano"] == plano]
                mac("nO%s%s%sEv" % (ftag, w, tag), pct(st.median(ev(x) for x in s2)))
                mac("nO%s%s%sInv" % (ftag, w, tag),
                    sum(1 - int(x["viavel_bruto"]) for x in s2))


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    instancias()
    pa, prova = regime_a()
    pb = regime_b()
    calibracao()
    escada()
    figura_qt(pa, prova, pb)
    incerteza()
    with open(DEST / "numeros.tex", "w", encoding="utf-8", newline="\n") as f:
        f.write("% gerado por wildfire/experiments/fig_fase4.py; não editar\n")
        for k in sorted(MACROS):
            f.write("\\newcommand{\\%s}{%s}\n" % (k, MACROS[k]))
    print("%d macros -> %s" % (len(MACROS), DEST / "numeros.tex"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
