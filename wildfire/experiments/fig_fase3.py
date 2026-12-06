# -*- coding: utf-8 -*-
"""Fase 3 de GCC118: tabelas e a figura qualidade x tempo.

Le `data/rl_data/fase3.csv` (gerado por `run_fase3`) e produz:
    - as tabelas do relatorio, impressas;
    - `figures/artigo/fase3_qualidade_tempo.png`.

AS CONVENCOES, porque a mesma medida da tres numeros conforme a conta
    Unidade        a INSTANCIA. Metodo com varias sementes entra com a mediana
                   das sementes naquela instancia -- semente nao e replica.
    Agregacao      mediana por instancia, com faixa interquartil.
    Regime A       distancia ao otimo = (Z1 - Z1*) / Z1*, so onde o exato
                   terminou em `optimal`. Otimo SOBRE AS 16 POSICOES.
    Regime B       fogo evitado = (base - Z1) / base, contra o plano vazio.
    Comparacao     diferenca PAREADA por instancia; Wilcoxon com Holm.

A FIGURA
    Dois paineis, um por regime, porque as duas grandezas nao cabem no mesmo
    eixo: num se mede distancia a um otimo que existe, no outro nao ha otimo.
    Cor diz a FAMILIA (construtiva, meta-heuristica, exato); o nome do metodo
    vai escrito ao lado do ponto. Tres cores e o teto para um grafico de
    dispersao continuar legivel por quem nao distingue verde de vermelho.

SUBCONJUNTO DE METODOS (relatorio de GCC118, 22/11/2026)
    O enunciado pede uma construtiva, uma busca local e uma meta-heuristica.
    Tirar metodos muda numeros que dependem do CONJUNTO, nao do metodo: o
    melhor plano conhecido, o custo do recorte, a familia do Holm e quem e o
    melhor em cada instancia. Por isso:
    --metodos   filtra as LINHAS na leitura (o exato entra sempre). Filtrar na
                fonte, e nao em cada tabela, garante que "melhor conhecido" e o
                recorte saiam do mesmo conjunto que a tabela mostra.
    --comparar  familia dos testes pareados (Holm) e da contagem de instancias
                em que cada metodo e o melhor, sozinho ou empatado.
    Sem as opcoes, a saida e identica a de antes (conferido byte a byte).

USO
    python -m wildfire.experiments.fig_fase3
    python -m wildfire.experiments.fig_fase3 --csv data/rl_data/fase3_rapido.csv
    python -m wildfire.experiments.fig_fase3 --metodos gulosa,gulosa+bl,gulosa+bl200,grasp \
        --comparar gulosa,gulosa+bl200,grasp --fig figures/artigo/fase3_qualidade_tempo_gcc118.png
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from wildfire.paths import FIGURES_DIR, RL_DATA

ENTRADA = RL_DATA / "fase3.csv"
# a busca local com 200 sorteios vem de `fase3_extras`, no mesmo esquema
ENTRADA_BL = RL_DATA / "fase3_bl200.csv"
# viabilidade e reparo do plano do exato, de `fase3_exato_reparo`
ENTRADA_REP = RL_DATA / "fase3_exato_reparo.csv"
LIMITE_EXATO = 60
SAIDA_FIG = FIGURES_DIR / "artigo" / "fase3_qualidade_tempo.png"

ORDEM = ["gulosa", "gulosa+bl", "gulosa+bl200", "grasp", "alns", "feixe",
         "exato"]
SEM_ORCAMENTO = ("gulosa", "gulosa+bl", "gulosa+bl200")   # param sozinhas
ROTULO = {"gulosa": "gulosa", "gulosa+bl": "gulosa + b. local (12)",
          "gulosa+bl200": "gulosa + b. local (200)",
          "grasp": "GRASP", "alns": "ALNS", "feixe": "busca em feixe",
          "exato": "exato (SCIP)"}
FAMILIA = {"gulosa": "construtiva", "gulosa+bl": "construtiva",
           "gulosa+bl200": "construtiva",
           "grasp": "meta", "alns": "meta", "feixe": "meta", "exato": "exato"}
# paleta validada (dataviz/validate_palette.js, modo claro, todos os pares)
COR = {"construtiva": "#2a78d6", "exato": "#eb6834", "meta": "#1baf7a"}
MARCA = {"gulosa": "o", "gulosa+bl": "s", "gulosa+bl200": "P", "grasp": "^",
         "alns": "D",
         "feixe": "v", "exato": "*"}
TINTA, TINTA2, GRADE = "#0b0b0b", "#52514e", "#e4e3df"


def le(caminho):
    L = list(csv.DictReader(open(caminho, encoding="utf-8")))
    for x in L:
        for k in ("Z1", "base_Z1", "tempo_s"):
            x[k] = float(x[k]) if x[k] not in ("", None) else float("nan")
        x["orc"] = float(x["orcamento_s"]) if x["orcamento_s"] else None
    return L


def por_instancia(L, regime, metodo, orc=None, campo="Z1"):
    """{foco: mediana das sementes} para um metodo num regime."""
    d = defaultdict(list)
    for x in L:
        if x["regime"] != regime or x["metodo"] != metodo:
            continue
        if orc is not None and x["orc"] != orc:
            continue
        d[x["foco"]].append(x[campo])
    return {g: st.median(v) for g, v in d.items()}


def med_iqr(v):
    v = np.asarray(list(v), dtype=float)
    return (float(np.median(v)), float(np.percentile(v, 25)),
            float(np.percentile(v, 75)))


def holm(ps):
    ordem = sorted(range(len(ps)), key=lambda i: ps[i])
    aj, teto = [0.0] * len(ps), 0.0
    for r, i in enumerate(ordem):
        teto = max(teto, min(1.0, (len(ps) - r) * ps[i]))
        aj[i] = teto
    return aj


def regime_a(L):
    """Regime A, com a leitura correta do exato.

    O valor do solver e LIMITE INFERIOR (o modelo relaxa a seguranca da
    primeira perna e deixa folga no instante do fogo -- ver
    `fase3_exato_reparo`). O PLANO do exato e o que o solver devolve, se o
    avaliador o aceita, ou esse plano reparado pelo decodificador.
    "Otimo provado" exige limite e plano viavel com o mesmo valor.
    """
    print("\n=== REGIME A: todos os metodos sobre as mesmas 16 posicoes ===")
    ex = [x for x in L if x["regime"] == "A" and x["metodo"] == "exato"]
    lim = {x["foco"]: float(x["dual_bound"]) for x in ex
           if x["status"] == "optimal"}
    base = {x["foco"]: x["base_Z1"] for x in ex}
    rep = {r["foco"]: r for r in csv.DictReader(
        open(ENTRADA_REP, encoding="utf-8"))}
    plano = {g: (float(rep[g]["Z1_bruto"]) if rep[g]["viavel_bruto"] == "1"
                 else float(rep[g]["Z1_reparado"])) for g in lim}
    n_viavel = sum(1 for g in lim if rep[g]["viavel_bruto"] == "1")
    heur = [x for x in L if x["regime"] == "A" and x["metodo"] != "exato"]
    melhor = {g: min([plano[g]] + [x["Z1"] for x in heur if x["foco"] == g])
              for g in lim}
    provado = [g for g in lim if abs(melhor[g] - lim[g]) < 1e-9]
    t_ex = st.median(x["tempo_s"] for x in ex)
    print("exato: status optimal em %d de %d; tempo mediano %.2f s; variaveis "
          "(mediana) %s, restricoes %s"
          % (len(lim), len(ex), t_ex,
             st.median(int(x["n_vars"]) for x in ex if x["n_vars"]),
             st.median(int(x["n_cons"]) for x in ex if x["n_cons"])))
    print("plano do solver VIAVEL pelo avaliador: %d de %d" % (n_viavel, len(lim)))
    print("otimo provado (limite = melhor plano viavel conhecido): %d de %d; "
          "em aberto: %s" % (len(provado), len(lim),
                             [(g, lim[g], melhor[g]) for g in lim
                              if g not in provado]))
    ev = lambda d: [100 * (base[g] - d[g]) / base[g] for g in lim]
    print("fogo evitado, mediana: pelo LIMITE %.2f%% | pelo melhor plano "
          "viavel sobre 16 %.2f%% | pelo plano do exato %.2f%%"
          % (st.median(ev(lim)), st.median(ev(melhor)), st.median(ev(plano))))

    orcs = sorted({x["orc"] for x in L if x["regime"] == "A"
                   and x["metodo"] in ("grasp", "alns", "feixe")})
    pontos = []
    print("\n%-24s %6s | %8s %8s | %9s %15s %7s | %8s"
          % ("metodo", "orc[s]", "=limite", "=melhor", "dist. med", "IQR",
             "pior", "tempo[s]"))

    def linha(rot, o, z, tm):
        dist = [100 * (z[g] - lim[g]) / lim[g] for g in lim]
        md, q1, q3 = med_iqr(dist)
        n_lim = sum(1 for g in lim if abs(z[g] - lim[g]) < 1e-9)
        n_mel = sum(1 for g in lim if abs(z[g] - melhor[g]) < 1e-9)
        print("%-24s %6s | %5d/%-2d %5d/%-2d | %8.2f%% %6.2f-%6.2f%% %6.2f%% | %8.2f"
              % (rot, "-" if o is None else "%g" % o, n_lim, len(lim), n_mel,
                 len(lim), md, q1, q3, max(dist), tm))
        return n_lim

    n = linha("exato: plano viavel", LIMITE_EXATO, plano, t_ex)
    pontos.append(("exato", None, t_ex, n))
    for m in ORDEM[:-1]:
        for o in ([None] if m in SEM_ORCAMENTO else orcs):
            z = por_instancia(L, "A", m, o)
            if not z:                       # metodo fora de --metodos
                continue
            t = por_instancia(L, "A", m, o, "tempo_s")
            n = linha(ROTULO[m], o, z, st.median(t[g] for g in lim))
            pontos.append((m, o, st.median(t[g] for g in lim), n))

    # o que o recorte custa, nas instancias comuns (conjuntos DIFERENTES)
    Bz = defaultdict(list)
    for x in L:
        if x["regime"] == "B" and x["foco"] in lim:
            Bz[x["foco"]].append(x["Z1"])
    if Bz:
        todas = {g: min(Bz[g]) for g in lim}
        d = np.array(ev(todas)) - np.array(ev(melhor))
        print("\ncusto do recorte nas %d comuns: melhor viavel sobre 16, "
              "mediana %.2f%% | melhor conhecido com todas, mediana %.2f%% | "
              "diferenca pareada mediana %+.2f p.p. (maior em %d, igual em %d, "
              "menor em %d)"
              % (len(lim), st.median(ev(melhor)), st.median(ev(todas)),
                 float(np.median(d)), int((d > 1e-9).sum()),
                 int((abs(d) <= 1e-9).sum()), int((d < -1e-9).sum())))
    return pontos, len(provado)


def regime_b(L, orc_principal, comparar=None):
    print("\n=== REGIME B: porte real, todas as candidatas ===")
    base = {x["foco"]: x["base_Z1"] for x in L if x["regime"] == "B"}
    ncand = [int(x["n_cand"]) for x in L if x["regime"] == "B"
             and x["metodo"] == "gulosa"]
    print("instancias: %d | candidatas: mediana %d (de %d a %d)"
          % (len(base), st.median(ncand), min(ncand), max(ncand)))
    orcs = sorted({x["orc"] for x in L if x["regime"] == "B"
                   and x["metodo"] in ("grasp", "alns", "feixe")})
    evit, pontos = {}, []
    print("\n%-22s %6s | %9s %15s | %9s"
          % ("metodo", "orc[s]", "evit. med", "IQR", "tempo[s]"))
    for m in ORDEM[:-1]:
        for o in ([None] if m in SEM_ORCAMENTO else orcs):
            z = por_instancia(L, "B", m, o)
            if not z:                       # metodo fora de --metodos
                continue
            t = por_instancia(L, "B", m, o, "tempo_s")
            e = {g: 100 * (base[g] - z[g]) / base[g] for g in z}
            md, q1, q3 = med_iqr(e.values())
            tm = st.median(t.values())
            print("%-22s %6s | %8.2f%% %6.2f-%6.2f%% | %9.2f"
                  % (ROTULO[m], "-" if o is None else "%g" % o, md, q1, q3, tm))
            pontos.append((m, o, tm, md))
            if o is None or o == orc_principal:
                evit[m] = e

    from scipy.stats import wilcoxon
    familia = [m for m in ORDEM[:-1] if m in evit
               and (comparar is None or m in comparar)]
    if comparar is not None:
        # quem e o melhor em cada instancia: maior fogo evitado (mediana das
        # sementes), sozinho ou empatado, so entre os metodos da familia
        focos = sorted(set.intersection(*(set(evit[m]) for m in familia)))
        melhor = {g: max(evit[m][g] for m in familia) for g in focos}
        e_melhor = {m: sum(1 for g in focos if abs(evit[m][g] - melhor[g]) < 1e-9)
                    for m in familia}
        todos = sum(1 for g in focos
                    if all(abs(evit[m][g] - melhor[g]) < 1e-9 for m in familia))
        print("\nmelhor por instancia entre %s (%d instancias): %s | todos "
              "empatam em %d"
              % ([ROTULO[m] for m in familia], len(focos),
                 ", ".join("%s %d" % (ROTULO[m], e_melhor[m]) for m in familia),
                 todos))
    pares = list(combinations(familia, 2))
    linhas, ps = [], []
    for a, b in pares:
        comuns = sorted(set(evit[a]) & set(evit[b]))
        d = np.array([evit[a][g] - evit[b][g] for g in comuns])
        if np.all(d == 0):
            p = 1.0
        else:
            p = float(wilcoxon(d).pvalue)
        ps.append(p)
        linhas.append((a, b, float(np.median(d)), int((d > 0).sum()),
                       int((d == 0).sum()), int((d < 0).sum()), len(d)))
    aj = holm(ps)
    print("\ncomparacao pareada no orcamento de %g s (diferenca = A - B, em "
          "pontos percentuais de fogo evitado)" % orc_principal)
    print("%-22s %-22s | %9s | %5s %5s %5s | %7s %7s"
          % ("A", "B", "med.dif", "A>B", "=", "A<B", "p", "Holm"))
    for (a, b, md, gt, eq, lt, n), p, h in zip(linhas, ps, aj):
        print("%-22s %-22s | %+8.2f  | %5d %5d %5d | %7.4f %7.4f"
              % (ROTULO[a], ROTULO[b], md, gt, eq, lt, p, h))
    return pontos


def figura(pa, pb, saida, n_prov):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TINTA2,
                         "axes.labelcolor": TINTA, "xtick.color": TINTA2,
                         "ytick.color": TINTA2, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, eixos = plt.subplots(1, 2, figsize=(10.6, 4.3), facecolor="white")
    paineis = [
        (eixos[0], pa, "As mesmas 16 posições para todos",
         "instâncias em que o plano do método atinge\no limite inferior do exato (de 8)"),
        (eixos[1], pb, "Porte real: todas as posições candidatas",
         "fogo evitado [%]\n(mediana por instância; maior é melhor)"),
    ]
    for ax, pontos, titulo, ylab in paineis:
        ax.set_facecolor("#fcfcfb")
        ax.grid(True, color=GRADE, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for m in ORDEM:
            P = sorted([p for p in pontos if p[0] == m], key=lambda p: p[2])
            if not P:
                continue
            cor = COR[FAMILIA[m]]
            xs, ys = [p[2] for p in P], [p[3] for p in P]
            if len(P) > 1:                      # o mesmo metodo, mais orcamento
                ax.plot(xs, ys, color=cor, linewidth=1.2, zorder=2, alpha=0.7)
            ax.scatter(xs, ys, s=150 if m == "exato" else 62, marker=MARCA[m],
                       color=cor, edgecolor="white", linewidth=1.3, zorder=3)
            # Sem rotulo colado ao ponto: com seis metodos eles colidem
            # (gulosa sobre gulosa+bl, ALNS sobre GRASP). A identidade vai
            # para a legenda, pelo FORMATO do marcador.
        ax.set_xscale("log")
        ax.set_xlabel("tempo de execução [s], escala logarítmica")
        ax.set_ylabel(ylab)
        ax.set_title(titulo, fontsize=9.5, color=TINTA, loc="left")
        if ax is eixos[0]:                      # contagem: marcas inteiras
            ax.set_ylim(3.5, 8.6)
            ax.set_yticks(range(4, 9))
            # teto conhecido: o limite so foi atingido por plano viavel em
            # `n_prov` instancias; acima disso nao se sabe se e possivel
            ax.axhline(n_prov, color=TINTA2, linewidth=1.0, linestyle=(0, (4, 3)),
                       zorder=1)
            ax.text(0.99, n_prov + 0.08,
                    "limite atingido por algum plano viável: %d de 8" % n_prov,
                    transform=ax.get_yaxis_transform(), ha="right",
                    va="bottom", fontsize=8, color=TINTA2)
        else:
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.14 * (hi - lo))
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0 * 0.7, x1 * 1.5)
        dentro = lambda ts: [t for t in ts if x0 * 0.7 <= t <= x1 * 1.5]
        marcas = dentro((0.1, 0.3, 1, 3, 10, 30, 60))
        if len(marcas) < 3:                     # faixa estreita: marcas finas
            marcas = dentro((0.1, 0.2, 0.5, 1, 2, 3, 5, 10, 20, 30, 60))
        ax.set_xticks(marcas)
        ax.set_xticks([], minor=True)
        ax.set_xticklabels([("%g" % t).replace(".", ",") for t in marcas])

    # um item por metodo PRESENTE: formato = metodo, cor = familia
    presentes = [m for m in ORDEM if any(p[0] == m for p in pa + pb)]
    legenda = [Line2D([], [], marker=MARCA[m], linestyle="",
                      color=COR[FAMILIA[m]], markeredgecolor="white",
                      markersize=11 if m == "exato" else 8, label=ROTULO[m])
               for m in presentes]
    fig.legend(handles=legenda, loc="lower center", ncol=len(presentes), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.035), columnspacing=1.0,
               handletextpad=0.3)
    fig.text(0.5, 0.005,
             "azul: construtiva e busca local   ·   verde: meta-heurística "
             "(a linha liga o mesmo método com mais orçamento)   ·   "
             "laranja: exato", ha="center", fontsize=8, color=TINTA2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    saida.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(saida, dpi=200, facecolor="white")
    print("\n-> %s" % saida)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ENTRADA))
    ap.add_argument("--fig", default=str(SAIDA_FIG))
    ap.add_argument("--metodos", default=None,
                    help="lista separada por virgula; o exato entra sempre")
    ap.add_argument("--comparar", default=None,
                    help="familia dos testes pareados e do 'melhor por instancia'")
    a = ap.parse_args()
    L = le(a.csv)
    if Path(a.csv) == ENTRADA and ENTRADA_BL.exists():
        L += le(ENTRADA_BL)
    if a.metodos:
        manter = set(a.metodos.split(",")) | {"exato"}
        desconhecidos = manter - set(ORDEM)
        if desconhecidos:
            raise SystemExit("metodo desconhecido: %s" % sorted(desconhecidos))
        L = [x for x in L if x["metodo"] in manter]
        print("metodos mantidos: %s" % sorted(manter))
    comparar = set(a.comparar.split(",")) if a.comparar else None
    if comparar and a.metodos and not comparar <= manter:
        raise SystemExit("--comparar fora de --metodos: %s" % sorted(comparar - manter))
    ids = sorted({x["run_id"] for x in L})
    print("arquivo: %s | execucao: %s | commit: %s | linhas: %d"
          % (Path(a.csv).name, ",".join(ids),
             ",".join(sorted({x["commit"] for x in L})), len(L)))
    pa, n_prov = regime_a(L)
    orcs_b = sorted({x["orc"] for x in L if x["regime"] == "B" and x["orc"]})
    pb = regime_b(L, orcs_b[-1], comparar)
    figura(pa, pb, Path(a.fig), n_prov)
    return 0


if __name__ == "__main__":
    sys.exit(main())
