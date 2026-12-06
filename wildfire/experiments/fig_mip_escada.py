#!/usr/bin/env python3
"""
fig_mip_escada.py — até onde o modelo EXATO chega, em três painéis.

O ENTREGÁVEL QUE ELE ATENDE
    Fase 2 do GCC118 pede "formulação exata + testes em solver: tempo, gap, nº
    de variáveis/restrições". As três grandezas vivem em escalas muito
    diferentes e contra o mesmo eixo — o número de posições de ataque
    disponíveis ao modelo —, de modo que uma tabela as esconde e três painéis
    alinhados as expõem de uma vez.

A MENSAGEM
    O modelo cresce de forma aproximadamente quadrática no número de posições
    (as variáveis de rota são w^{ru}_{pq}, uma por par), e o tempo de prova
    estoura muito antes de o porte ficar grande em termos absolutos. O degrau
    em que o gap deixa de fechar é o resultado da campanha.

POR QUE O EIXO É O NÚMERO DE POSIÇÕES, E NÃO O "TAMANHO DA INSTÂNCIA"
    A instância geográfica é a mesma em todos os degraus: mesmo foco, mesma
    rede de fogo, mesma frota, mesmo horizonte. O que varia é QUANTAS posições
    de ataque o modelo pode usar. Isolar esse fator é o que torna a curva
    interpretável — crescer o recorte geográfico mudaria rede de fogo, malha
    viária e postos ao mesmo tempo.

LEITURA HONESTA DO "ÓTIMO"
    Gap zero aqui significa ótimo SOBRE AS POSIÇÕES DADAS, não ótimo do
    problema. A seleção das posições é declarada em
    `construct.candidatas_por_ganho`, com os seus limites.

CONVENÇÃO DOS NÚMEROS
    Mediana por instância, faixa interquartil sombreada. As instâncias variam
    em quase uma ordem de grandeza no peso-base, e a média seria dominada pelas
    maiores.

PALETA
    Okabe-Ito. Cada série leva marcador de forma distinta, que é a codificação
    secundária exigida quando a separação de cor sob daltonismo é apertada.

Uso:
    python -m wildfire.experiments.fig_mip_escada
"""
from __future__ import annotations

import argparse
import collections
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wildfire.paths import FIGURES_DIR, RL_DATA

TINTA, FRACA, GRADE = "#1a1a1a", "#6b6b6b", "#e4e4e4"
AZUL, LARANJA, VERDE, ROXO = "#0072B2", "#D55E00", "#009E73", "#CC79A7"


def carrega(csv_path: Path):
    """CSV → {max_pos: {grandeza: [valores por instância]}}.

    Linhas sem solução (erro de licença, memória) entram apenas no tempo, que
    foi gasto de qualquer forma; gap e porte ficam de fora porque não existem.
    """
    R = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    por = collections.defaultdict(lambda: collections.defaultdict(list))
    fechou = collections.defaultdict(list)
    for r in R:
        k = int(r["max_pos"])
        por[k]["tempo"].append(float(r["tempo_s"]))
        for col, nome in (("n_vars", "vars"), ("n_cons", "cons")):
            if r[col] not in ("", "None", None):
                por[k][nome].append(float(r[col]))
        if r["gap"] not in ("", "None", None):
            g = float(r["gap"])
            por[k]["gap"].append(100.0 * g)
            fechou[k].append(1 if g <= 1e-6 else 0)
        else:
            fechou[k].append(0)
    return por, fechou, R


def _faixa(ax, ks, por, nome, cor, marca, rotulo):
    """Mediana com faixa interquartil — a convenção do projeto."""
    med, p25, p75, xs = [], [], [], []
    for k in ks:
        v = por[k].get(nome, [])
        if not v:
            continue
        xs.append(k)
        med.append(float(np.median(v)))
        p25.append(float(np.percentile(v, 25)))
        p75.append(float(np.percentile(v, 75)))
    if not xs:
        return
    ax.fill_between(xs, p25, p75, color=cor, alpha=0.16, linewidth=0)
    ax.plot(xs, med, color=cor, marker=marca, markersize=5.5, linewidth=1.9,
            label=rotulo, zorder=3)


def desenha(csv_path: Path, out: Path, limite: float) -> None:
    por, fechou, R = carrega(csv_path)
    ks = sorted(por)
    n_inst = len({r["foco"] for r in R})

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))
    for ax in axes:
        ax.grid(True, color=GRADE, linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
        ax.set_xlabel("posições de ataque disponíveis ao modelo")
        ax.set_xticks(ks)

    # ── A. porte do modelo ────────────────────────────────────────────────
    a = axes[0]
    _faixa(a, ks, por, "cons", LARANJA, "s", "restrições")
    _faixa(a, ks, por, "vars", AZUL, "o", "variáveis")
    a.set_yscale("log")
    a.set_ylabel("elementos do modelo")
    a.set_title("A. porte do modelo", loc="left", fontsize=11, color=TINTA)
    a.legend(frameon=False, fontsize=9, loc="lower right")

    # ── B. tempo de resolução ─────────────────────────────────────────────
    b = axes[1]
    _faixa(b, ks, por, "tempo", VERDE, "^", "tempo de parede")
    b.axhline(limite, color=FRACA, linestyle="--", linewidth=1.1, zorder=2)
    b.text(ks[-1], limite * 0.88, f"limite de {limite:.0f} s", fontsize=8.5,
           color=FRACA, va="top", ha="right")
    b.set_yscale("log")
    b.set_ylim(top=limite * 2.2)
    b.set_ylabel("segundos")
    b.set_title("B. tempo até a prova", loc="left", fontsize=11, color=TINTA)

    # ── C. em quantas ainda se PROVA o ótimo ──────────────────────────────
    # A grandeza principal aqui não é o gap: ele fica em zero em quase todo
    # degrau, porque quando o solver fecha, fecha exato. O que degrada é a
    # FRAÇÃO de instâncias em que ele ainda fecha dentro do orçamento. Pôr o
    # gap no eixo principal deixava o painel com uma linha achatada em zero e
    # uma faixa interquartil que tomava a escala inteira sem informar.
    c = axes[2]
    frac = [100.0 * sum(fechou[k]) / len(fechou[k]) for k in ks]
    c.plot(ks, frac, color=ROXO, marker="D", markersize=5.5, linewidth=1.9,
           zorder=3, label="otimalidade provada")
    c.fill_between(ks, 0, frac, color=ROXO, alpha=0.12, linewidth=0)
    c.set_ylim(-4, 104)
    c.set_ylabel("instâncias com otimalidade provada [%]")
    c.set_title("C. onde a prova se perde", loc="left", fontsize=11,
                color=TINTA)
    n_inst_c = len(fechou[ks[0]])
    for k, f in zip(ks, frac):
        if f < 99.9:
            c.annotate(f"{sum(fechou[k])}/{n_inst_c}", (k, f),
                       textcoords="offset points", xytext=(0, -14),
                       ha="center", fontsize=8.5, color=ROXO)

    # o gap vai junto, em segundo plano: é o que o enunciado pede reportar
    c2 = c.twinx()
    gp75 = [float(np.percentile(por[k]["gap"], 75)) if por[k].get("gap")
            else np.nan for k in ks]
    c2.plot(ks, gp75, color=FRACA, linewidth=1.3, linestyle=":", zorder=2)
    c2.set_ylim(bottom=-0.2)
    c2.set_ylabel("gap no percentil 75 [%]", color=FRACA, fontsize=9)
    c2.tick_params(axis="y", colors=FRACA, labelsize=8.5)
    for lado in ("top", "left"):
        c2.spines[lado].set_visible(False)

    fig.suptitle(
        f"MIP de ataque estendido, SCIP, {n_inst} instâncias · A e B: mediana "
        f"por instância com faixa interquartil; C: fração das instâncias · "
        f"gap 0 = ótimo SOBRE AS POSIÇÕES DADAS",
        fontsize=9.5, color=FRACA, y=1.04)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"-> {out}")

    # resumo em texto, para o relatório não depender de ler o gráfico
    print(f"\n{'pos':>5} {'vars':>8} {'cons':>8} {'tempo_s':>9} "
          f"{'gap_%':>8} {'prova':>8}")
    for k in ks:
        v = por[k]
        def md(n):
            return float(np.median(v[n])) if v.get(n) else float("nan")
        print(f"{k:>5} {md('vars'):>8.0f} {md('cons'):>8.0f} "
              f"{md('tempo'):>9.2f} {md('gap'):>8.2f} "
              f"{100*sum(fechou[k])/len(fechou[k]):>7.0f}%")

    # Monotonicidade: o conjunto viável CRESCE com max_pos, logo o melhor valor
    # conhecido não pode piorar. Piora observada é orçamento esgotado, não
    # propriedade do problema — e é o sintoma mais honesto da intratabilidade.
    viol = []
    por_foco = collections.defaultdict(dict)
    for r in R:
        if r["Z1"] not in ("", "None", None):
            por_foco[r["foco"]][int(r["max_pos"])] = float(r["Z1"])
    for foco, z in por_foco.items():
        passos = sorted(z)
        for x, y in zip(passos, passos[1:]):
            if z[y] > z[x] + 1e-9:
                viol.append((foco, x, y, z[x], z[y]))
    print(f"\nviolações de monotonia (Z1 piora ao ganhar posições): "
          f"{len(viol)} em {sum(len(z) - 1 for z in por_foco.values())} passos")
    for foco, x, y, zx, zy in viol:
        # sem seta Unicode: o console do Windows usa cp1252 e quebraria aqui
        print(f"  foco {foco}: de {x} para {y} posicoes, "
              f"Z1 de {zx:.0f} para {zy:.0f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", type=Path, default=RL_DATA / "mip_escada.csv")
    ap.add_argument("--out", type=Path,
                    default=FIGURES_DIR / "artigo" / "mip_escada.png")
    ap.add_argument("--limite", type=float, default=60.0)
    a = ap.parse_args()
    desenha(a.csv, a.out, a.limite)


if __name__ == "__main__":
    main()
