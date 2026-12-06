# -*- coding: utf-8 -*-
"""Fase 4 de GCC118: escolhe o plano olhando o treino e mede no teste.

O PROBLEMA
    `fase4_incerteza` avalia todo plano candidato em todo cenário. Falta
    decidir, para cada instância e método, QUAL plano a central mandaria, e
    medir esse plano só nos cenários de teste, que a escolha não viu.
AS REGRAS DE ESCOLHA (candidatos: o plano do nominal e os 6 do treino)
    nominal   o plano feito para o cenário previsto (o das Fases 2 e 3)
    media     o de maior fogo evitado médio nos cenários de treino
    minimax   o de menor arrependimento máximo nos cenários de treino
    Empate fica com o nominal, e depois com a ordem dos candidatos.
AS MEDIDAS, só nos cenários de teste
    fogo evitado   (Z1 sem despacho - Z1 do plano reparado) / Z1 sem despacho
    arrependimento Z1 reparado - melhor Z1 conhecido no cenário (o melhor
                   entre a busca local com informação perfeita e todos os
                   candidatos avaliados ali), em fração do Z1 sem despacho
    pior caso      menor fogo evitado entre os cenários de teste
    inviável       fração dos cenários de teste em que o plano, como foi
                   feito, mandaria a guarnição por caminho inseguro ou tarde
    Por instância: média sobre os cenários de teste. Entre instâncias:
    mediana por instância. Comparações pareadas por instância, Wilcoxon com
    correção de Holm na família de comparações.
O QUE NÃO É
    16 instâncias e 14 cenários de teste. Não estima a distribuição real do
    vento: a faixa de sorteio é uma escolha do desenho.

USO
    python -m wildfire.experiments.fase4_analise
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon

from wildfire.paths import RL_DATA

ENTRADA = RL_DATA / "fase4_incerteza.csv"
SAIDA = RL_DATA / "fase4_resumo.csv"
SAIDA_JSON = RL_DATA / "fase4_resumo.json"
REGRAS = ("nominal", "media", "minimax")
METODOS = ("bl", "grasp")


def _holm(ps: dict) -> dict:
    ordem = sorted(ps, key=lambda k: ps[k])
    m, out, ac = len(ordem), {}, 0.0
    for r, k in enumerate(ordem):
        ac = max(ac, min(1.0, (m - r) * ps[k]))
        out[k] = ac
    return out


def carrega(caminho=ENTRADA):
    por = defaultdict(dict)      # foco -> {(plano, cen): linha}
    cens: dict[str, str] = {}
    with open(caminho, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["plano"] == "FIM":
                continue
            por[int(r["foco"])][(r["plano"], r["cen"])] = r
            cens[r["cen"]] = r["tipo"]
    return por, cens


def _evitado(r) -> float:
    b = float(r["base_Z1"])
    return (b - float(r["Z1_rep"])) / b if b > 0 else 0.0


def analisa(caminho=ENTRADA):
    por, cens = carrega(caminho)
    treino = sorted(c for c, t in cens.items() if t == "treino")
    teste = sorted(c for c, t in cens.items() if t == "teste")
    linhas = []
    for foco, d in sorted(por.items()):
        planos = sorted({p for (p, _) in d if not p.startswith("ws_")})
        # melhor Z1 conhecido em cada cenário: todos os candidatos e o ws
        melhor = {}
        for c in treino + teste:
            zs = [float(r["Z1_rep"]) for (p, cc), r in d.items() if cc == c]
            melhor[c] = min(zs)
        base = {c: float(d[(planos[0], c)]["base_Z1"]) for c in treino + teste}
        for m in METODOS:
            cand = ["%s@N" % m] + sorted(p for p in planos
                                         if p.startswith(m + "@T"))
            ev_tr = {p: np.mean([_evitado(d[(p, c)]) for c in treino])
                     for p in cand}
            arr_tr = {p: max((float(d[(p, c)]["Z1_rep"]) - melhor[c]) / base[c]
                             for c in treino) for p in cand}
            escolha = {
                "nominal": cand[0],
                "media": max(cand, key=lambda p: (round(ev_tr[p], 12),
                                                  p == cand[0])),
                "minimax": min(cand, key=lambda p: (round(arr_tr[p], 12),
                                                    p != cand[0])),
            }
            # cenários de teste COM decisão nesta instância: a busca local com
            # informação perfeita evita algum fogo. Recorte declarado (ver o
            # docstring de `fase4_oat`): sem ele, metade dos cenários empata em
            # zero e as regras não se distinguem por construção.
            dec = [c for c in teste
                   if float(d[("ws_bl@%s" % c, c)]["Z1_rep"]) < base[c] - 1e-9]
            for regra, p in escolha.items():
                ev = [_evitado(d[(p, c)]) for c in teste]
                arr = [(float(d[(p, c)]["Z1_rep"]) - melhor[c]) / base[c]
                       for c in teste]
                inv = [1 - int(d[(p, c)]["viavel_bruto"]) for c in teste]
                ws = [(base[c] - float(d[("ws_bl@%s" % c, c)]["Z1_rep"])) / base[c]
                      for c in teste]
                ganho_p = sum(base[c] - float(d[(p, c)]["Z1_rep"]) for c in dec)
                ganho_ws = sum(base[c] - float(d[("ws_bl@%s" % c, c)]["Z1_rep"])
                               for c in dec)
                linhas.append(dict(
                    n_dec=len(dec),
                    evitado_dec=float(np.mean([_evitado(d[(p, c)]) for c in dec]))
                    if dec else 0.0,
                    ws_dec=float(np.mean([ws[teste.index(c)] for c in dec]))
                    if dec else 0.0,
                    inviavel_dec=float(np.mean([inv[teste.index(c)] for c in dec]))
                    if dec else 0.0,
                    captura=ganho_p / ganho_ws if ganho_ws > 0 else 0.0,
                    foco=foco, metodo=m, regra=regra, plano=p,
                    evitado_medio=float(np.mean(ev)),
                    evitado_pior=float(np.min(ev)),
                    arrep_medio=float(np.mean(arr)),
                    arrep_pior=float(np.max(arr)),
                    inviavel=float(np.mean(inv)),
                    evitado_ws=float(np.mean(ws)),
                    evitado_nominal_no_nominal=_evitado(d[(cand[0], "N")]),
                    t_plano_s=float(d[(p, p.split("@")[1])]["t_plano_s"])))
    return linhas, treino, teste


def resume(linhas) -> dict:
    tab = defaultdict(list)
    for l in linhas:
        tab[(l["metodo"], l["regra"])].append(l)
    out = {"por_grupo": {}, "testes": {}}
    for (m, rg), ls in sorted(tab.items()):
        def med(k):
            v = [l[k] for l in ls]
            return [float(np.median(v)), float(np.percentile(v, 25)),
                    float(np.percentile(v, 75))]
        out["por_grupo"]["%s/%s" % (m, rg)] = {
            k: med(k) for k in ("evitado_medio", "evitado_pior", "arrep_medio",
                                "arrep_pior", "inviavel", "evitado_ws",
                                "evitado_nominal_no_nominal", "n_dec",
                                "evitado_dec", "ws_dec", "inviavel_dec",
                                "captura")}
        out["por_grupo"]["%s/%s" % (m, rg)]["n"] = len(ls)
        out["por_grupo"]["%s/%s" % (m, rg)]["trocou_de_plano"] = sum(
            1 for l in ls if not l["plano"].endswith("@N"))
    # família: regra x nominal em cada método, e bl x grasp em cada regra,
    # sobre o fogo evitado médio e o pior caso
    idx = {(l["foco"], l["metodo"], l["regra"]): l for l in linhas}
    focos = sorted({l["foco"] for l in linhas})
    pares = []
    for m in METODOS:
        for rg in ("media", "minimax"):
            pares.append(((m, rg), (m, "nominal")))
    for rg in REGRAS:
        pares.append((("grasp", rg), ("bl", rg)))
    ps, info = {}, {}
    for k in ("evitado_medio", "evitado_pior", "evitado_dec"):
        for a, b in pares:
            da = np.array([idx[(f, *a)][k] - idx[(f, *b)][k] for f in focos])
            nome = "%s: %s/%s - %s/%s" % (k, a[0], a[1], b[0], b[1])
            nz = da[np.abs(da) > 1e-12]
            p = 1.0 if len(nz) == 0 else float(wilcoxon(nz).pvalue)
            ps[nome] = p
            info[nome] = dict(mediana=float(np.median(da)), media=float(np.mean(da)),
                              melhor=int((da > 1e-12).sum()),
                              pior=int((da < -1e-12).sum()),
                              igual=int((np.abs(da) <= 1e-12).sum()), p=p)
    for nome, ph in _holm(ps).items():
        info[nome]["p_holm"] = ph
    out["testes"] = info
    return out


def main() -> int:
    linhas, treino, teste = analisa()
    with open(SAIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    r = resume(linhas)
    r["cenarios"] = dict(treino=treino, teste=teste)
    json.dump(r, open(SAIDA_JSON, "w", encoding="utf-8"), indent=1)
    for g, v in r["por_grupo"].items():
        print("%-16s evitado %.1f%% (pior %.1f%%) arrep %.1f%% (pior %.1f%%) "
              "inviavel %.0f%% ws %.1f%% troca %d/%d | com decisao (%g cen): "
              "evitado %.1f%% ws %.1f%% inviavel %.0f%% captura %.0f%%"
              % (g, 100 * v["evitado_medio"][0], 100 * v["evitado_pior"][0],
                 100 * v["arrep_medio"][0], 100 * v["arrep_pior"][0],
                 100 * v["inviavel"][0], 100 * v["evitado_ws"][0],
                 v["trocou_de_plano"], v["n"], v["n_dec"][0],
                 100 * v["evitado_dec"][0], 100 * v["ws_dec"][0],
                 100 * v["inviavel_dec"][0], 100 * v["captura"][0]))
    for k, v in r["testes"].items():
        print("%-48s med %+.4f  +%d -%d =%d  p=%.3f holm=%.3f"
              % (k, v["mediana"], v["melhor"], v["pior"], v["igual"], v["p"],
                 v["p_holm"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
