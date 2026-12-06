#!/usr/bin/env python3
"""
compare_visual.py — o MESMO incêndio, resolvido por cada método, lado a lado.

A média de uma campanha esconde o que interessa a quem decide: onde cada método
posiciona as guarnições, por onde as manda e o que isso salva. Este módulo pega
UM incidente e desenha um painel por método, com:

  • as células de fogo, coloridas por destino (queimada / salva / fora de risco);
  • as áreas protegidas (cidades, terras indígenas, unidades de conservação);
  • a malha viária do recorte, que é onde as posições de ataque vivem;
  • as posições atacadas, numeradas na ORDEM do ataque;
  • a rota de cada guarnição, traçada sobre as estradas que ela percorre;
  • o objetivo, a área queimada e o tempo de decisão no título.

Uso:
    python -m wildfire.experiments.compare_visual --budget 20 --seed 3
    python -m wildfire.experiments.compare_visual --metodos prh,beam --half 0.2
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

import wildfire.core.simulador_hexagonal as S
from wildfire.core import ea_model as EA
from wildfire.core.ea_model import (EA_DIRECT, EA_INDIRECT, Plan, evaluate,
                                    free_arrival, make_units)
from wildfire.databridge.dpr_benchmark import build_app_headless
from wildfire.databridge.dpr_instance import build_instance
from wildfire.heuristics import prh as PRH
from wildfire.heuristics.ea import alns, beam, grasp
from wildfire.heuristics.ea.construct import candidatas, greedy_regret
from wildfire.paths import FIGURES_DIR

KW = dict(water_capacity=False)
CORES_ROTA = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def _frota(inst, n_direct: int, g_r: int = 3):
    """A MESMA frota da campanha C1: 2 diretas + 1 indireta, t^fr = 180 min.

    CORRIGIDO EM 29/09/2026. A chamada anterior era `make_units(inst,
    n_direct=n)`, que cai nos PADRÕES de `make_units` — e o padrão do recurso
    direto é `BARRIER_DIRECT`: `t^fr = ∞` (barreira, não atraso) e preparo
    `n^r = 0`, além de ZERO unidades indiretas. A figura mostrava, portanto,
    outro modelo e outra frota que os números do artigo, e foi gerada em
    19/09, antes do raio derivado (26/09) e da segurança da primeira perna
    (27/09).
    """
    from dataclasses import replace
    return make_units(inst, n_direct=max(1, n_direct - 1), n_indirect=1,
                      direct=replace(EA_DIRECT, g_r=g_r),
                      indirect=replace(EA_INDIRECT, g_r=g_r))


# Nome exibido por idioma. As chaves de `_metodos` continuam as de sempre (o
# filtro --metodos as usa); o rotulo em ingles e o da Tabela de metodos.
NOME_EN = {"sem intervenção": "No dispatch", "PRH (referência)": "PRH (adapted)",
           "gulosa-regret": "Constructive", "GRASP": "GRASP", "ALNS": "ALNS",
           "feixe iterado": "Beam search"}
TXT = {
    "pt": dict(vazio="sem intervenção", peso="peso queimado", area="área",
               atq="ataques",
               sup="Mesmo incêndio, métodos diferentes — foco {g}, "
                   "|N^f|={nf}  |A^f|={af}  |N^r|={nr}  |C|={c}  ·  T={t} min  ·  "
                   "{k} guarnições"),
    "en": dict(vazio="sem intervenção", peso="burned weight", area="area",
               atq="attacks",
               sup="The same fire, different methods — ignition {g}, "
                   "|N^f|={nf}  |A^f|={af}  |N^r|={nr}  |C|={c}  ·  T={t} min  ·  "
                   "{k} crews"),
}


def _nome(chave: str, lang: str) -> str:
    if lang != "en":
        return chave
    if chave.startswith("MIP de [EA]"):
        return chave.replace("MIP de [EA]", "MIP of [EA]")
    return NOME_EN.get(chave, chave)


def _grasp_kw(config: str) -> dict:
    """Configuracao do GRASP na figura: a calibrada pelo SMAC3 (a mesma da
    Secao 7 do artigo, desde 29/11/2026) ou a escolhida a mao."""
    if config == "padrao":
        return {}
    import json
    from wildfire.paths import RL_DATA
    return json.load(open(RL_DATA / "smac" / "incumbente_grasp.json",
                          encoding="utf-8"))["incumbente"]


def _metodos(budget_s: float, mip_s: float = 0.0,
             grasp_config: str = "calibrado") -> dict:
    """Portfólio desenhado. `mip_s` > 0 acrescenta o MIP de [EA] com esse
    limite de tempo — ver no mapa onde o modelo exato posiciona as guarnições
    é o que mostra se ele falha por não achar a linha certa ou por não ter
    tempo de fechar a prova."""
    extra = {}
    if mip_s > 0:
        from wildfire.optimize.mip_ea import solve_ea_mip
        extra[f"MIP de [EA] ({mip_s:.0f}s)"] = lambda i, u, h: solve_ea_mip(
            i, u, h, max_pos=10 ** 6, time_limit=mip_s, **KW)["plan"]
    gkw = _grasp_kw(grasp_config)
    return {**extra,
        "PRH (referência)": lambda i, u, h: PRH.solve_prh(i, u, h, **KW)[0],
        "gulosa-regret":    lambda i, u, h: greedy_regret(i, u, h, **KW).plan,
        "GRASP":            lambda i, u, h: grasp.solve(i, u, h, budget_s, 1,
                                                        **gkw, **KW).plan,
        "ALNS":             lambda i, u, h: alns.solve(i, u, h, budget_s, 1,
                                                       **KW).plan,
        "feixe iterado":    lambda i, u, h: beam.solve(i, u, h, budget_s, 1,
                                                       **KW).plan,
    }


def _hexagonos(lons, lats, raio_graus: float) -> list:
    """Vértices dos hexágonos pointy-top centrados em cada célula."""
    ang = np.radians(np.arange(6) * 60 + 30)
    dx = raio_graus * np.cos(ang)
    dy = raio_graus * np.sin(ang)
    return [np.column_stack([lo + dx, la + dy]) for lo, la in zip(lons, lats)]


def _saida_da_borda(p0, p1, xlim, ylim):
    """Ponto em que o segmento p0->p1 deixa a moldura (p0 dentro, p1 fora).

    Serve para indicar a DIREÇÃO de um posto que está fora do enquadramento,
    sem esticar os eixos até ele — o que descompassava a escala dos painéis.
    """
    (x0, y0), (x1, y1) = p0, p1
    if xlim[0] <= x1 <= xlim[1] and ylim[0] <= y1 <= ylim[1]:
        return None
    ts = []
    if x1 != x0:
        for xb in xlim:
            t = (xb - x0) / (x1 - x0)
            if 0 < t <= 1 and ylim[0] <= y0 + t * (y1 - y0) <= ylim[1]:
                ts.append(t)
    if y1 != y0:
        for yb in ylim:
            t = (yb - y0) / (y1 - y0)
            if 0 < t <= 1 and xlim[0] <= x0 + t * (x1 - x0) <= xlim[1]:
                ts.append(t)
    if not ts:
        return None
    t = min(ts)
    return (x0 + t * (x1 - x0), y0 + t * (y1 - y0))


def _desenha(ax, inst, plan, res, titulo: str, horizon: float,
             raio_graus: float, extensao=None) -> None:
    lons = np.asarray(inst["lons"], float)
    lats = np.asarray(inst["lats"], float)
    b0 = free_arrival(inst)
    ameacadas = b0 <= horizon
    queimadas = np.zeros(len(lons), dtype=bool)
    queimadas[list(res.burned)] = True
    prot = np.asarray(inst.get("protected", np.zeros(len(lons))), dtype=bool)

    # células: queimada (vermelho), salva (verde), fora de risco (cinza claro)
    cores = np.where(queimadas, "#d9544d",
                     np.where(ameacadas, "#7ec27e", "#ececec"))
    ax.add_collection(PolyCollection(_hexagonos(lons, lats, raio_graus),
                                     facecolors=cores, edgecolors="white",
                                     linewidths=0.2, zorder=1))
    if prot.any():          # áreas protegidas: contorno grosso
        ax.add_collection(PolyCollection(
            _hexagonos(lons[prot], lats[prot], raio_graus),
            facecolors="none", edgecolors="#6a3d9a", linewidths=1.2, zorder=3))

    # malha viária do recorte
    if EA.has_res_net(inst):
        rl = np.asarray(inst["res_net"]["lons"], float)
        rt = np.asarray(inst["res_net"]["lats"], float)
        segs = [[(rl[p], rt[p]), (rl[q], rt[q])]
                for p, q, _ in inst["res_net"]["arcs"]]
        from matplotlib.collections import LineCollection
        ax.add_collection(LineCollection(segs, colors="#b0b0b0",
                                         linewidths=0.4, zorder=2))

    # focos
    ax.scatter(lons[inst["foci"]], lats[inst["foci"]], marker="*", s=160,
               c="#8b0000", edgecolors="white", linewidths=0.6, zorder=6,
               label="foco")

    # rotas e posições de ataque
    plons, plats = EA.position_coords(inst)
    for k, (u, seq) in enumerate(sorted(plan.routes.items())):
        cor = CORES_ROTA[k % len(CORES_ROTA)]
        unidade = next(x for x in plan.units if x.idx == u)
        sta = S.CIDADES[int(unidade.station_id)]
        alvo = (plons[seq[0].pos], plats[seq[0].pos])
        posto = (float(sta[4]), float(sta[3]))
        # posto → 1ª posição: o tempo é rodoviário, mas o traçado não está na
        # instância; desenha-se tracejado para não sugerir um caminho real.
        # Se o posto cai fora do enquadramento, marca-se apenas a DIREÇÃO na
        # borda — esticar os eixos até ele descompassaria a escala dos painéis.
        if extensao is None:
            ax.plot([posto[0], alvo[0]], [posto[1], alvo[1]], ls="--", lw=1.0,
                    color=cor, alpha=0.7, zorder=4)
            ax.scatter([posto[0]], [posto[1]], marker="s", s=45, c=cor,
                       edgecolors="black", linewidths=0.5, zorder=7)
        else:
            xlim, ylim = extensao
            borda = _saida_da_borda(alvo, posto, xlim, ylim)
            fim = borda or posto
            ax.plot([alvo[0], fim[0]], [alvo[1], fim[1]], ls="--", lw=1.0,
                    color=cor, alpha=0.7, zorder=4)
            marcador = "^" if borda is not None else "s"
            ax.scatter([fim[0]], [fim[1]], marker=marcador, s=55, c=cor,
                       edgecolors="black", linewidths=0.5, zorder=7,
                       clip_on=False)
        # pernas seguintes: caminho real sobre a malha
        for a, b in zip(seq, seq[1:]):
            caminho = EA.move_path(inst, a.pos, b.pos)
            ax.plot(plons[caminho], plats[caminho], lw=2.0, color=cor,
                    alpha=0.9, zorder=5)
        for ordem, atq in enumerate(seq, start=1):
            ax.scatter([plons[atq.pos]], [plats[atq.pos]], marker="o", s=110,
                       c=cor, edgecolors="black", linewidths=0.6, zorder=8)
            ax.annotate(str(ordem), (plons[atq.pos], plats[atq.pos]),
                        color="white", fontsize=7, ha="center", va="center",
                        zorder=9)

    ax.set_title(titulo, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    if extensao is None:
        ax.autoscale_view()
    else:                       # MESMO enquadramento em todos os painéis
        ax.set_xlim(*extensao[0])
        ax.set_ylim(*extensao[1])
    ax.set_aspect(1.0 / np.cos(np.radians(float(lats.mean()))))


def compara(half: float = 0.15, horizon: float = 360.0, budget_s: float = 20.0,
            seed: int = 3, n_direct: int = 3, metodos: list[str] | None = None,
            out: Path | None = None, resolucao: str = "Detalhada (~2 km)",
            min_cand: int = 20, min_base: float = 100.0,
            min_gap: float = 0.05, mip_s: float = 0.0,
            foco: int | None = None, lang: str = "pt",
            grasp_config: str = "calibrado") -> Path:
    T = TXT[lang]
    app = build_app_headless(resolucao, skip_wind=True, wind_ms=12.0,
                             wind_from_deg=90.0)
    comb = np.where(app._fuel_ids > 0)[0]
    rng = np.random.default_rng(seed)

    # Procura um incidente em que os métodos DISCORDEM. Pedir apenas um
    # incêndio grande não basta: medido, em 4 de 6 instâncias todos os métodos
    # chegam ao mesmo peso queimado e a figura não mostra nada. O filtro que
    # importa é a discordância — testa-se barato (gulosa contra um feixe curto)
    # e só se aceita a instância se houver folga entre elas.
    inst = units = None
    testadas = 0
    # `foco` fixo desliga o sorteio E o filtro de discordancia. O filtro
    # (min_gap) escolhe a instancia ENTRE AS QUE MAIS SEPARAM os metodos: num
    # artigo cuja conclusao e que eles quase nao diferem, isso e selecionar
    # contra a propria tese. Para a figura do artigo, fixa-se a instancia
    # MEDIANA da campanha, que e criterio de representatividade e nao de
    # efeito, e diz-se isso na legenda.
    for _ in range(1 if foco is not None else 60):
        g = int(foco) if foco is not None else int(comb[rng.integers(len(comb))])
        cx, cy = float(app._lons[g]), float(app._lats[g])
        cand_inst = build_instance(app, (cx-half, cy-half, cx+half, cy+half),
                                   [g], n_stations=8, ros_mult=2.0)
        c = candidatas(cand_inst, horizon)
        u = _frota(cand_inst, n_direct)
        base = evaluate(cand_inst, Plan(u, {}), horizon, **KW)
        # instancia FIXA nao passa por filtro de porte: quem a escolheu foi o
        # criterio declarado (a mediana da campanha), nao este modulo.
        if foco is None and (len(c) < min_cand or base.Z1 < min_base):
            continue
        testadas += 1
        if foco is not None or min_gap <= 0:
            inst, units, base_res, foco = cand_inst, u, base, g
            break
        z_gul = greedy_regret(cand_inst, u, horizon, **KW).Z1
        z_fx = beam.solve(cand_inst, u, horizon, 5.0, 1, **KW).Z1
        folga = (z_gul - z_fx) / max(z_gul, 1e-9)
        print(f"  candidata foco {g}: |C|={len(c)} base={base.Z1:.0f} "
              f"gulosa={z_gul:.0f} feixe={z_fx:.0f} folga={100*folga:.1f}%")
        if folga >= min_gap:
            inst, units, base_res, foco = cand_inst, u, base, g
            break
    if inst is None:
        raise RuntimeError(
            f"nenhum incidente discriminante em {testadas} testadas "
            f"(folga mínima {100*min_gap:.0f}%); baixe --folga ou mude --seed")

    todos = _metodos(budget_s, mip_s, grasp_config)
    escolhidos = ({k: v for k, v in todos.items()
                   if any(m.lower() in k.lower() for m in metodos)}
                  if metodos else todos)

    paineis = [("sem intervenção", Plan(units, {}), base_res, 0.0)]
    for nome, fn in escolhidos.items():
        t0 = time.perf_counter()
        plan = fn(inst, units, horizon)
        dt = time.perf_counter() - t0
        paineis.append((nome, plan, evaluate(inst, plan, horizon, **KW), dt))

    # ── Enquadramento COMUM a todos os painéis ───────────────────────────────
    # Os postos ficam longe do recorte; deixar o autoscale incluí-los fazia
    # cada painel sair numa escala diferente e tornava a comparação visual
    # enganosa. Enquadra-se a área onde a decisão acontece — as células que o
    # fogo ameaça mais as posições atacadas por QUALQUER método — e a direção
    # dos postos passa a ser indicada na borda.
    lons = np.asarray(inst["lons"], float)
    lats = np.asarray(inst["lats"], float)
    b0 = free_arrival(inst)
    amea = b0 <= horizon
    plons, plats = EA.position_coords(inst)
    atacadas = sorted({a.pos for _, plan, _, _ in paineis
                       for a in plan.attacks})
    xs = list(lons[amea]) + ([plons[p] for p in atacadas] if atacadas else [])
    ys = list(lats[amea]) + ([plats[p] for p in atacadas] if atacadas else [])
    if not xs:
        xs, ys = list(lons), list(lats)
    margem = 1.5 * S.HEX_R
    extensao = ((min(xs) - margem, max(xs) + margem),
                (min(ys) - margem, max(ys) + margem))

    n = len(paineis)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.8 * rows))
    axes = np.atleast_1d(axes).ravel()
    raio = S.HEX_R

    for ax, (nome, plan, res, dt) in zip(axes, paineis):
        salvo = 100.0 * (base_res.Z1 - res.Z1) / max(base_res.Z1, 1e-9)
        titulo = (f"{_nome(nome, lang)}\n{T['peso']} {res.Z1:.0f}"
                  f"  ·  {T['area']} {res.Z2:.1f} km²"
                  f"  ·  {len(plan.attacks)} {T['atq']}")
        if nome != "sem intervenção":
            titulo += f"  ·  −{salvo:.0f}%  ·  {dt:.1f}s"
        _desenha(ax, inst, plan, res, titulo, horizon, raio, extensao)
    for ax in axes[len(paineis):]:
        ax.axis("off")

    sz = inst["sizes"]
    fig.suptitle(T["sup"].format(g=foco, nf=sz["N_f"], af=sz["A_f"],
                                 nr=sz["N_r"], c=len(candidatas(inst, horizon)),
                                 t=f"{horizon:.0f}", k=n_direct),
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    out = out or (FIGURES_DIR / ("comparacao_metodos%s.png"
                                 % ("_en" if lang == "en" else "")))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"-> {out}")
    for nome, plan, res, dt in paineis:
        # sem seta unicode: o console do Windows usa cp1252 e quebraria aqui
        rotas = " | ".join(f"u{u}: " + " -> ".join(str(a.pos) for a in seq)
                           for u, seq in sorted(plan.routes.items()))
        print(f"  {nome:>18}  Z1={res.Z1:7.0f}  ataques={len(plan.attacks):2d}"
              f"  {dt:5.1f}s   {rotas}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--half", type=float, default=0.15)
    ap.add_argument("--horizon", type=float, default=360.0)
    ap.add_argument("--budget", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--guarnicoes", type=int, default=3)
    ap.add_argument("--metodos", type=str, default=None,
                    help="lista separada por vírgula (parcial): prh,grasp,beam")
    ap.add_argument("--mip", type=float, default=0.0,
                    help="limite de tempo do MIP [s]; 0 = não desenha o MIP")
    ap.add_argument("--folga", type=float, default=0.05,
                    help="folga mínima entre gulosa e feixe para a instância "
                         "ser considerada discriminante (0 = aceita qualquer)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--foco", type=int, default=None,
                    help="fixa a instancia (desliga sorteio e filtro de folga); "
                         "a figura do artigo usa --foco 31267 --budget 20")
    ap.add_argument("--lang", choices=["pt", "en"], default="pt")
    ap.add_argument("--grasp", choices=["calibrado", "padrao"], default="calibrado",
                    help="configuracao do GRASP: a do SMAC3 (Secao 7) ou a mao")
    a = ap.parse_args()
    compara(half=a.half, horizon=a.horizon, budget_s=a.budget, seed=a.seed,
            n_direct=a.guarnicoes, out=a.out, min_gap=a.folga, foco=a.foco,
            mip_s=a.mip, lang=a.lang, grasp_config=a.grasp,
            metodos=a.metodos.split(",") if a.metodos else None)


if __name__ == "__main__":
    main()
