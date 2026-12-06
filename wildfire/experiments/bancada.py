#!/usr/bin/env python3
"""
bancada.py — mesa de testes: rodar QUALQUER incêndio, à mão, com todos os métodos.

Diferença para os outros módulos de experimento:

  run_paper.py     sorteia instâncias e agrega estatística — campanha
  compare_visual.py sorteia UMA instância discriminante e desenha — figura
  bancada.py       VOCÊ escolhe o incêndio e os parâmetros — exploração

O que estava no caminho era o custo de partida: construir a grade de Minas
Gerais leva ~200 s, e pagá-los a cada tentativa inviabiliza testar à mão. Aqui a
grade é construída uma vez e guardada em `data/cache/`; as execuções seguintes
partem em segundos.

USO TÍPICO

  1) ver o que existe, e escolher um incêndio interessante:
        python -m wildfire.experiments.bancada listar --n 40

  2) rodar o portfólio naquele incêndio:
        python -m wildfire.experiments.bancada rodar --foco 58494

  3) mexer nos parâmetros do ataque estendido e comparar:
        python -m wildfire.experiments.bancada rodar --foco 58494 --g 1
        python -m wildfire.experiments.bancada rodar --foco 58494 --g 5 --horizon 540
        python -m wildfire.experiments.bancada rodar --foco 58494 --diretas 2 --indiretas 2

  4) desenhar o mapa do que saiu:
        python -m wildfire.experiments.bancada rodar --foco 58494 --fig

O SIMULADOR GRÁFICO (`simulador_hexagonal.py`) NÃO faz isto: ele é anterior ao
modelo de ataque estendido e não conhece PRH, GRASP, ALNS nem busca em feixe --
a contenção dele é a regra antiga de "o efetivo chega antes do fogo". Esta
bancada é o caminho para exercitar os métodos novos.
"""
from __future__ import annotations

import argparse
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import (BARRIER_DIRECT, EA_INDIRECT, Plan, Unit,
                                    evaluate, free_arrival, make_units)
from wildfire.databridge.dpr_instance import build_instance
from wildfire.heuristics import prh as PRH
from wildfire.heuristics.ea import alns, beam, grasp
from wildfire.heuristics.ea.construct import candidatas, greedy_regret
from wildfire.paths import CACHE_DIR, FIGURES_DIR

KW = dict(water_capacity=False)
RESOLUCAO_PADRAO = "Detalhada (~2 km)"


# ══════════════════════════════════════════════════════════════════════════════
# Cache da grade
# ══════════════════════════════════════════════════════════════════════════════
# A mecânica do cache vive em `wildfire.core.grade_cache`, compartilhada com o
# simulador gráfico: duas implementações divergiriam, e um cache lido com regras
# diferentes das que o gravaram é pior que nenhum cache.
#
# Diferença de propósito: a bancada usa VENTO SINTÉTICO (uniforme, dado em
# `--vento`), porque experimento precisa ser reprodutível; a GUI baixa o vento
# real do dia. Como o vento não entra no cache, os dois compartilham o mesmo
# arquivo sem contaminar um ao outro.


def carrega_app(resolucao: str = RESOLUCAO_PADRAO, vento_ms: float = 12.0,
                vento_de: float = 90.0, *, refazer: bool = False,
                quieto: bool = False):
    """A grade de Minas Gerais, do cache quando possível.

    Reconstruí-la custa ~4 min; lê-la do disco custa ~3 s. É o que torna viável
    testar instâncias à mão.
    """
    import wildfire.core.simulador_hexagonal as S
    from wildfire.core import grade_cache as GC
    from wildfire.databridge.dpr_benchmark import build_app_headless

    if not refazer and GC.existe(resolucao):
        # a resolução é global no simulador: sem isto, um cache "detalhada" lido
        # depois de outro em "máxima" desenharia hexágonos do tamanho errado
        S.set_hex_resolution(S.RESOLUTIONS[resolucao])
        app = S.HexFireSimApp.__new__(S.HexFireSimApp)
        import types
        app.root = types.SimpleNamespace(after=lambda *a, **k: None)
        app._set_status = lambda msg: None
        dt = GC.carregar(app, resolucao)
        if dt is not None:
            _aplica_vento_sintetico(app, vento_ms, vento_de)
            if not quieto:
                print(f"grade do cache: {app._N} hexágonos ({dt:.1f}s) — "
                      f"{GC.caminho(resolucao).name}")
            return app

    t0 = time.perf_counter()
    app = build_app_headless(resolucao, skip_wind=True, wind_ms=vento_ms,
                             wind_from_deg=vento_de)
    if not quieto:
        print(f"grade construída: {app._N} hexágonos "
              f"({time.perf_counter()-t0:.0f}s)")
    alvo, descartados = GC.salvar(app, resolucao)
    if not quieto:
        mb = alvo.stat().st_size / 1e6
        print(f"cache gravado: {alvo.name} ({mb:.0f} MB)"
              + (f"; sem serializar: {descartados}" if descartados else ""))
    return app


def _aplica_vento_sintetico(app, vento_ms: float, vento_de: float) -> None:
    """Campo uniforme, como `build_app_headless` injeta.

    Reprodutível de propósito: uma campanha não pode mudar de resultado porque
    o vento do dia mudou.
    """
    if vento_ms <= 0:
        app._U_fpm = np.zeros(app._N)
        app._V_fpm = np.zeros(app._N)
        app._wind_grid = None
        return
    rad = np.radians(float(vento_de))
    mid = 0.4 * 196.85                       # m/s -> ft/min de meia-chama
    u = -float(vento_ms) * np.sin(rad) * mid
    v = -float(vento_ms) * np.cos(rad) * mid
    app._U_fpm = np.full(app._N, u)
    app._V_fpm = np.full(app._N, v)
    app._wind_grid = None


# ══════════════════════════════════════════════════════════════════════════════
# Instância e unidades
# ══════════════════════════════════════════════════════════════════════════════
def monta(app, foco: int, *, half: float = 0.15, horizon: float = 360.0,
          g_r: int = 3, diretas: int = 3, indiretas: int = 0,
          n_postos: int = 8, ros_mult: float = 2.0):
    """Instância e unidades de UM incêndio, com os parâmetros escolhidos."""
    cx, cy = float(app._lons[foco]), float(app._lats[foco])
    inst = build_instance(app, (cx - half, cy - half, cx + half, cy + half),
                          [foco], n_stations=n_postos, ros_mult=ros_mult)
    direto = replace(BARRIER_DIRECT, g_r=g_r)
    indireto = replace(EA_INDIRECT, g_r=g_r, t_fr=float("inf"))
    units = make_units(inst, n_direct=diretas, n_indirect=indiretas,
                       direct=direto, indirect=indireto)
    return inst, units


def perfil(inst, units, horizon: float) -> dict:
    """Números que descrevem a instância antes de qualquer método rodar."""
    sz = inst["sizes"]
    b0 = free_arrival(inst)
    base = evaluate(inst, Plan(units, {}), horizon, **KW)
    return dict(N_f=sz["N_f"], A_f=sz["A_f"], N_r=sz["N_r"], A_r=sz["A_r"],
                cand=len(candidatas(inst, horizon)),
                ameacadas=int((b0 <= horizon).sum()),
                base_Z1=base.Z1, base_km2=base.Z2, base=base)


# ══════════════════════════════════════════════════════════════════════════════
# Portfólio
# ══════════════════════════════════════════════════════════════════════════════
def metodos(budget_s: float = 20.0, mip_s: float = 0.0) -> dict:
    """Assinatura única: (inst, units, horizon, semente) -> Decoded-like.

    O MIP fica disponível sob demanda (`--mip S`), mas fora por padrão: ele não
    é a referência dos resultados (ver docs/PLANO_ATAQUE_ESTENDIDO.md).
    """
    fns = {
        "prh":          lambda i, u, h, s: PRH.solve_prh(i, u, h, **KW)[1],
        "regret":       lambda i, u, h, s: greedy_regret(
            i, u, h, exigir_melhora=True, **KW).res,
        "regret_solto": lambda i, u, h, s: greedy_regret(
            i, u, h, exigir_melhora=False, **KW).res,
        "grasp":        lambda i, u, h, s: grasp.solve(i, u, h, budget_s, s,
                                                       **KW).res,
        "alns":         lambda i, u, h, s: alns.solve(i, u, h, budget_s, s,
                                                      **KW).res,
        "beam":         lambda i, u, h, s: beam.solve(i, u, h, budget_s, s,
                                                      **KW).res,
    }
    if mip_s > 0:
        from wildfire.optimize.mip_ea import solve_ea_mip

        def _mip(i, u, h, s):
            out = solve_ea_mip(i, u, h, max_pos=10 ** 6, time_limit=mip_s,
                               **KW)
            r = out["res"]
            r.mip_gap, r.mip_bound = out["gap"], out["dual_bound"]
            return r
        fns = {"mip": _mip, **fns}
    return fns


DETERMINISTICOS = {"prh", "regret", "regret_solto", "mip"}


# ══════════════════════════════════════════════════════════════════════════════
# Comandos
# ══════════════════════════════════════════════════════════════════════════════
def cmd_listar(a) -> None:
    """Mostra incêndios candidatos, para você escolher qual investigar."""
    app = carrega_app(a.resolucao, a.vento, a.vento_de, refazer=a.refazer)
    comb = np.where(app._fuel_ids > 0)[0]
    rng = np.random.default_rng(a.seed)

    print(f"\n{'foco':>7} {'|N^f|':>6} {'|C|':>5} {'ameaç':>6} {'base Z1':>9} "
          f"{'km²':>7} {'gulosa':>8} {'feixe5s':>8} {'folga%':>7}")
    achados = 0
    for _ in range(a.tentativas):
        if achados >= a.n:
            break
        g = int(comb[rng.integers(len(comb))])
        try:
            inst, units = monta(app, g, half=a.half, horizon=a.horizon,
                                g_r=a.g, diretas=a.diretas,
                                indiretas=a.indiretas)
        except Exception as exc:
            print(f"{g:>7}  (falhou: {type(exc).__name__})")
            continue
        p = perfil(inst, units, a.horizon)
        if p["cand"] < a.min_cand or p["base_Z1"] < a.min_base:
            continue
        z_gul = greedy_regret(inst, units, a.horizon, **KW).Z1
        z_fx = beam.solve(inst, units, a.horizon, 5.0, 1, **KW).Z1
        folga = 100.0 * (z_gul - z_fx) / max(z_gul, 1e-9)
        print(f"{g:>7} {p['N_f']:>6} {p['cand']:>5} {p['ameacadas']:>6} "
              f"{p['base_Z1']:>9.0f} {p['base_km2']:>7.1f} {z_gul:>8.0f} "
              f"{z_fx:>8.0f} {folga:>7.1f}")
        achados += 1
    print("\nfolga% = quanto a busca em feixe ganha da gulosa; folga alta é "
          "incêndio onde a decisão importa.\nEscolha um e rode:  "
          "python -m wildfire.experiments.bancada rodar --foco <id>")


def cmd_rodar(a) -> None:
    """Roda o portfólio num incêndio escolhido a dedo."""
    app = carrega_app(a.resolucao, a.vento, a.vento_de, refazer=a.refazer)
    if not (0 <= a.foco < app._N):
        raise SystemExit(f"foco {a.foco} fora da grade (0..{app._N-1})")
    if app._fuel_ids[a.foco] <= 0:
        print(f"aviso: foco {a.foco} não tem combustível — o fogo não anda")

    t0 = time.perf_counter()
    inst, units = monta(app, a.foco, half=a.half, horizon=a.horizon, g_r=a.g,
                        diretas=a.diretas, indiretas=a.indiretas,
                        n_postos=a.postos, ros_mult=a.ros)
    p = perfil(inst, units, a.horizon)
    print(f"\nfoco {a.foco}  |N^f|={p['N_f']} |A^f|={p['A_f']} "
          f"|N^r|={p['N_r']} |A^r|={p['A_r']} |C|={p['cand']}  "
          f"({time.perf_counter()-t0:.1f}s)")
    print(f"T={a.horizon:g} min  g^r={a.g}  unidades={len(units)} "
          f"({a.diretas} diretas + {a.indiretas} indiretas)")
    print(f"sem intervenção: Z1={p['base_Z1']:.0f}  "
          f"área={p['base_km2']:.1f} km²  ameaçadas={p['ameacadas']}")
    if p["cand"] == 0:
        raise SystemExit("nenhuma posição candidata: não há decisão a tomar "
                         "(aumente --horizon ou --half)")

    fns = metodos(a.budget, a.mip)
    if a.metodos:
        alvo = [m.strip().lower() for m in a.metodos.split(",")]
        fns = {k: v for k, v in fns.items() if k in alvo}
        if not fns:
            raise SystemExit(f"nenhum método casa com {alvo}")

    print(f"\n{'método':>13} {'sem':>4} {'Z1':>8} {'ganho%':>7} {'Z2 km²':>8} "
          f"{'Z3':>6} {'Z4 min':>8} {'atq':>4} {'t(s)':>7}  rotas")
    planos: dict[str, tuple] = {}
    for nome, fn in fns.items():
        sementes = [0] if nome in DETERMINISTICOS else list(range(a.seeds))
        melhor = None
        for s in sementes:
            t1 = time.perf_counter()
            res = fn(inst, units, a.horizon, s)
            dt = time.perf_counter() - t1
            ganho = (100.0 * (p["base_Z1"] - res.Z1) / p["base_Z1"]
                     if p["base_Z1"] > 0 else 0.0)
            rotas = " | ".join(
                f"u{u}: " + " -> ".join(str(atq.pos) for atq in seq)
                for u, seq in sorted(res.plan.routes.items()) if seq) or "—"
            marca = "" if res.feasible else "  INVIÁVEL"
            print(f"{nome:>13} {s:>4} {res.Z1:>8.0f} {ganho:>7.1f} "
                  f"{res.Z2:>8.1f} {res.Z3:>6.0f} {res.Z4:>8.0f} "
                  f"{res.n_attacks:>4} {dt:>7.2f}  {rotas}{marca}")
            if melhor is None or res.chave < melhor[1].chave:
                melhor = (nome, res)
        planos[nome] = melhor

    # melhor conhecida: a referência que substituiu o MIP
    campea = min(planos.values(), key=lambda t: t[1].chave)
    empatam = [n for n, (_, r) in planos.items() if r.chave == campea[1].chave]
    print(f"\nmelhor conhecida: Z1={campea[1].Z1:.0f} "
          f"(Z3={campea[1].Z3:.0f}, Z4={campea[1].Z4:.0f}) — "
          f"{', '.join(sorted(empatam))}")
    print("desempate lexicográfico Z1 -> Z3 -> Z4; 'empate' aqui é empate nos "
          "TRÊS.")

    if a.fig:
        from wildfire.experiments.compare_visual import _desenha, _hexagonos
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import wildfire.core.simulador_hexagonal as S

        paineis = [("sem intervenção", p["base"])]
        paineis += [(n, r) for n, (_, r) in planos.items()]
        n = len(paineis)
        cols = min(3, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 6.0 * rows))
        axes = np.atleast_1d(axes).ravel()

        lons = np.asarray(inst["lons"], float)
        lats = np.asarray(inst["lats"], float)
        b0 = free_arrival(inst)
        m = b0 <= a.horizon
        plons, plats = EA.position_coords(inst)
        usados = [atq.pos for _, r in paineis for seq in r.plan.routes.values()
                  for atq in seq]
        xs = list(lons[m]) + [plons[q] for q in usados]
        ys = list(lats[m]) + [plats[q] for q in usados]
        folga_x = 0.05 * (max(xs) - min(xs) + 1e-9)
        folga_y = 0.05 * (max(ys) - min(ys) + 1e-9)
        ext = ((min(xs) - folga_x, max(xs) + folga_x),
               (min(ys) - folga_y, max(ys) + folga_y))

        for ax, (nome, r) in zip(axes, paineis):
            ganho = (100.0 * (p["base_Z1"] - r.Z1) / p["base_Z1"]
                     if p["base_Z1"] > 0 else 0.0)
            titulo = (f"{nome}\npeso {r.Z1:.0f} · {r.Z2:.1f} km² · "
                      f"{r.n_attacks} ataques · −{ganho:.0f}%")
            _desenha(ax, inst, r.plan, r, titulo, a.horizon, S.HEX_R * 0.95,
                     extensao=ext)
        for ax in axes[len(paineis):]:
            ax.axis("off")
        fig.suptitle(f"foco {a.foco} · |N^f|={p['N_f']} |C|={p['cand']} · "
                     f"T={a.horizon:g} min · g^r={a.g} · {len(units)} unidades",
                     fontsize=11)
        fig.tight_layout()
        saida = Path(a.out) if a.out else FIGURES_DIR / f"bancada_{a.foco}.png"
        saida.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(saida, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"\n-> {saida}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def comuns(q):
        q.add_argument("--resolucao", default=RESOLUCAO_PADRAO)
        q.add_argument("--vento", type=float, default=12.0,
                       help="vento sintético [m/s]")
        q.add_argument("--vento-de", type=float, default=90.0,
                       help="direção de onde vem o vento [graus]")
        q.add_argument("--refazer", action="store_true",
                       help="ignora o cache e reconstrói a grade")
        q.add_argument("--half", type=float, default=0.15,
                       help="meia-largura do recorte [graus]")
        q.add_argument("--horizon", type=float, default=360.0)
        q.add_argument("--g", type=int, default=3, help="teto g^r de ataques")
        q.add_argument("--diretas", type=int, default=3)
        q.add_argument("--indiretas", type=int, default=0)

    q = sub.add_parser("listar", help="mostra incêndios candidatos")
    comuns(q)
    q.add_argument("--n", type=int, default=20, help="quantos listar")
    q.add_argument("--tentativas", type=int, default=200)
    q.add_argument("--seed", type=int, default=20260919)
    q.add_argument("--min-cand", type=int, default=10)
    q.add_argument("--min-base", type=float, default=50.0)
    q.set_defaults(func=cmd_listar)

    q = sub.add_parser("rodar", help="roda o portfólio num incêndio")
    comuns(q)
    q.add_argument("--foco", type=int, required=True)
    q.add_argument("--budget", type=float, default=20.0,
                   help="orçamento por execução das meta-heurísticas [s]")
    q.add_argument("--seeds", type=int, default=1)
    q.add_argument("--metodos", default=None,
                   help="lista separada por vírgula (ex.: prh,beam)")
    q.add_argument("--mip", type=float, default=0.0,
                   help="limite do MIP [s]; 0 = fora (padrão)")
    q.add_argument("--postos", type=int, default=8)
    q.add_argument("--ros", type=float, default=2.0)
    q.add_argument("--fig", action="store_true", help="desenha o mapa")
    q.add_argument("--out", default=None)
    q.set_defaults(func=cmd_rodar)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
