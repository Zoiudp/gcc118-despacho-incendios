# -*- coding: utf-8 -*-
"""Catálogo dos parâmetros do simulador, lido do próprio código.

O PROBLEMA
    Os valores em uso (velocidades, recursos, cenário, avaliador, métodos)
    estão espalhados por vários módulos. Um catálogo escrito à mão envelhece
    na primeira mudança. Pedido do autor em 06/12/2026.
A REGRA
    Cada valor é lido do módulo que o usa (constante, dataclass ou valor
    padrão de função, via `inspect`). A coluna "origem" é a única escrita à
    mão. Grava docs/CATALOGO_PARAMETROS.md. Rodar de novo a cada mudança, e
    registrar a mudança em CHANGELOG.md.

USO
    python -m wildfire.experiments.catalogo_parametros
"""
from __future__ import annotations

import inspect
import json
from dataclasses import fields
from datetime import date

from wildfire.paths import PROJECT_ROOT

SAIDA = PROJECT_ROOT / "docs" / "CATALOGO_PARAMETROS.md"


def padroes(fn, nomes):
    sig = inspect.signature(fn)
    return {n: sig.parameters[n].default for n in nomes if n in sig.parameters}


def tabela(linhas):
    out = ["| parâmetro | valor | unidade | onde | origem |", "|---|---|---|---|---|"]
    for p, v, u, onde, orig in linhas:
        out.append("| %s | %s | %s | `%s` | %s |" % (p, v, u, onde, orig))
    return "\n".join(out)


def main() -> int:
    from wildfire.core import ea_model as EA
    from wildfire.core import simulador_hexagonal as S
    from wildfire.core import velocidades as V
    from wildfire.databridge import dpr_instance as DI
    from wildfire.experiments import calibra_smac as CS
    from wildfire.experiments import fase4_incerteza as F4
    from wildfire.experiments import run_fase3 as F3
    from wildfire.experiments import run_gr as RG
    from wildfire.experiments import run_mip_cenarios as MC
    from wildfire.heuristics.ea import construct, grasp
    from wildfire.optimize import mip_ea

    kmh = lambda mpm: "%.0f" % (mpm * 60 / 1000)   # noqa: E731
    secs = []

    # ── paisagem, fogo e cenário ────────────────────────────────────────────
    bi = padroes(DI.build_instance, ["n_stations", "moist_mult", "wind_mult",
                                     "ros_mult", "spd_mul", "protect_weight",
                                     "base_weight", "road_resolution_m",
                                     "heat_per_area", "perfil_velocidade"])
    ca = padroes(__import__("wildfire.experiments.bancada", fromlist=["x"]).carrega_app,
                 ["vento_ms", "vento_de"])
    secs.append(("Paisagem, fogo e cenário das campanhas", tabela([
        ("resolução da grade", RG.RESOLUCAO, "", "run_gr.RESOLUCAO",
         "circunraio ≈ 2.004 m, célula de 10,43 km²"),
        ("horizonte T", RG.HORIZONTE, "min", "run_gr.HORIZONTE", ""),
        ("multiplicador da taxa de propagação", RG.ROS_MULT, "×", "run_gr.ROS_MULT",
         "decisão do projeto (regime severo)"),
        ("vento sintético", "%s m/s, de %s°" % (ca["vento_ms"], ca["vento_de"]), "",
         "bancada.carrega_app", "decisão do projeto"),
        ("meia-largura do recorte", MC.HALF, "graus", "run_mip_cenarios.HALF",
         "decisão do projeto (≈1.060 km²); trunca o incêndio, ver PENDENCIAS D10"),
        ("postos por instância", MC.N_POSTOS, "", "run_mip_cenarios.N_POSTOS",
         "decisão do projeto"),
        ("peso de célula protegida / comum", "%s / %s" % (bi["protect_weight"],
                                                          bi["base_weight"]),
         "", "build_instance", "decisão do projeto"),
        ("calor por área (Byram)", bi["heat_per_area"], "kJ/m²", "build_instance", ""),
        ("semente das instâncias", F3.SEMENTE_INST, "", "run_fase3.SEMENTE_INST", ""),
    ])))

    # ── malha viária e velocidades ──────────────────────────────────────────
    linhas = [
        ("velocidade na malha (padrão)", kmh(S.SPEED_ROAD_BASE), "km/h",
         "simulador_hexagonal.SPEED_ROAD_BASE", "decisão do projeto"),
        ("velocidade fora da malha", kmh(S.SPEED_OFFROAD_BASE), "km/h",
         "simulador_hexagonal.SPEED_OFFROAD_BASE", "decisão do projeto"),
        ("amostragem da malha", bi["road_resolution_m"], "m", "build_instance",
         "[EA] (roads resolution 1000 m)"),
        ("perfil de velocidade (padrão)", bi["perfil_velocidade"], "",
         "build_instance(perfil_velocidade)", "None = 80 km/h em toda aresta"),
        ("multiplicador de velocidade", bi["spd_mul"], "×", "build_instance", ""),
    ]
    secs.append(("Malha viária e velocidades", tabela(linhas) + "\n\n"
                 "Perfis por tipo de via (`velocidades.PERFIS`, km/h). Valores "
                 "informados pelo autor em 06/12/2026, não conferidos na fonte; "
                 "o mapeamento classe → tipo de via está no docstring do módulo.\n\n"
                 + "| classe | " + " | ".join(V.PERFIS) + " |\n|---|"
                 + "---|" * len(V.PERFIS) + "\n"
                 + "\n".join("| %s | " % c + " | ".join("%g" % V.PERFIS[p][c]
                                                         for p in V.PERFIS) + " |"
                             for c in V.CLASSES)))

    # ── recursos ────────────────────────────────────────────────────────────
    linhas = []
    for nome, r in (("direta", EA.EA_DIRECT), ("indireta", EA.EA_INDIRECT)):
        for f in fields(r):
            if f.name in ("name",):
                continue
            linhas.append(("%s: %s" % (nome, f.name), getattr(r, f.name), "",
                           "ea_model.EA_%s" % ("DIRECT" if nome == "direta" else "INDIRECT"),
                           "[EA] Tab. 2" if f.name in ("n_r", "t_fr", "a_r_m")
                           else ""))
    linhas += [
        ("frota", "%d diretas + %d indireta" % (MC.N_DIRETAS, MC.N_INDIRETAS), "",
         "run_mip_cenarios", "decisão do projeto"),
        ("teto de ataques g^r (campanhas)", F3.G_R, "", "run_fase3.G_R", "parâmetro de [EA]; valor do projeto"),
        ("raio de ataque", "metade da distância entre centros (≈1.735 m)", "m",
         "ea_model.raio_ataque / make_units(raio_derivado=True)",
         "divergência de [EA] (1.000 m), declarada"),
    ]
    secs.append(("Recursos (guarnições)", tabela(linhas) + "\n\nUnidades: n_r, d_r e "
                 "t_fr em min; a_r_m e s_r_m em m. O a_r_m do catálogo é substituído "
                 "pelo raio derivado em `make_units`."))

    # ── avaliador ───────────────────────────────────────────────────────────
    ev = padroes(EA.evaluate, ["burn_rule", "attacked_burns", "identity_cover",
                               "check_windows", "check_safety",
                               "safety_primeira_perna", "rota_segura",
                               "water_capacity", "tipo_limiar_m",
                               "direto_espera_fogo"])
    linhas = [(k, v, "", "ea_model.evaluate", "") for k, v in ev.items()]
    linhas.append(("argumentos das campanhas (KW)", json.dumps(RG.KW), "",
                   "run_gr.KW", "sobrepõe os padrões acima"))
    secs.append(("Avaliador", tabela(linhas)))

    # ── exato ───────────────────────────────────────────────────────────────
    me = padroes(mip_ea.solve_ea_mip, ["max_pos", "time_limit", "mip_gap", "solver",
                                       "fiel", "sem_cortes"])
    linhas = [(k, v, "", "mip_ea.solve_ea_mip", "") for k, v in me.items()]
    linhas += [("posições no regime A", F3.MAX_POS, "", "run_fase3.MAX_POS", ""),
               ("limite de tempo do exato", F3.LIMITE_MIP, "s", "run_fase3.LIMITE_MIP", ""),
               ("folga da queima (fiel)", mip_ea.EPS_T, "min", "mip_ea.EPS_T", "")]
    secs.append(("Modelo exato (SCIP)", tabela(linhas)))

    # ── heurísticas ─────────────────────────────────────────────────────────
    gs = padroes(grasp.solve, ["alpha", "tentativas_por_viz"])
    gr = padroes(construct.greedy_regret, ["k_regret", "so_no_fim", "exigir_melhora"])
    cal = json.load(open(CS.PASTA / "incumbente_grasp.json", encoding="utf-8"))["incumbente"]
    linhas = [("construtiva: " + k, v, "", "construct.greedy_regret", "")
              for k, v in gr.items()]
    linhas += [("ordem das vizinhanças (VND)", ", ".join(grasp.VND_ORDER), "",
                "grasp.VND_ORDER", ""),
               ("GRASP original: alpha", gs["alpha"], "", "grasp.solve", "à mão"),
               ("GRASP original: sorteios por vizinhança", gs["tentativas_por_viz"], "",
                "grasp.solve", "à mão"),
               ("GRASP calibrado", json.dumps(cal), "", "smac/incumbente_grasp.json",
                "SMAC3, 20 instâncias de treino"),
               ("teto da busca local isolada", F3.PRAZO_BL, "s", "run_fase3.PRAZO_BL", ""),
               ("orçamentos regime A", F3.ORC_A, "s", "run_fase3.ORC_A", ""),
               ("orçamentos regime B", F3.ORC_B, "s, sementes", "run_fase3.ORC_B", "")]
    secs.append(("Heurísticas", tabela(linhas)))

    # ── incerteza ───────────────────────────────────────────────────────────
    linhas = [("semente dos cenários", F4.SEMENTE_CEN, "", "fase4_incerteza.SEMENTE_CEN", ""),
              ("cenários de treino / teste", "%d / %d + %d cantos" % (
                  F4.N_TREINO, F4.N_TESTE, len(F4.CANTOS)), "", "fase4_incerteza", ""),
              ("faixas sorteadas", "vento U[8,16] m/s; direção U[60,120]°; atraso U[0,30] min",
               "", "fase4_incerteza.cenarios", "decisão do desenho"),
              ("cantos", F4.CANTOS, "(m/s, graus, min)", "fase4_incerteza.CANTOS", ""),
              ("orçamento do GRASP", F4.ORC_GRASP, "s", "fase4_incerteza.ORC_GRASP", ""),
              ("sorteios da busca local", F4.SORTEIOS_BL, "", "fase4_incerteza.SORTEIOS_BL", "")]
    secs.append(("Incerteza (Fase 4)", tabela(linhas)))

    texto = ["# Catálogo de parâmetros do simulador", "",
             "Gerado por `python -m wildfire.experiments.catalogo_parametros` em %s, "
             "lendo os valores do código. Não editar à mão: mude o código, rode o "
             "script de novo e registre a mudança em `CHANGELOG.md`." % date.today().isoformat(),
             ""]
    for titulo, corpo in secs:
        texto += ["## " + titulo, "", corpo, ""]
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text("\n".join(texto), encoding="utf-8", newline="\n")
    print("->", SAIDA)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
