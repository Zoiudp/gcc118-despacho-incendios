#!/usr/bin/env python3
"""
mip_ea.py — T15: o MIP de ATAQUE ESTENDIDO de Alvelos, Marto & Mendes
(LNOR/Springer 2026, pp. 73-86), implementado sobre as instâncias deste projeto.

É o modelo que o parecer pede para o artigo ("descrevia cada método com mais
pormenor, por exemplo apresentava o MIP usado"). A numeração das restrições nos
comentários é a do trecho pronto em
paper/trecho_B_metodos_e_mip_detalhado.tex, que reproduz [EA] — quem quiser
conferir modelo contra código lê os dois lado a lado.

VARIÁVEIS
    t^f_i        chegada do fogo ao nó i                      (contínua)
    y^f_i        o nó i queima antes de T                     (binária)
    z^{ru}       a unidade u é utilizada                      (binária)
    v^{ru}_p     u visita a posição p                         (binária)
    x^{ru}_p     u ataca a partir de p                        (binária)
    w^{ru}_{pq}  u usa o arco (p,q)                           (binária)
    t^{ru,a}_p   chegada de u a p                             (contínua)
    t^{ru,b}_p   partida de u de p                            (contínua)

SOBRE O PORTE
    As variáveis de rota crescem com |A^r|, e a malha viária de um recorte tem
    milhares de arcos: resolver sobre G^r inteiro é inviável e não é o que [EA]
    faz (a instância do capítulo tem 252 nós). Restringe-se, portanto, a um
    SUBGRAFO de posições — as candidatas que cobrem células ameaçadas, mais os
    nós do caminho entre elas —, e a rota é modelada sobre o grafo completo
    induzido por esse subconjunto, com os tempos de caminho mínimo da malha
    real.

    ATENÇÃO — ISTO NÃO É O MESMO CONJUNTO QUE AS HEURÍSTICAS USAM.
    Esta docstring afirmava que sim; é falso, e foi medido em 25/09/2026. O MIP
    recebe as `max_pos` candidatas MAIS URGENTES (padrão 12); as heurísticas
    chamam `construct.candidatas(inst, horizon)` e recebem TODAS — mediana 29,
    máximo 59 nas 50 instâncias da campanha, e mais de 12 em 45 delas.

    A restrição MORDE: no foco 2584, o mesmo MIP devolve Z1 = 121 com max_pos=4,
    118 com 8 e 115 com 12, sempre com gap 0,00%. "Ótimo" aqui significa ótimo
    SOBRE AS POSIÇÕES DADAS, não ótimo do problema.

    Consequência para qualquer comparação: confrontar este MIP com uma
    heurística que dispõe de 50 posições é comparar decisões tomadas em espaços
    diferentes, e o viés é CONTRA o MIP. Ou se iguala `max_pos` a |C|, ou se
    restringe a heurística ao mesmo subconjunto — e diz-se qual dos dois.

LEXICOGRÁFICO
    Z1 (peso queimado) -> Z3 (custo) -> Z4 (duração das rotas), por resoluções
    sequenciais: minimiza-se Z_k, fixa-se Z_k <= ótimo + eps e passa-se ao
    seguinte. Z2 (área) está embutido em Z1 pelos pesos, como explicado no
    trecho A do artigo.

Uso:
    from wildfire.optimize.mip_ea import solve_ea_mip
    res = solve_ea_mip(inst, units, horizon=360.0, time_limit=300)
"""
from __future__ import annotations

import time
from typing import Sequence

import numpy as np

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import Plan, Unit, evaluate
from wildfire.heuristics.ea.construct import (candidatas, candidatas_por_ganho,
                                              candidatas_urgentes)

try:
    import pyscipopt
    _HAS_SCIP = True
except Exception:                                   # pragma: no cover
    _HAS_SCIP = False
try:
    import gurobipy as gp
    from gurobipy import GRB
    _HAS_GUROBI = True
except Exception:                                   # pragma: no cover
    _HAS_GUROBI = False

HAS_SOLVER = _HAS_SCIP or _HAS_GUROBI


def _subrede(inst: dict, units, horizon: float, max_pos: int, res_ref,
             pos_fixas=None,
             **eval_kw) -> tuple[list[int], dict[tuple[int, int], float]]:
    """Posições consideradas e tempos entre elas (caminho mínimo na malha).

    Toma as `max_pos` candidatas de maior GANHO ISOLADO e monta o grafo
    completo entre elas com os tempos reais de deslocamento — o roteamento do
    MIP acontece sobre esse grafo condensado.

    A ordenação era por urgência até 03/10/2026. Ela entregava ao modelo, de
    forma sistemática, posições que a guarnição não alcança: medido em quatro
    instâncias, capturava ZERO das posições com ganho, e o MIP respondia com o
    plano vazio em 5 de 8 instâncias enquanto as heurísticas evitavam 10% a 30%
    do peso nas mesmas. A justificativa e os limites da regra nova estão em
    `construct.candidatas_por_ganho`.
    """
    # `pos_fixas` crava o subconjunto em vez de reescolhê-lo. Existe para a
    # ANÁLISE DE SENSIBILIDADE: ali varia-se um parâmetro por vez, e como a
    # seleção por ganho depende das unidades e do raio, cada nível do
    # varrimento receberia posições DIFERENTES. A resposta medida misturaria o
    # efeito do parâmetro com o efeito da troca de terreno. Medido em
    # 06/11/2026: com o subconjunto livre, o ótimo PROVADO piorava ao
    # acrescentar unidade, o que é impossível quando o conjunto viável cresce.
    if pos_fixas is not None:
        pos = [p for p in pos_fixas if p < EA.n_positions(inst)]
    else:
        # A regra de seleção vive em `construct` — um conceito, um lugar.
        # Duplicá-la aqui era o que permitia o MIP e as heurísticas disputarem
        # conjuntos diferentes sem ninguém perceber.
        pos = candidatas_por_ganho(inst, units, horizon, max_pos,
                                   res_ref.a_r_m, **eval_kw)
    tempos = {(p, q): EA.move_time(inst, p, q, res_ref)
              for p in pos for q in pos if p != q}
    return pos, tempos


def _travessias_inseguras(inst: dict, pos: list[int], res_ref
                          ) -> dict[tuple[int, int], list[tuple[float, int]]]:
    """Para cada par (p,q), os pontos do caminho em que a unidade fica exposta.

    Devolve, por par, a lista de (tempo desde a partida de p, célula de fogo que
    torna aquele nó inseguro). A restrição (14) escreve-se então como

        t^b_p + tempo <= t^f_i + M(1 - ord[u,p,q])

    O caminho é o de menor tempo sobre G^r e está FIXO, logo `tempo` é constante
    e a restrição é linear. Sem isto o modelo resolve uma relaxação: medido, ele
    devolve planos que o avaliador rejeita em 3 de 5 instâncias reais e chega a
    provar otimalidade de solução inviável.
    """
    if res_ref.kind == "air" or res_ref.s_r_m <= 0 or not EA.has_res_net(inst):
        return {}
    fora: dict[tuple[int, int], list[tuple[float, int]]] = {}
    for p in pos:
        for q in pos:
            if p == q:
                continue
            expostos = _expostos(inst, p, q, res_ref)
            if expostos:
                fora[(p, q)] = expostos
    return fora


def _expostos(inst: dict, origem: int, q: int, res_ref
              ) -> list[tuple[float, int]]:
    """(tempo desde a partida de `origem`, célula que torna o nó inseguro) ao
    longo do caminho mínimo de `origem` a `q` em G^r. É o mesmo percurso que
    `ea_model._safety_violations` faz; o destino, posição de ataque, é isento."""
    caminho = EA.move_path(inst, origem, q)
    expostos: list[tuple[float, int]] = []
    t = 0.0
    for a, b in zip(caminho, caminho[1:]):
        t += EA.move_time(inst, a, b, res_ref)
        if b == q:          # o destino é posição de ataque: isento
            break
        for c in EA.covered_cells(inst, b, res_ref.s_r_m):
            expostos.append((t, int(c)))
    return expostos


def solve_ea_mip(
    inst: dict,
    units: Sequence[Unit],
    horizon: float = 360.0,
    *,
    max_pos: int = 12,
    pos_fixas=None,
    time_limit: float = 300.0,
    mip_gap: float = 0.0,
    solver: str = "auto",
    relax: bool = False,
    fix_x: dict[tuple[int, int], float] | None = None,
    fiel: bool = False,
    fix_seqs: dict[int, Sequence[int]] | None = None,
    sem_cortes: bool = False,
    verbose: bool = False,
    **eval_kw,
) -> dict:
    """Resolve o MIP de ataque estendido e devolve solução + limites.

    A solução é devolvida como `Plan` e RE-PONTUADA pelo avaliador comum: o MIP
    não pontua a si próprio, como nenhum outro método deste trabalho.

    fiel : False (PADRÃO) reproduz o modelo de todas as campanhas até
        01/12/2026, bit a bit. True escreve o que faltava para o modelo e o
        avaliador definirem o mesmo conjunto de planos (só SCIP).

        O PROBLEMA. Na Fase 3 de GCC118 o plano ótimo do solver foi rejeitado
        pelo avaliador em 2 de 8 instâncias (focos 46412 e 7290), e na escada
        da Fase 2 em 11 de 56 execuções. Relendo os dois lado a lado em
        01/12/2026, são cinco diferenças, não duas:
          1. falta a segurança na perna posto -> primeiro ataque (o avaliador
             a confere desde 27/09/2026);
          2. t^f só tem cota SUPERIOR: o solver pode declarar o fogo mais cedo
             e liberar a guarnição direta antes da hora;
          3. a segurança entre ataques é imposta a todo par p ANTES de q, mesmo
             com outro ataque entre eles, num caminho que a unidade não faz.
             Esta é a única das cinco que APERTA o modelo: com ela, o valor
             do exato não é, em rigor, limite inferior;
          4. o modelo só tem as células que queimam sem despacho; o avaliador
             prende a guarnição direta até o fogo chegar a TODA célula que ela
             cobre, mesmo depois de T ([EA] (21) vale para todo i de F^r);
          5. y >= 1 - t^f/T deixa t^f = T fora do queimado; o avaliador conta
             t^f <= T como queimado.
        A REGRA. Com `fiel`: (1) a perna posto -> p entra como em (17),
        desligada se p tem predecessor; (2) cada célula escolhe um arco de
        entrada s_ij (ou "só depois de L") e t^f_j >= t^f_i + tau_ij +
        atraso_i - M(1 - s_ij), o que faz de t^f o caminho mínimo com
        atrasos; (3) a segurança do par (p,q) só vale se q tem exatamente um
        predecessor a mais que p; (4) a chegada entra truncada em
        L = T + d^r, a partir da qual nenhuma resposta do avaliador muda:
        entram as células com b0 <= L, e a coberta além de L vale L;
        (5) y = 0 obriga t^f >= T + EPS_T.
        O QUE NÃO É. Não muda o avaliador. Não muda a rota, que continua o
        caminho mínimo. Duas unidades ainda podem atacar a mesma posição,
        como o avaliador permite e a representação das heurísticas não.
    fix_seqs : crava x e a ordem a partir de sequências {unidade: [posições]}.
        Existe para a conferência inversa: todo plano que o avaliador aceita
        tem de ser viável no modelo `fiel`, com o mesmo Z1.
    """
    if not HAS_SOLVER:
        raise RuntimeError("nenhum solver MIP: instale pyscipopt ou gurobipy")
    # "auto" prefere SCIP. Antes preferia Gurobi, e isso quebrava em silêncio
    # em qualquer instância real: a licença Gurobi disponível aqui é restrita a
    # 2000 variáveis / 2000 restrições, e um modelo com 12 posições já passa
    # disso (2537 restrições no foco 45587). O SCIP resolve o mesmo modelo sem
    # teto. Quem quiser Gurobi pede `solver="gurobi"` explicitamente.
    usa_gurobi = (solver == "gurobi") or (solver == "auto" and not _HAS_SCIP
                                          and _HAS_GUROBI)
    if relax and usa_gurobi:
        raise NotImplementedError(
            "relax=True só está implementado no SCIP. Recusar é melhor que "
            "devolver o ótimo INTEIRO rotulado como limite da relaxação.")
    if usa_gurobi and not _HAS_GUROBI:
        raise RuntimeError("gurobipy indisponível")
    if not usa_gurobi and not _HAS_SCIP:
        raise RuntimeError("pyscipopt indisponível")
    if (fiel or fix_seqs is not None) and usa_gurobi:
        raise NotImplementedError("fiel e fix_seqs só estão escritos no SCIP")

    units = list(units)
    res_ref = units[0].resource
    if fiel:
        # O modelo usa res_ref para cobertura, segurança e deslocamento de
        # TODAS as unidades; isso só é o avaliador se a frota for homogênea
        # nessas grandezas. Recusar é melhor que divergir em silêncio.
        for u in units:
            r = u.resource
            if (r.a_r_m, r.s_r_m, r.speed_mult, r.kind) != (
                    res_ref.a_r_m, res_ref.s_r_m, res_ref.speed_mult,
                    res_ref.kind):
                raise NotImplementedError("fiel exige raios e velocidade "
                                          "iguais em toda a frota")
            if not np.isfinite(r.t_fr) or r.d_r <= 0:
                raise NotImplementedError("fiel exige t_fr finito e d_r > 0")
    pos, tempos = _subrede(inst, units, horizon, max_pos, res_ref,
                           pos_fixas=pos_fixas, **eval_kw)
    if not pos:
        plan = Plan(units, {})
        r = evaluate(inst, plan, horizon, **eval_kw)
        return dict(plan=plan, res=r, status="sem_candidatas", gap=0.0,
                    dual_bound=r.Z1, runtime_s=0.0, n_pos=0,
                    solver="nenhum")

    n = inst["n_nodes"]
    w = np.asarray(inst["node_weight"], dtype=float)
    b0 = EA.free_arrival(inst)
    # Só os nós que o fogo alcança no horizonte entram no modelo: os demais não
    # queimam em cenário algum e só engordariam a formulação.
    # Com `fiel`, a chegada entra TRUNCADA em L = T + d^r: t'_j = min(t^f_j, L).
    # Acima de L nenhuma resposta do avaliador muda -- a célula não queima, a
    # guarnição direta que esperasse por ela já não faria outro ataque, e a
    # janela do indireto (chegada <= T, mais d^r) acaba antes. Por isso só
    # entram as células com b0 <= L, e as cobertas além disso valem L.
    # MEDIDO em 01/12/2026, foco 53462, plano vazio cravado: sem truncar
    # (todas as alcançáveis, b0 até 9.071 min, big-M ~1,5e4), 8 s e 206 nós
    # só para refazer o caminho mínimo.
    L = horizon + max(u.resource.d_r for u in units)
    N_f = ([i for i in range(n) if b0[i] <= L] if fiel
           else [i for i in range(n) if b0[i] <= horizon])
    Nset = set(N_f)
    A_f = [(i, j, t) for (i, j, t) in inst["fire_arcs"]
           if i in Nset and j in Nset]
    cobertura = {p: [int(c) for c in EA.covered_cells(inst, p, res_ref.a_r_m)
                     if (np.isfinite(b0[int(c)]) if fiel else int(c) in Nset)]
                 for p in pos}
    UB = L if fiel else float(sum(t for _, _, t in A_f)) + horizon
    inseguras = _travessias_inseguras(inst, pos, res_ref)     # (17)
    primeira = {}
    if fiel and res_ref.kind != "air" and res_ref.s_r_m > 0 \
            and EA.has_res_net(inst):
        for u in units:
            sp = inst.get("station_pos", {}).get(int(u.station_id))
            if sp is not None:
                primeira[u.idx] = {p: _expostos(inst, sp, p, res_ref)
                                   for p in pos}
    if fix_seqs is not None:
        fora = {p for s in fix_seqs.values() for p in s} - set(pos)
        if fora:
            raise ValueError("fix_seqs usa posições fora do modelo: %s"
                             % sorted(fora))

    t_ini = time.perf_counter()
    out = None
    if usa_gurobi:
        try:
            out = _resolve_gurobi(inst, units, pos, tempos, N_f, A_f,
                                  cobertura, w, horizon, UB, time_limit,
                                  mip_gap, verbose, inseguras)
        except Exception as exc:
            # Falha típica: a licença restrita do Gurobi limita o TAMANHO do
            # modelo, e o de ataque estendido estoura já em instâncias
            # pequenas. O SCIP é open source e não tem esse teto, então a
            # âncora de otimalidade não se perde por questão de licença.
            if solver == "gurobi" or not _HAS_SCIP:
                raise
            if verbose:
                print(f"[mip_ea] Gurobi indisponível ({exc}); usando SCIP.")
    if out is None:
        out = _resolve_scip(inst, units, pos, tempos, N_f, A_f, cobertura,
                            w, horizon, UB, time_limit, mip_gap, verbose,
                            inseguras, relax=relax, fix_x=fix_x,
                            fiel=(b0 if fiel else None),
                            primeira=primeira, fix_seqs=fix_seqs,
                            sem_cortes=sem_cortes)
    runtime = time.perf_counter() - t_ini

    plan = Plan.from_sequences(units, out["seqs"])
    r = evaluate(inst, plan, horizon, **eval_kw)
    return dict(plan=plan, res=r, status=out["status"], gap=out["gap"],
                dual_bound=out["dual_bound"], runtime_s=runtime,
                n_pos=len(pos), solver=out["solver"], pos=pos,
                n_vars=out.get("n_vars"), n_cons=out.get("n_cons"),
                x_vals=out.get("x_vals"), obj=out.get("obj"),
                nos=out.get("nos"), cortes_aplicados=out.get("cortes_aplicados"),
                raiz_dual=out.get("raiz_dual"))


# ── Gurobi ────────────────────────────────────────────────────────────────────
def _resolve_gurobi(inst, units, pos, tempos, N_f, A_f, cobertura, w,
                    T, UB, time_limit, mip_gap, verbose, inseguras=None):
    m = gp.Model("EA")
    m.Params.OutputFlag = 1 if verbose else 0
    m.Params.TimeLimit = time_limit
    if mip_gap > 0:
        m.Params.MIPGap = mip_gap

    U = [u.idx for u in units]
    res = {u.idx: u.resource for u in units}
    M = UB + T

    tf = m.addVars(N_f, lb=0.0, ub=UB, name="tf")
    y = m.addVars(N_f, vtype=GRB.BINARY, name="y")
    z = m.addVars(U, vtype=GRB.BINARY, name="z")
    x = m.addVars(U, pos, vtype=GRB.BINARY, name="x")
    ordem = m.addVars([(u, p, q) for u in U for p in pos for q in pos
                       if p != q], vtype=GRB.BINARY, name="ord")
    ta = m.addVars(U, pos, lb=0.0, ub=M, name="ta")
    tb = m.addVars(U, pos, lb=0.0, ub=M, name="tb")

    for i in inst["foci"]:
        if i in tf:
            m.addConstr(tf[i] == 0.0)                               # (2)

    # (16) propagação com atraso por cobertura
    cobre = {i: [(u, p) for u in U for p in pos if i in cobertura[p]]
             for i in N_f}
    for (i, j, t) in A_f:
        atraso = gp.quicksum(
            (res[u].t_fr if np.isfinite(res[u].t_fr) else UB) * x[u, p]
            for (u, p) in cobre[i])
        m.addConstr(tf[j] <= tf[i] + t + atraso)

    for i in N_f:
        m.addConstr(y[i] >= 1 - tf[i] / T)          # Seção 5 de [EA]

    for u in U:
        r = res[u]
        m.addConstr(gp.quicksum(x[u, p] for p in pos) <= r.g_r)   # (10)
        for p in pos:
            m.addConstr(x[u, p] <= z[u])                            # (9)
            # (13) primeira perna: do posto, após o preparo
            t1 = float(inst["travel_pos"][(u_station(units, u), p)]) \
                if EA.has_res_net(inst) else float(inst["travel"][(u_station(units, u), p)])
            # BUG CORRIGIDO EM 26/09/2026 — o piso valia INCONDICIONALMENTE.
            # Uma unidade em posto distante recebia ta >= n^r + viagem para
            # posicoes que NUNCA ataca; a janela (22), que deveria estar
            # desligada por x=0, usa T=360 como big-M e nao conseguia absorver
            # um ta de 900+ min. Resultado: modelo INFACTIVEL na origem, com o
            # presolve do SCIP detectando antes de ramificar. Medido no foco
            # 53462: so os postos 68 e 70 sobreviviam, e o 70 por 14,9 min.
            # Em [EA] nao existe esse piso — os tempos de chegada se ligam
            # apenas pela (13), relaxada pela variavel de arco. O termo
            # -M(1-x) restaura esse comportamento: o piso so vale onde a
            # unidade de fato ataca.
            m.addConstr(ta[u, p] >= r.n_r + t1
                        - M * gp.quicksum(ordem[u, q, p] for q in pos if q != p)
                        - M * (1 - x[u, p]))
            # (19) fica pelo menos a duração do ataque
            m.addConstr(tb[u, p] >= ta[u, p] + r.d_r - M * (1 - x[u, p]))
            for i in cobertura[p]:
                if r.attack == "direct":
                    m.addConstr(ta[u, p] <= tf[i] + T * (1 - x[u, p]))      # (20)
                    m.addConstr(tb[u, p] >= tf[i] + r.d_r
                                - T * (1 - x[u, p]))                        # (21)
                else:
                    m.addConstr(ta[u, p] + r.d_r <= tf[i]
                                + T * (1 - x[u, p]))                        # (22)
                    m.addConstr(tb[u, p] <= tf[i] + T * (1 - x[u, p]))       # (23)
            m.addConstr(ta[u, p] <= T + M * (1 - x[u, p]))          # horizonte
        for p in pos:
            for q in pos:
                if p == q:
                    continue
                m.addConstr(ordem[u, p, q] <= x[u, p])
                m.addConstr(ordem[u, p, q] <= x[u, q])
                # (13) encadeamento entre posições sucessivas
                m.addConstr(ta[u, q] >= tb[u, p] + tempos[(p, q)]
                            - M * (1 - ordem[u, p, q]))
                # (17) segurança nos nós intermediários do percurso
                for dt_no, cel in (inseguras or {}).get((p, q), ()):
                    if cel in tf:
                        m.addConstr(tb[u, p] + dt_no
                                    <= tf[cel] + M * (1 - ordem[u, p, q]))
        for p in pos:
            for q in pos:
                if p < q:               # ordem total entre os ataques da rota
                    m.addConstr(ordem[u, p, q] + ordem[u, q, p]
                                >= x[u, p] + x[u, q] - 1)

    Z1 = gp.quicksum(w[i] * y[i] for i in N_f)
    Z3 = gp.quicksum(res[u].c_r * z[u] for u in U)
    Z4 = gp.quicksum(tb[u, p] for u in U for p in pos)

    m.setObjective(Z1, GRB.MINIMIZE)
    # Tamanho medido ANTES de otimizar: a licenca restrita recusa no optimize,
    # e a Fase 2 do GCC118 pede exatamente n de variaveis e restricoes.
    m.update()
    porte = dict(n_vars=m.NumVars, n_cons=m.NumConstrs)
    m.optimize()
    if m.SolCount == 0:
        return dict(seqs={}, status=f"gurobi:{m.Status}", gap=None,
                    dual_bound=None, solver="gurobi", **porte)
    z1 = m.ObjVal
    gap = m.MIPGap
    db = m.ObjBound
    for obj in (Z3, Z4):                # estágios lexicográficos seguintes
        m.addConstr(Z1 <= z1 + 1e-6 * max(1.0, abs(z1)))
        m.setObjective(obj, GRB.MINIMIZE)
        m.Params.TimeLimit = max(1.0, time_limit / 4)
        m.optimize()
        if m.SolCount == 0:
            break

    seqs: dict[int, list[int]] = {}
    for u in U:
        atacadas = [p for p in pos if x[u, p].X > 0.5]
        if atacadas:
            seqs[u] = sorted(atacadas, key=lambda p: ta[u, p].X)
    return dict(seqs=seqs, status=f"gurobi:{m.Status}", gap=gap,
                dual_bound=db, solver="gurobi", **porte)


def u_station(units, u_idx: int) -> int:
    for u in units:
        if u.idx == u_idx:
            return int(u.station_id)
    raise KeyError(u_idx)


# ── SCIP ──────────────────────────────────────────────────────────────────────
EPS_T = 0.01   # [min] com `fiel`, t^f <= T conta como queimado (o avaliador usa <=)


def _t1(inst, sid: int, p: int) -> float:
    return (float(inst["travel_pos"][(sid, p)]) if EA.has_res_net(inst)
            else float(inst["travel"][(sid, p)]))


def _resolve_scip(inst, units, pos, tempos, N_f, A_f, cobertura, w,
                  T, UB, time_limit, mip_gap, verbose, inseguras=None,
                  relax=False, fix_x=None, fiel=False, primeira=None,
                  fix_seqs=None, sem_cortes=False):
    from pyscipopt import SCIP_PARAMSETTING, Model, quicksum

    m = Model("EA")
    if not verbose:
        m.hideOutput()
    m.setParam("limits/time", float(time_limit))
    if sem_cortes:
        # desliga os separadores de planos de corte (não o presolve nem a
        # propagação): mede quanto os cortes fazem pelo Branch & Bound
        m.setSeparating(SCIP_PARAMSETTING.OFF)
    if mip_gap > 0:
        m.setParam("limits/gap", float(mip_gap))

    U = [u.idx for u in units]
    res = {u.idx: u.resource for u in units}
    M = UB + T
    b0 = fiel                       # com `fiel`, o vetor da chegada sem despacho
    fiel = fiel is not None
    if fiel:
        # Com `fiel`, UB é o teto L da chegada truncada. t^b chega a L + d^r e
        # a perna do posto passa de L + T (postos a 900+ min existem): o big-M
        # cobre os dois, ou uma restrição "desligada" ainda morde.
        M = (UB + T + max(r.d_r for r in res.values())
             + max(tempos.values(), default=0.0)
             + max((_t1(inst, u_station(units, u), p) for u in U for p in pos),
                   default=0.0))

    # `relax=True` troca binária por contínua em [0,1]: é a RELAXAÇÃO LINEAR,
    # cujo ótimo é o limite dual da raiz. A distância entre ele e o ótimo
    # inteiro é o gap de integralidade — a razão pela qual o Branch & Bound
    # precisa ramificar, e o diagnóstico de por que um degrau não fecha.
    tipo = "C" if relax else "B"
    binaria = dict(vtype=tipo, lb=0.0, ub=1.0)

    if fiel:
        # t' em [b0, L]: atraso só adia, e acima de L a chegada é truncada
        tf = {i: m.addVar(lb=float(b0[i]), ub=UB, name=f"tf{i}") for i in N_f}
        queimaveis = [i for i in N_f if b0[i] <= T]
    else:
        tf = {i: m.addVar(lb=0.0, ub=UB, name=f"tf{i}") for i in N_f}
        queimaveis = N_f
    y = {i: m.addVar(name=f"y{i}", **binaria) for i in queimaveis}

    def tfx(c):
        """t^f da célula coberta; com `fiel`, a que fica além de L vale L."""
        return tf[c] if c in tf else UB
    z = {u: m.addVar(name=f"z{u}", **binaria) for u in U}
    x = {(u, p): m.addVar(**binaria) for u in U for p in pos}
    ordem = {(u, p, q): m.addVar(**binaria)
             for u in U for p in pos for q in pos if p != q}
    ta = {(u, p): m.addVar(lb=0.0, ub=M) for u in U for p in pos}
    tb = {(u, p): m.addVar(lb=0.0, ub=M) for u in U for p in pos}

    for i in inst["foci"]:
        if i in tf:
            m.addCons(tf[i] == 0.0)
    cobre = {i: [(u, p) for u in U for p in pos if i in cobertura[p]]
             for i in N_f}
    for (i, j, t) in A_f:
        m.addCons(tf[j] <= tf[i] + t + quicksum(
            (res[u].t_fr if np.isfinite(res[u].t_fr) else UB) * x[u, p]
            for (u, p) in cobre[i]))
    if fiel:
        # (2) cota INFERIOR: cada célula que não é foco escolhe por onde o
        # fogo chega -- um arco de entrada, ou "só depois de L". Com a cota
        # superior acima, t'_j = min(L, min_i t'_i + tau_ij + atraso_i), que
        # é o Dijkstra com atrasos de `ea_model.arrival`, truncado em L. Arco
        # com b0_i + tau > L nunca dá o mínimo abaixo de L e fica de fora.
        focos = {int(f) for f in inst["foci"]}
        entra: dict[int, list[tuple[int, float]]] = {j: [] for j in N_f}
        for (i, j, t) in A_f:
            if np.isfinite(t) and b0[i] + t <= UB:
                entra[j].append((i, float(t)))
        for j in N_f:
            if j in focos:
                continue
            s = [m.addVar(name=f"s{i}_{j}", **binaria) for i, _ in entra[j]]
            s_L = m.addVar(name=f"sL_{j}", **binaria)
            m.addCons(quicksum(s) + s_L == 1)
            m.addCons(tf[j] >= UB - (UB - float(b0[j])) * (1 - s_L))
            for (i, t), sv in zip(entra[j], s):
                atraso_max = sum(res[u].t_fr for (u, _) in cobre[i])
                m.addCons(tf[j] >= tf[i] + t + quicksum(
                    res[u].t_fr * x[u, p] for (u, p) in cobre[i])
                    - (UB + t + atraso_max - float(b0[j])) * (1 - sv))
        # (5) queima se t' <= T: y = 0 obriga t' >= T + EPS_T
        for i in queimaveis:
            m.addCons(tf[i] >= float(b0[i])
                      + (T + EPS_T - float(b0[i])) * (1 - y[i]))
    else:
        for i in N_f:
            m.addCons(y[i] >= 1 - tf[i] / T)

    def pred(u, p):
        """Quantos ataques de u vêm antes de p (a ordem é transitiva)."""
        return quicksum(ordem[u, q, p] for q in pos if q != p)

    for u in U:
        r = res[u]
        m.addCons(quicksum(x[u, p] for p in pos) <= r.g_r)
        sid = u_station(units, u)
        for p in pos:
            m.addCons(x[u, p] <= z[u])
            t1 = float(inst["travel_pos"][(sid, p)]) if EA.has_res_net(inst) \
                else float(inst["travel"][(sid, p)])
            # BUG CORRIGIDO EM 26/09/2026 — o piso valia INCONDICIONALMENTE.
            # Uma unidade em posto distante recebia ta >= n^r + viagem para
            # posicoes que NUNCA ataca; a janela (22), que deveria estar
            # desligada por x=0, usa T=360 como big-M e nao conseguia absorver
            # um ta de 900+ min. Resultado: modelo INFACTIVEL na origem, com o
            # presolve do SCIP detectando antes de ramificar. Medido no foco
            # 53462: so os postos 68 e 70 sobreviviam, e o 70 por 14,9 min.
            # Em [EA] nao existe esse piso — os tempos de chegada se ligam
            # apenas pela (13), relaxada pela variavel de arco. O termo
            # -M(1-x) restaura esse comportamento: o piso so vale onde a
            # unidade de fato ataca.
            m.addCons(ta[u, p] >= r.n_r + t1
                      - M * quicksum(ordem[u, q, p] for q in pos if q != p)
                      - M * (1 - x[u, p]))
            # (1) segurança da perna posto -> p, só se p é o primeiro ataque.
            # A unidade sai do posto em n^r, como no avaliador.
            for dt_no, cel in (primeira or {}).get(u, {}).get(p, ()):
                if cel in tf:
                    m.addCons(r.n_r + dt_no <= tf[cel] + M * pred(u, p)
                              + M * (1 - x[u, p]))
            m.addCons(tb[u, p] >= ta[u, p] + r.d_r - M * (1 - x[u, p]))
            for i in cobertura[p]:
                if r.attack == "direct":
                    m.addCons(ta[u, p] <= tfx(i) + T * (1 - x[u, p]))
                    m.addCons(tb[u, p] >= tfx(i) + r.d_r - T * (1 - x[u, p]))
                else:
                    m.addCons(ta[u, p] + r.d_r <= tfx(i) + T * (1 - x[u, p]))
                    m.addCons(tb[u, p] <= tfx(i) + T * (1 - x[u, p]))
            m.addCons(ta[u, p] <= T + M * (1 - x[u, p]))
        for p in pos:
            for q in pos:
                if p == q:
                    continue
                m.addCons(ordem[u, p, q] <= x[u, p])
                m.addCons(ordem[u, p, q] <= x[u, q])
                m.addCons(ta[u, q] >= tb[u, p] + tempos[(p, q)]
                          - M * (1 - ordem[u, p, q]))
                for dt_no, cel in (inseguras or {}).get((p, q), ()):
                    if cel in tf:
                        if fiel:
                            # (3) só entre ataques CONSECUTIVOS: com ordem=1,
                            # pred(q) - pred(p) - 1 é 0 se não há ataque entre
                            # eles e >= 1 se há. Com ordem=0 o termo vale no
                            # mínimo -g^r, e (g^r+1)M o compensa.
                            folga = ((r.g_r + 1) * M * (1 - ordem[u, p, q])
                                     + M * (pred(u, q) - pred(u, p) - 1))
                        else:
                            folga = M * (1 - ordem[u, p, q])
                        m.addCons(tb[u, p] + dt_no <= tf[cel] + folga)
        for p in pos:
            for q in pos:
                if p < q:
                    m.addCons(ordem[u, p, q] + ordem[u, q, p]
                              >= x[u, p] + x[u, q] - 1)

    # `fix_x` crava valores de x, projetando o modelo sobre poucas variaveis
    # de decisao. E o que torna possivel desenhar o metodo grafico sobre uma
    # instancia REAL, em vez de sobre um exemplo inventado.
    for (uu, pp), val in (fix_x or {}).items():
        if (uu, pp) in x:
            m.addCons(x[uu, pp] == float(val))
    if fix_seqs is not None:
        for uu in U:
            seq = [int(p) for p in fix_seqs.get(uu, [])]
            k = {p: i for i, p in enumerate(seq)}
            for pp in pos:
                m.addCons(x[uu, pp] == (1.0 if pp in k else 0.0))
                for qq in pos:
                    if qq != pp:
                        antes = pp in k and qq in k and k[pp] < k[qq]
                        m.addCons(ordem[uu, pp, qq] == (1.0 if antes else 0.0))

    m.setObjective(quicksum(w[i] * y[i] for i in queimaveis), "minimize")
    porte = dict(n_vars=m.getNVars(), n_cons=m.getNConss())
    m.optimize()
    porte["nos"] = int(m.getNTotalNodes())
    # Estatísticas de corte e de raiz só existem depois do presolve; quando o
    # limite de tempo acaba antes, ou o presolve resolve tudo, o SCIP devolve
    # erro ou o seu infinito (1e20). Medido em 01/12/2026: 4 de 8 instâncias
    # do regime A fecham sem nó raiz com LP, e a "raiz" vinha 1e20.
    em_solucao = m.getStage() >= 9          # SCIP_STAGE_SOLVING
    porte["cortes_aplicados"] = int(m.getNCutsApplied()) if em_solucao else None
    rd = float(m.getDualboundRoot()) if em_solucao else float("inf")
    porte["raiz_dual"] = rd if abs(rd) < 1e19 else None
    if m.getNSols() == 0:
        return dict(seqs={}, status=m.getStatus(), gap=None,
                    dual_bound=None, solver="scip", **porte)
    gap = m.getGap()
    db = m.getDualbound()
    porte["x_vals"] = {(uu, pp): float(m.getVal(x[uu, pp]))
                       for uu in U for pp in pos}
    porte["obj"] = float(m.getObjVal())
    seqs: dict[int, list[int]] = {}
    for u in U:
        atacadas = [p for p in pos if m.getVal(x[u, p]) > 0.5]
        if atacadas:
            seqs[u] = sorted(atacadas, key=lambda p: m.getVal(ta[u, p]))
    return dict(seqs=seqs, status=m.getStatus(),
                gap=None if not np.isfinite(gap) else gap,
                dual_bound=None if not np.isfinite(db) else db,
                solver="scip", **porte)


if __name__ == "__main__":
    print(f"mip_ea: T15 — MIP de ataque estendido. "
          f"SCIP={_HAS_SCIP} Gurobi={_HAS_GUROBI}")
