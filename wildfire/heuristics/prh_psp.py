#!/usr/bin/env python3
"""
prh_psp.py — a PRH de Alvelos et al. (Networks 86(1):80-102, 2025) COM o
subproblema de posicionamento resolvido por MIP, como no artigo.

POR QUE ESTE MÓDULO EXISTE, SE JÁ HÁ `prh.py`
    `prh.py` substitui o MIP de posicionamento por uma ordenação das posições
    pelo GANHO MARGINAL de cada uma isolada. Medido em 27/09: essa troca faz a
    PRH ficar estatisticamente indistinguível da gulosa (Holm = 0,644) — na
    prática viraram o mesmo algoritmo, e a "referência de literatura" deixou de
    referenciar coisa alguma.

    A diferença que pesa não é o múltiplo ataque: é a perda da otimização
    CONJUNTA. O MIP escolhe o CONJUNTO de posições considerando a interação
    entre elas; duas posições individualmente fracas que juntas cortam o
    corredor principal, ele acha e a ordenação não.

O ALGORITMO, como no artigo (Algoritmo 1, p. 8)
    repete
        1. resolve o PSP (MIP)                    -> posições de ataque
        2. recalcula os tempos de chegada do fogo
        3. para cada posição, verifica se há rota viável até ela
           se não há: REMOVE a posição do MIP e volta ao passo 1
    até haver rota viável para todas

    O PSP é pequeno porque "trata os recursos terrestres como aéreos": sem
    variáveis de rota, sem índice de unidade. Medido nas nossas instâncias:
    362 a 504 variáveis, contra 17.997 a 65.922 do modelo completo.

╔══════════════════════════════════════════════════════════════════════════╗
║ DIVERGÊNCIA DECLARADA — O ATRASO DO FOGO                                 ║
║                                                                          ║
║ O PSP publicado usa Δ = T como atraso, o que equivale a BLOQUEIO: "the    ║
║ evaluation instant of the number of burned nodes, T, can be used as the   ║
║ fire delay implied by the presence of the resource, assuring nodes with   ║
║ incoming arcs from nodes with suppression will not burn within T".        ║
║                                                                          ║
║ AQUI USA-SE `t^fr` DO RECURSO — 180 min pela Tab. 2 de [EA] — e NÃO o     ║
║ bloqueio.                                                                ║
║                                                                          ║
║ Razão: todos os demais métodos deste trabalho competem sob 180 min. Dar   ║
║ bloqueio só à PRH a faria jogar com regra diferente, e a comparação       ║
║ deixaria de ser entre métodos. A fidelidade que se escolhe preservar é a  ║
║ do ALGORITMO (MIP de posicionamento + laço de roteamento), não a do       ║
║ parâmetro.                                                               ║
║                                                                          ║
║ Consequência: os números desta PRH NÃO são comparáveis aos publicados em  ║
║ Alvelos et al. (2025), que rodam sob bloqueio e horizonte de 90 min. Isso ║
║ tem de constar no artigo.                                                ║
║                                                                          ║
║ Para reproduzir o regime do artigo, passe `bloqueio=True`.                ║
╚══════════════════════════════════════════════════════════════════════════╝

Uso:
    from wildfire.heuristics.prh_psp import solve_prh_psp
    plan, res = solve_prh_psp(inst, units, horizon=360.0)
"""
from __future__ import annotations

import numpy as np

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import EvalResult, Plan, Unit, evaluate
from wildfire.heuristics.ea.construct import candidatas, greedy_regret
from wildfire.heuristics.ea.solution import decode, melhor_que

try:
    import pyscipopt
    _HAS_SCIP = True
except Exception:                                   # pragma: no cover
    _HAS_SCIP = False


def _viagem_do_posto(inst: dict, u: Unit, p: int) -> float:
    """Tempo do posto da unidade `u` até a posição `p` [min].

    O PROBLEMA
        Até 30/11/2026 o PSP e a atribuição chamavam
        `EA.move_time(inst, u.station_id, p, ...)`. `move_time` espera DUAS
        POSIÇÕES de G^r, e o número do posto não é uma posição: o caminho
        mínimo partia do nó de G^r cujo índice coincidia com o do posto. Na
        maioria das instâncias o índice existia e o erro passava calado;
        na 49ª da campanha A2 o posto 54 numa malha de 40 nós deu IndexError.
        As 96 linhas gravadas até ali usaram tempos de viagem errados.
    A REGRA
        A primeira perna é a do avaliador: `EA._first_leg_min`, a tabela
        posto -> posição (`travel_pos`). Um conceito, um lugar.
    """
    return EA._first_leg_min(inst, u, p)


def _h_chegada(inst: dict, units: list[Unit], p: int) -> float:
    """Menor instante em que alguma unidade pode começar a atacar em `p`:
    preparo n^r mais a viagem desde o posto (cota h_k do PSP)."""
    return min(u.resource.n_r + _viagem_do_posto(inst, u, p) for u in units)


def alcancaveis(inst: dict, units: list[Unit], horizon: float,
                a_r_m: float, **eval_kw) -> list[int]:
    """Posições que ALGUMA unidade consegue atacar sozinha, pelo avaliador.

    POR QUE ISTO É NECESSÁRIO
        A restrição do PSP "chegar antes do fogo" é `h_k x_k <= t^f_i`, com
        `t^f_i` VARIÁVEL. Atacar em `k` atrasa o fogo, o que aumenta `t^f_i`, o
        que afrouxa a própria restrição: ela se auto-satisfaz.

        Em [IA] isso quase não morde — horizonte de 90 min e guarnições que
        alcançam o alvo em 15. Aqui os tempos de viagem são da ordem do
        horizonte inteiro, e o PSP passa a escolher posições que NENHUMA
        guarnição alcança. Medido no foco 57295: das 3 posições escolhidas,
        3 eram inalcançáveis, e a melhor atribuição possível (enumeração
        exaustiva) entregava o mesmo que não despachar ninguém.

        Filtrar antes, pelo avaliador comum, quebra a circularidade sem tocar
        na formulação.
    """
    ok = []
    for p in candidatas(inst, horizon, a_r_m):
        for u in units:
            d = decode(inst, units, {u.idx: [p]}, horizon, **eval_kw)
            if d.res.feasible and not d.dropped:
                ok.append(p)
                break
    return ok


def _psp(inst: dict, units: list[Unit], horizon: float, proibidas: set[int],
         a_r_m: float, bloqueio: bool, tempo_limite: float,
         pool: list[int] | None = None) -> tuple[list[int], str]:
    """Subproblema de POSICIONAMENTO: quais posições atacar.

    Trata as guarnições como aéreas — chega-se direto à posição, sem vigiar o
    trajeto. É o que remove as variáveis de rota e torna o modelo pequeno.

    `proibidas` são posições que o roteamento já provou inalcançáveis; elas
    saem do modelo, que é o passo "Remove x^r_k from MIP_cur" do Algoritmo 1.
    """
    from pyscipopt import Model, quicksum

    N_f = list(range(inst["n_nodes"]))
    w = np.asarray(inst["node_weight"], dtype=float)
    arcos = [(int(i), int(j), float(t)) for (i, j, t) in inst["fire_arcs"]]
    fonte = candidatas(inst, horizon, a_r_m) if pool is None else pool
    pos = [p for p in fonte if p not in proibidas]
    if not pos:
        return [], "sem posições"

    # cobertura F^r_i vista dos dois lados
    cobre_de = {p: [int(c) for c in EA.covered_cells(inst, p, a_r_m)]
                for p in pos}
    cobre_i: dict[int, list[int]] = {i: [] for i in N_f}
    for p, cels in cobre_de.items():
        for c in cels:
            cobre_i[c].append(p)

    UB = float(sum(t for _i, _j, t in arcos)) + horizon
    # Atraso: t^fr do recurso (180 min, Tab. 2) ou bloqueio (Δ = T), conforme
    # a divergência declarada no cabeçalho.
    t_fr = {}
    for p in pos:
        atrasos = [u.resource.t_fr for u in units]
        d = min(a for a in atrasos if np.isfinite(a)) if any(
            np.isfinite(a) for a in atrasos) else UB
        t_fr[p] = UB if bloqueio else d

    m = Model("PSP")
    m.hideOutput()
    m.setParam("limits/time", float(tempo_limite))
    tf = {i: m.addVar(lb=0.0, ub=UB, name=f"tf{i}") for i in N_f}
    y = {i: m.addVar(vtype="B", name=f"y{i}") for i in N_f}
    x = {p: m.addVar(vtype="B", name=f"x{p}") for p in pos}

    for i in inst["foci"]:
        if int(i) in tf:
            m.addCons(tf[int(i)] == 0.0)
    for (i, j, t) in arcos:
        m.addCons(tf[j] <= tf[i] + t
                  + quicksum(t_fr[p] * x[p] for p in cobre_i[i]))
    for i in N_f:
        m.addCons(y[i] >= 1 - tf[i] / horizon)

    # teto de posições: g^r por unidade, somado sobre a frota
    m.addCons(quicksum(x.values()) <= sum(u.resource.g_r for u in units))

    # "chegar antes do fogo": h_k x_k <= t^f_i, com h_k o menor tempo direto
    # desde alguma base. É a hipótese aérea — trajeto não vigiado.
    for p in pos:
        # n^r + viagem, nao so viagem: o preparo e 30 min no ataque direto
        # (Tab. 2 de [EA]) e ignora-lo torna o PSP otimista em meia hora,
        # fazendo-o escolher posicoes que nenhuma guarnicao alcanca a tempo.
        h = _h_chegada(inst, units, p)
        for c in cobre_de[p]:
            m.addCons(h * x[p] <= tf[c] + UB * (1 - x[p]))

    m.setObjective(quicksum(w[i] * y[i] for i in N_f), "minimize")
    m.optimize()
    if m.getNSols() == 0:
        return [], m.getStatus()
    return [p for p in pos if m.getVal(x[p]) > 0.5], m.getStatus()


def _atribui(inst: dict, units: list[Unit], posicoes: list[int],
             horizon: float) -> dict[int, list[int]]:
    """Associa cada posição a uma unidade — passo "each attack position is
    associated with a unit" do artigo.

    Critério: a unidade que chega mais cedo e ainda tem teto `g^r`. Empate
    resolvido pela ordem das unidades, para ser determinístico.
    """
    rotas: dict[int, list[int]] = {u.idx: [] for u in units}
    por_urgencia = sorted(posicoes, key=lambda p: min(
        _viagem_do_posto(inst, u, p) for u in units))
    for p in por_urgencia:
        cand = [u for u in units if len(rotas[u.idx]) < u.resource.g_r]
        if not cand:
            break
        melhor = min(cand, key=lambda u: (_viagem_do_posto(inst, u, p), u.idx))
        rotas[melhor.idx].append(p)
    return {k: v for k, v in rotas.items() if v}


def _irrecuperaveis(inst: dict, units: list[Unit], pos: list[int],
                    horizon: float, eval_kw: dict) -> set[int]:
    """Posições sem rota viável NEM SOZINHAS — as únicas que o artigo remove.

    "If the problem is infeasible, the variable x^r_k is removed from the PSP
    of the next iteration." O critério é a inexistência de caminho até k, não
    o fato de aquela atribuição ter dado errado.
    """
    ruins: set[int] = set()
    for p in pos:
        alcancavel = False
        for u in units:
            d = decode(inst, units, {u.idx: [p]}, horizon, **eval_kw)
            if d.res.feasible and not d.dropped:
                alcancavel = True
                break
        if not alcancavel:
            ruins.add(p)
    return ruins


def solve_prh_psp(
    inst: dict,
    units: list[Unit],
    horizon: float = 360.0,
    *,
    a_r_m: float | None = None,
    bloqueio: bool = False,
    tempo_limite: float = 30.0,
    max_iter: int = 40,
    **eval_kw,
) -> tuple[Plan, EvalResult]:
    """PRH fiel: MIP de posicionamento em laço com a verificação de rota.

    Devolve o plano e a avaliação pelo avaliador COMUM — como todo método
    deste trabalho, a PRH não pontua a si mesma.
    """
    if not _HAS_SCIP:
        raise RuntimeError("prh_psp exige pyscipopt")
    if a_r_m is None:
        a_r_m = float(inst["params"].get("ea_attack_radius_m", 1000.0))

    vazio = Plan(units, {})
    melhor = (vazio, evaluate(inst, vazio, horizon, **eval_kw))
    proibidas: set[int] = set()

    # Só posições que alguma guarnição alcança de fato. Ver `alcancaveis`.
    pool = alcancaveis(inst, units, horizon, a_r_m, **eval_kw)
    if not pool:
        return melhor
    for _ in range(max_iter):
        pos, _st = _psp(inst, units, horizon, proibidas, a_r_m, bloqueio,
                        tempo_limite, pool=pool)
        if not pos:
            break
        # ROTEAMENTO (RSP): o PSP decidiu ONDE; o decodificador decide QUEM vai
        # a cada posicao e remove o que nao couber no tempo. As restricoes de
        # [EA] vivem num lugar so (`ea/solution.py`), entao o roteamento aqui
        # nao reimplementa nenhuma delas.
        dec = decode(inst, units, _atribui(inst, units, pos, horizon),
                     horizon, **eval_kw)

        if melhor_que(dec.res, melhor[1]):
            melhor = (dec.plan, dec.res)
        if not dec.dropped:
            break                      # nada foi reprovado: é a solução da PRH

        # BANIR SÓ O QUE É IRRECUPERÁVEL. Bug corrigido em 27/09: a versão
        # anterior banía toda posição que o decodificador removesse, inclusive
        # as que só falhavam por causa da SEQUÊNCIA em que foram atribuídas.
        # Medido no foco 57295: o PSP escolhia posições que davam Z1=131 e o
        # laço as destruía até 432, pior que a construtiva (329). Uma posição
        # só sai do MIP quando NÃO HÁ rota viável até ela nem sozinha — que é
        # o critério do artigo ("if no path from l^r to k").
        novas = _irrecuperaveis(inst, units, pos, horizon,
                                eval_kw) - proibidas
        if not novas:
            break
        proibidas |= novas
    return melhor


if __name__ == "__main__":
    print("prh_psp: PRH com subproblema de posicionamento por MIP. "
          "solve_prh_psp(inst, units, horizon) -> (Plan, EvalResult)")
