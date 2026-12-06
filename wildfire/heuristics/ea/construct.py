#!/usr/bin/env python3
"""
construct.py — T11: construtivas para o ataque estendido.

  greedy_regret  — gulosa com critério de ARREPENDIMENTO (regret-k)
  greedy_best    — gulosa pura de melhor inserção (caso k=1, para comparação)
  randomized     — construção randomizada por lista restrita (RCL), base do GRASP

O REGRET NO ATAQUE ESTENDIDO
    A gulosa pura insere a candidata de melhor inserção imediata. O regret olha
    o custo de ADIAR: para cada candidata, compara sua melhor inserção com as
    k−1 seguintes; se a melhor for muito superior às alternativas, deixar de
    usá-la agora custa caro, e ela ganha prioridade.

    No ataque INICIAL — uma posição por unidade — esse critério quase não tem o
    que decidir, e por isso a regret havia sido removida deste trabalho. No
    ataque ESTENDIDO cada unidade tem uma SEQUÊNCIA, e a mesma posição pode ser
    inserida em pontos diferentes de rotas diferentes, com custos muito
    distintos: é o cenário clássico de roteamento em que o regret se justifica.

Todas trabalham sobre o decodificador (solution.py) e, portanto, só manipulam
sequências: as restrições de [EA] ficam num único lugar.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import Unit
from wildfire.heuristics.ea.solution import Decoded, decode, melhor_que

INF = float("inf")


def candidatas(inst: dict, horizon: float, a_r_m: float | None = None
               ) -> list[int]:
    """Posições que cobrem alguma célula ameaçada — o ground set do problema.

    Posição que não cobre nada é passagem, não alvo: atacá-la não muda o fogo.
    """
    if a_r_m is None:
        a_r_m = float(inst["params"].get("ea_attack_radius_m", 1000.0))
    b0 = EA.free_arrival(inst)
    ameacadas = {i for i in range(inst["n_nodes"]) if b0[i] <= horizon}
    return [p for p in range(EA.n_positions(inst))
            if set(int(c) for c in EA.covered_cells(inst, p, a_r_m)) & ameacadas]


def chegada_minima(inst: dict, p: int) -> float:
    """Menor tempo posto → posição p, sobre os postos da instância [min].

    É a mesma tabela que `ea_model._first_leg_min` consulta para a primeira
    perna, e o mínimo sobre os postos é cota inferior do instante em que
    QUALQUER unidade chega a p. Usar a cota inferior mantém conservador
    qualquer descarte feito a partir dela.
    """
    if not EA.has_res_net(inst):
        return 0.0
    ts = [t for (_sid, q), t in inst["travel_pos"].items() if q == int(p)]
    return float(min(ts)) if ts else INF


def alcancaveis(inst: dict, a_r_m: float, cand: Sequence[int]) -> list[int]:
    """As candidatas em que a guarnição ainda chega a tempo de atrasar algo.

    POR QUE ESTE FILTRO EXISTE
        `candidatas_urgentes` ordena por urgência CRESCENTE — as posições onde
        o fogo livre chega mais cedo, que são as mais próximas da ignição. São
        também as que a guarnição, partindo de um posto distante, tem menos
        chance de alcançar. Sem filtro, o subconjunto entregue ao MIP fica
        sistematicamente inviável: medido em 03/10/2026, no foco 50932 as 30
        posições mais urgentes tinham ZERO alcançáveis, embora 106 das 147
        candidatas o fossem. O modelo então provava, corretamente, que o melhor
        plano é não atacar — e a campanha media a regra de seleção, não a
        tratabilidade.

        O corte usa a chegada do fogo à ÚLTIMA célula da cobertura, não à
        primeira: se a guarnição chega depois que toda a cobertura já ardeu, o
        ataque não atrasa arco nenhum e a posição só acrescenta variáveis.

    LIMITE DECLARADO
        `free_arrival` é o fogo SEM despacho, logo o instante mais cedo
        possível; com outros ataques no plano o fogo chega mais tarde e uma
        posição aqui descartada poderia voltar a servir. O filtro é, portanto,
        restrição declarada do subconjunto — não redução provadamente válida.
        Como `max_pos` já é restrição declarada, isto troca um corte arbitrário
        por um motivado, e o "ótimo" continua sendo ótimo SOBRE O SUBCONJUNTO.
    """
    if not EA.has_res_net(inst):
        return list(cand)
    b0 = EA.free_arrival(inst)
    fora = []
    for p in cand:
        cob = [b0[c] for c in EA.covered_cells(inst, p, a_r_m)
               if np.isfinite(b0[c])]
        if cob and chegada_minima(inst, p) < max(cob):
            fora.append(p)
    return fora


def ganho_isolado(inst: dict, units: Sequence[Unit], horizon: float,
                  cand: Sequence[int], **eval_kw) -> dict[int, float]:
    """Quanto um ataque SOZINHO em p evita, pela unidade que mais aproveita.

    Custa |cand| × |units| chamadas ao avaliador comum — barato diante do MIP,
    e é a única grandeza medida que ordena as posições por utilidade.
    """
    from wildfire.core.ea_model import Plan, evaluate

    # A escada do MIP pede a mesma ordenação em sete degraus seguidos; sem
    # cache, o ganho seria remedido sete vezes. Mesmo padrão de `_cover_cache`.
    chave = (round(float(horizon), 6), tuple(int(p) for p in cand),
             tuple((u.idx, int(u.station_id), u.resource.a_r_m, u.resource.g_r)
                   for u in units),
             tuple(sorted((k, repr(v)) for k, v in eval_kw.items())))
    cache = inst.setdefault("_ganho_cache", {})
    if chave in cache:
        return cache[chave]

    base = evaluate(inst, Plan(list(units), {}), horizon, **eval_kw).Z1
    g: dict[int, float] = {}
    for p in cand:
        melhor = 0.0
        for u in units:
            r = evaluate(inst, Plan.from_sequences(units, {u.idx: [int(p)]}),
                         horizon, **eval_kw)
            if r.feasible:
                melhor = max(melhor, base - r.Z1)
        g[int(p)] = melhor
    cache[chave] = g
    return g


def candidatas_por_ganho(inst: dict, units: Sequence[Unit], horizon: float,
                         max_pos: int, a_r_m: float | None = None,
                         **eval_kw) -> list[int]:
    """As `max_pos` posições que mais rendem — o subconjunto que vai ao MIP.

    POR QUE NÃO PELA URGÊNCIA, QUE ERA A REGRA ANTERIOR
        Medido em 03/10/2026 sobre quatro instâncias: ordenar por urgência
        (fogo chega mais cedo) captura **zero** das posições que rendem, em
        TODAS elas, em todos os degraus até 30. A razão é mecânica — a posição
        rende quando a guarnição chega antes do fogo, e o fogo chega cedo
        justamente onde ela não chega. No foco 45587 as 21 posições com ganho
        ocupam os postos 54 a 112 de 129 no ranking de urgência.

        Ordenar pela FOLGA (urgência menos tempo de chegada) também não serve:
        captura 0 a 9 das 21. O único critério que funciona é o ganho medido.

    O QUE ISTO CUSTA EM HONESTIDADE, E QUE PRECISA SER DITO
        O subconjunto passa a depender de uma varredura gulosa, logo "ótimo"
        continua sendo **ótimo sobre o subconjunto**, nunca ótimo do problema;
        e comparar este MIP com a gulosa deixa de ser independente, porque a
        gulosa ajudou a escolher o terreno.

        Pior: posições que só rendem EM COMBINAÇÃO têm ganho isolado zero e
        caem para o fim da fila. Isso não é hipotético — medido nas mesmas
        instâncias, o ataque isolado rende 1 a 2 unidades de peso enquanto seis
        ataques rendem cerca de 11. O desempate por urgência atenua, não
        resolve.

        Em compensação, só 10% a 16% das candidatas têm ganho isolado positivo
        (21 de 129, 7 de 147, 12 de 105), de modo que `max_pos` moderado já
        alcança todas elas.
    """
    if a_r_m is None:
        a_r_m = float(inst["params"].get("ea_attack_radius_m", 1000.0))
    cand = candidatas(inst, horizon, a_r_m)
    if not cand:
        return []
    if max_pos >= len(cand):
        return cand          # sem corte, a ordem não decide nada: não medir
    g = ganho_isolado(inst, units, horizon, cand, **eval_kw)
    b0 = EA.free_arrival(inst)

    def urgencia(p: int) -> float:
        cob = [b0[c] for c in EA.covered_cells(inst, p, a_r_m)
               if np.isfinite(b0[c])]
        return float(min(cob)) if cob else INF

    # ganho decrescente; empate pela urgência, que separa os muitos zeros
    return sorted(cand, key=lambda p: (-g[p], urgencia(p)))[:max_pos]


def candidatas_urgentes(inst: dict, horizon: float, max_pos: int,
                        a_r_m: float | None = None,
                        so_alcancaveis: bool = True) -> list[int]:
    """As `max_pos` candidatas MAIS URGENTES — o conjunto restrito comum.

    POR QUE ELA EXISTE, E POR QUE AQUI
        O MIP só é tratável sobre um subconjunto de posições. Para que a
        comparação "heurística × exato" signifique alguma coisa, TODOS os
        métodos precisam disputar EXATAMENTE o mesmo subconjunto — senão o
        exato resolve um problema menor e perde por construção.

        A regra de seleção (ordenar pela chegada mais cedo do fogo à cobertura,
        e cortar em `max_pos`) vivia dentro de `mip_ea._subrede`, onde só o MIP
        a enxergava. Passa a viver aqui, junto de `candidatas`, e o MIP a
        consome como qualquer outro método: um conceito, um lugar.

    Urgência = instante em que o fogo LIVRE alcança a célula coberta mais
    ameaçada daquela posição. Posição que não cobre nada fica de fora por
    `candidatas`, antes de chegar aqui.

    `so_alcancaveis` antepõe as posições que a guarnição ainda alcança a tempo
    (ver `alcancaveis`). Sem ele, ordenar por urgência crescente seleciona
    justamente as posições inalcançáveis, e o subconjunto resultante admite
    apenas o plano vazio — ver a medição registrada em `alcancaveis`.
    """
    if a_r_m is None:
        a_r_m = float(inst["params"].get("ea_attack_radius_m", 1000.0))
    cand = candidatas(inst, horizon, a_r_m)
    b0 = EA.free_arrival(inst)

    def urgencia(p: int) -> float:
        cob = [b0[c] for c in EA.covered_cells(inst, p, a_r_m)
               if np.isfinite(b0[c])]
        return float(min(cob)) if cob else INF

    if not so_alcancaveis:
        return sorted(cand, key=urgencia)[:max_pos]

    # Alcançáveis primeiro, por urgência. Se não encherem o degrau, completa-se
    # com as demais: o degrau é sobre o PORTE do modelo, e encolhê-lo em
    # silêncio tornaria os degraus incomparáveis entre instâncias.
    bons = sorted(alcancaveis(inst, a_r_m, cand), key=urgencia)
    if len(bons) >= max_pos:
        return bons[:max_pos]
    resto = sorted(set(cand) - set(bons), key=urgencia)
    return bons + resto[:max_pos - len(bons)]


def _insercoes(seqs: dict[int, list[int]], units: Sequence[Unit], p: int,
               so_no_fim: bool):
    """Pontos onde a posição p pode entrar: (unidade, índice)."""
    for u in units:
        seq = seqs.get(u.idx, [])
        if len(seq) >= u.resource.g_r:
            continue
        if so_no_fim:
            yield u.idx, len(seq)
        else:
            for k in range(len(seq) + 1):
                yield u.idx, k


def _com(seqs: dict[int, list[int]], u: int, k: int, p: int
         ) -> dict[int, list[int]]:
    novo = {a: list(b) for a, b in seqs.items()}
    novo.setdefault(u, []).insert(k, p)
    return novo


def greedy_regret(
    inst: dict,
    units: Sequence[Unit],
    horizon: float,
    *,
    k_regret: int = 2,
    pool: Sequence[int] | None = None,
    so_no_fim: bool = True,
    rng: np.random.Generator | None = None,
    rcl_alpha: float | None = None,
    exigir_melhora: bool = True,
    trace: list | None = None,
    **eval_kw,
) -> Decoded:
    """Constrói uma solução por inserção com arrependimento de ordem `k_regret`.

    rcl_alpha: se dado, escolhe ao acaso dentre as candidatas cujo regret está
    a `alpha` do melhor (lista restrita) — é o que transforma esta gulosa na
    construção randomizada do GRASP. `k_regret=1` reduz à gulosa pura.

    exigir_melhora: se True (padrão), só insere o que melhora de imediato — a
    regra gulosa clássica. Com False, a construção prossegue até a capacidade
    mesmo passando por inserções que pioram, e devolve o MELHOR plano visto no
    caminho.

        MEDIDO E REJEITADO. A hipótese era que a regra fosse cegueira, já que
        ~74% das posições candidatas não reduzem nada sozinhas (os ataques são
        complementares) e a busca em feixe, que não tem a regra, vence. Em duas
        instâncias soltá-la ganhou até 100 pontos. Em DEZ instâncias pareadas,
        porém, não há diferença: melhor em 2, pior em 2, empate em 6, Wilcoxon
        p=0,85. O ganho das duas primeiras era ruído.
        A opção fica porque a variante é barata e pode voltar a ser útil em
        outra escala (a campanha de 100 m), mas o padrão continua sendo a regra
        clássica, e a vantagem do feixe NÃO se explica por ela.

    trace: se dada uma lista, recebe um registro por inserção feita (posição,
    unidade, arrependimento, Z1 depois, plano, e as candidatas avaliadas no
    passo). Existe para as figuras que mostram o método passo a passo
    (relatório de GCC118, 22/11/2026). Só acrescenta à lista: não sorteia, não
    lê, não muda decisão. Testado: com e sem trace, o mesmo plano.
    """
    rng = np.random.default_rng() if rng is None else rng
    livres = list(candidatas(inst, horizon) if pool is None else pool)
    seqs: dict[int, list[int]] = {}
    corrente = decode(inst, units, seqs, horizon, **eval_kw)
    melhor = corrente          # melhor JÁ VISTO ao longo da construção

    while livres:
        avaliacoes: list[tuple[float, float, int, int, int]] = []
        for p in livres:
            custos: list[tuple[float, int, int]] = []
            for u, k in _insercoes(seqs, units, p, so_no_fim):
                d = decode(inst, units, _com(seqs, u, k, p), horizon, **eval_kw)
                # inserção que o reparo desfez não conta como inserção
                if p not in {q for s in d.seqs.values() for q in s}:
                    continue
                custos.append((d, u, k))
            if not custos:
                continue
            # ordena pela chave lexicográfica de [EA]: entre dois pontos de
            # inserção que salvam o mesmo, o mais barato e mais curto vence
            custos.sort(key=lambda c: c[0].chave)
            d0, u, k = custos[0]
            z1 = d0.Z1
            if exigir_melhora and not melhor_que(d0, corrente):
                continue
            regret = (sum(c[0].Z1 - z1 for c in custos[1:k_regret])
                      if len(custos) > 1 else INF)
            avaliacoes.append((regret, z1, p, u, k))

        if not avaliacoes:
            break

        if rcl_alpha is None:
            escolha = max(avaliacoes, key=lambda t: (t[0], -t[1]))
        else:
            regs = [a[0] for a in avaliacoes]
            finito = [r for r in regs if np.isfinite(r)]
            teto = max(finito) if finito else 0.0
            limiar = teto - rcl_alpha * (teto - min(regs, default=0.0))
            rcl = [a for a in avaliacoes
                   if not np.isfinite(a[0]) or a[0] >= limiar] or avaliacoes
            escolha = rcl[int(rng.integers(len(rcl)))]

        _, z1, p, u, k = escolha
        seqs = _com(seqs, u, k, p)
        livres.remove(p)
        corrente = decode(inst, units, seqs, horizon, **eval_kw)
        seqs = corrente.seqs
        if melhor_que(corrente, melhor):
            melhor = corrente
        if trace is not None:
            trace.append(dict(
                pos=int(p), unidade=int(u), indice=int(k),
                regret=float(escolha[0]), Z1=float(corrente.Z1),
                seqs={a: list(b) for a, b in corrente.seqs.items()},
                avaliadas=[(int(a[2]), float(a[1]), float(a[0]))
                           for a in avaliacoes]))

    return melhor


def greedy_best(inst: dict, units: Sequence[Unit], horizon: float, **kw
                ) -> Decoded:
    """Gulosa pura de melhor inserção — o caso `k_regret=1`."""
    return greedy_regret(inst, units, horizon, k_regret=1, **kw)


def randomized(inst: dict, units: Sequence[Unit], horizon: float,
               rng: np.random.Generator, alpha: float = 0.3, **kw) -> Decoded:
    """Construção randomizada por RCL — a fase construtiva do GRASP."""
    return greedy_regret(inst, units, horizon, rng=rng, rcl_alpha=alpha, **kw)


if __name__ == "__main__":
    print("construct: gulosas do ataque estendido (T11) — "
          "greedy_regret, greedy_best, randomized")
