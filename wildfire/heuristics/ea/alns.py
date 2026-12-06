#!/usr/bin/env python3
"""
alns.py — T13: Adaptive Large Neighbourhood Search para o ataque estendido.

Segue Ropke & Pisinger, na forma que Roozbeh, Özlen & Hearne (Computers & OR 97,
2018) empregaram para proteção de ativos em incêndios — a referência [16] do
pré-projeto.

A cada iteração: RUÍNA uma parte da solução corrente, RECRIA-A, e aceita ou não
o resultado. Os operadores de ruína e de recriação são escolhidos por roleta com
pesos que se ADAPTAM ao que vem funcionando naquela instância, o que é a marca
do método — não há uma vizinhança boa para todos os incêndios.

RUÍNAS (grandes vizinhanças, específicas deste problema)
    aleatoria   — remove uma fração dos ataques ao acaso;
    rota        — esvazia a rota de uma unidade inteira (permite reatribuí-la);
    temporal    — remove os ataques cujas células cobertas ardem em instantes
                  próximos ao de um ataque sorteado: desmonta uma decisão sobre
                  UMA frente do incêndio, em vez de pedaços espalhados;
    cara        — remove os ataques que menos contribuem para o objetivo.

RECRIAÇÕES
    gulosa      — insere a candidata de melhor ganho, até não haver ganho;
    regret      — insere pela ordem de arrependimento (construct.greedy_regret);
    rcl         — a mesma, RANDOMIZADA por lista restrita.

    A `rcl` não é enfeite. Com apenas as duas primeiras, a recriação é
    determinística dada a solução ruinada, e a ALNS explora somente pela
    aleatoriedade da ruína: reconstrói quase o mesmo plano, aceita a diferença
    mínima e passeia. Medido antes de corrigir: 839 iterações em 60 s e UM único
    melhoramento.

ACEITAÇÃO
    Melhorou a corrente, aceita. Piorou, aceita com probabilidade que decai ao
    longo do orçamento (recozimento). Se passam `paciencia` iterações sem novo
    melhor, a corrente VOLTA ao incumbente — sem esse reinício ela se afasta do
    bom vale e não retorna (56% das iterações aceitavam piora).

Parada por ORÇAMENTO DE TEMPO DE PAREDE, como todos os métodos da Fase 5.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Sequence

import numpy as np

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import Unit
from wildfire.heuristics.ea import operators as OP
from wildfire.heuristics.ea.construct import candidatas, greedy_regret
from wildfire.heuristics.ea.solution import (Decoded, decode, melhor_que,
                                            normalize)

Seqs = dict[int, list[int]]

# Prêmios da roleta adaptativa (Ropke & Pisinger): novo melhor global, melhor
# que a corrente, aceito mesmo piorando.
SIGMA_NOVO_MELHOR, SIGMA_MELHOR, SIGMA_ACEITO = 33.0, 9.0, 13.0
DECAIMENTO = 0.8            # inércia dos pesos entre segmentos
SEGMENTO = 25               # iterações entre atualizações de peso


# ── ruínas ────────────────────────────────────────────────────────────────────
def _ruina_aleatoria(seqs: Seqs, rng, inst, units, horizon, frac) -> Seqs:
    return OP.ruin(seqs, rng, frac=frac)


def _ruina_rota(seqs: Seqs, rng, inst, units, horizon, frac) -> Seqs:
    rotas = [u for u, s in seqs.items() if s]
    if not rotas:
        return dict(seqs)
    fora = int(rng.choice(rotas))
    return {u: list(s) for u, s in seqs.items() if u != fora and s}


def _ruina_temporal(seqs: Seqs, rng, inst, units, horizon, frac) -> Seqs:
    """Remove ataques cuja cobertura arde perto, no tempo, de um ataque
    sorteado — desmonta a decisão sobre uma frente inteira."""
    todos = [(u, i, p) for u, s in seqs.items() for i, p in enumerate(s)]
    if not todos:
        return dict(seqs)
    b0 = EA.free_arrival(inst)
    a_r = float(inst["params"].get("ea_attack_radius_m", 1000.0))

    def instante(p: int) -> float:
        cob = [b0[c] for c in EA.covered_cells(inst, p, a_r)
               if np.isfinite(b0[c])]
        return float(min(cob)) if cob else float("inf")

    alvo = todos[int(rng.integers(len(todos)))]
    t_alvo = instante(alvo[2])
    k = max(1, int(round(frac * len(todos))))
    ordenados = sorted(todos, key=lambda t: abs(instante(t[2]) - t_alvo))
    fora = {(u, i) for u, i, _ in ordenados[:k]}
    novo: Seqs = {}
    for u, s in seqs.items():
        resto = [p for i, p in enumerate(s) if (u, i) not in fora]
        if resto:
            novo[u] = resto
    return novo


def _ruina_cara(seqs: Seqs, rng, inst, units, horizon, frac) -> Seqs:
    """Remove os ataques que menos contribuem: aqueles cuja retirada quase não
    piora o objetivo."""
    todos = [(u, i) for u, s in seqs.items() for i in range(len(s))]
    if not todos:
        return dict(seqs)
    base = decode(inst, units, seqs, horizon).Z1
    perdas = []
    for u, i in todos:
        sem = {a: [p for j, p in enumerate(b) if not (a == u and j == i)]
               for a, b in seqs.items()}
        sem = {a: b for a, b in sem.items() if b}
        perdas.append((decode(inst, units, sem, horizon).Z1 - base, u, i))
    perdas.sort()                       # menor perda = menos útil
    k = max(1, int(round(frac * len(todos))))
    fora = {(u, i) for _, u, i in perdas[:k]}
    novo: Seqs = {}
    for u, s in seqs.items():
        resto = [p for i, p in enumerate(s) if (u, i) not in fora]
        if resto:
            novo[u] = resto
    return novo


RUINAS: dict[str, Callable] = {
    "aleatoria": _ruina_aleatoria,
    "rota":      _ruina_rota,
    "temporal":  _ruina_temporal,
    "cara":      _ruina_cara,
}


# ── recriações ────────────────────────────────────────────────────────────────
def _recria_gulosa(seqs: Seqs, rng, inst, units, horizon, livres, **kw) -> Seqs:
    def score(s: Seqs) -> float:
        return decode(inst, units, s, horizon, **kw).Z1
    return OP.recreate(seqs, rng, units, livres, score)


def _recria_regret(seqs: Seqs, rng, inst, units, horizon, livres,
                   alpha: float | None = None, **kw) -> Seqs:
    usadas = {p for s in seqs.values() for p in s}
    resto = [p for p in livres if p not in usadas]
    d = greedy_regret(inst, units, horizon, pool=resto, rng=rng,
                      rcl_alpha=alpha, **kw)
    junto = {u: list(s) for u, s in seqs.items()}
    for u, s in d.seqs.items():
        junto.setdefault(u, []).extend(s)
    return normalize(junto)


def _recria_rcl(seqs: Seqs, rng, inst, units, horizon, livres, **kw) -> Seqs:
    """Recriação RANDOMIZADA por lista restrita.

    Sem ela, as duas recriações são determinísticas dada a solução ruinada, e a
    ALNS explora apenas pela aleatoriedade da ruína: reconstrói quase sempre o
    mesmo, aceita a diferença mínima e passeia sem achar nada. Medido: 839
    iterações, UM único melhoramento.
    """
    return _recria_regret(seqs, rng, inst, units, horizon, livres,
                          alpha=0.4, **kw)


RECRIACOES: dict[str, Callable] = {
    "gulosa": _recria_gulosa,
    "regret": _recria_regret,
    "rcl":    _recria_rcl,
}


def _roleta(pesos: np.ndarray, rng) -> int:
    total = float(pesos.sum())
    if total <= 0:
        return int(rng.integers(len(pesos)))
    return int(rng.choice(len(pesos), p=pesos / total))


def solve(
    inst: dict,
    units: Sequence[Unit],
    horizon: float = 360.0,
    budget_s: float = 60.0,
    seed: int | None = None,
    *,
    frac: float = 0.3,
    t0_rel: float = 0.02,
    paciencia: int = 60,
    decaimento: float = DECAIMENTO,
    segmento: int = SEGMENTO,
    stats: dict | None = None,
    pool: Sequence[int] | None = None,
    **eval_kw,
) -> Decoded:
    """ALNS com orçamento de tempo de parede.

    decaimento, segmento : inércia dos pesos da roleta e iterações entre
             atualizações. Eram só constantes do módulo; expostos em 20/11/2026
             para a calibração com SMAC, com o MESMO padrão de antes.

    frac   : fração dos ataques destruída a cada iteração.
    t0_rel : temperatura inicial do critério de aceitação, relativa ao objetivo
             da solução inicial.
    paciencia : iterações sem novo melhor antes de reiniciar a corrente a
             partir do incumbente.
    stats  : se dado, recebe contagens da execução (iterações, aceitações) —
             sem elas não se sabe se o método teve tempo de adaptar os pesos.
    """
    rng = np.random.default_rng(seed)
    inicio = time.perf_counter()
    prazo = inicio + float(budget_s)
    livres = list(candidatas(inst, horizon) if pool is None else pool)

    corrente = greedy_regret(inst, units, horizon, pool=livres, **eval_kw)
    melhor = corrente
    if stats is not None:
        stats.update(iteracoes=0, novos_melhores=0, aceitos_piores=0,
                     reinicios=0, z_inicial=corrente.Z1)
    if not livres:
        return melhor

    nomes_r, nomes_c = list(RUINAS), list(RECRIACOES)
    peso_r = np.ones(len(nomes_r))
    peso_c = np.ones(len(nomes_c))
    pontos_r = np.zeros(len(nomes_r))
    pontos_c = np.zeros(len(nomes_c))
    usos_r = np.zeros(len(nomes_r))
    usos_c = np.zeros(len(nomes_c))

    T0 = max(t0_rel * max(corrente.Z1, 1.0), 1e-6)
    it = 0
    sem_melhora = 0
    while time.perf_counter() < prazo:
        it += 1
        ir, ic = _roleta(peso_r, rng), _roleta(peso_c, rng)
        usos_r[ir] += 1
        usos_c[ic] += 1

        ruinado = RUINAS[nomes_r[ir]](corrente.seqs, rng, inst, units,
                                      horizon, frac)
        recriado = RECRIACOES[nomes_c[ic]](ruinado, rng, inst, units, horizon,
                                           livres, **eval_kw)
        cand = decode(inst, units, recriado, horizon, **eval_kw)

        premio = 0.0
        # o que se GUARDA obedece à ordem lexicográfica de [EA] (Z1->Z3->Z4);
        # o recozimento abaixo continua medindo piora só em Z1, porque é nessa
        # escala que T0 está calibrado e porque mover-se de lado entre planos
        # de mesmo Z1 é diversificação desejada, não desperdício
        if melhor_que(cand, melhor):
            melhor, corrente, premio = cand, cand, SIGMA_NOVO_MELHOR
            sem_melhora = 0
            if stats is not None:
                stats["novos_melhores"] += 1
        elif melhor_que(cand, corrente):
            corrente, premio = cand, SIGMA_MELHOR
        else:
            # recozimento: a temperatura cai com a fração do orçamento gasta
            frac_gasta = (time.perf_counter() - inicio) / max(budget_s, 1e-9)
            T = T0 * math.exp(-4.0 * frac_gasta)
            delta = cand.Z1 - corrente.Z1
            if T > 0 and rng.random() < math.exp(-delta / T):
                corrente, premio = cand, SIGMA_ACEITO
                if stats is not None:
                    stats["aceitos_piores"] += 1
        pontos_r[ir] += premio
        pontos_c[ic] += premio

        # Reinício a partir do melhor: sem isto a corrente afasta-se do bom
        # vale e não volta — medido, 56% das iterações aceitavam piora.
        sem_melhora += 1
        if sem_melhora >= paciencia:
            corrente = melhor
            sem_melhora = 0
            if stats is not None:
                stats["reinicios"] = stats.get("reinicios", 0) + 1

        if it % segmento == 0:          # atualiza os pesos da roleta
            for peso, pontos, usos in ((peso_r, pontos_r, usos_r),
                                       (peso_c, pontos_c, usos_c)):
                media = np.where(usos > 0, pontos / np.maximum(usos, 1), 0.0)
                peso[:] = decaimento * peso + (1 - decaimento) * media
                peso[:] = np.maximum(peso, 1e-3)
                pontos[:] = 0.0
                usos[:] = 0.0

    if stats is not None:
        stats["iteracoes"] = it
        stats["z_final"] = melhor.Z1
    return melhor


if __name__ == "__main__":
    print("alns: T13 — ruínas: " + ", ".join(RUINAS)
          + " | recriações: " + ", ".join(RECRIACOES))
