#!/usr/bin/env python3
"""
estatistica.py — T17: a verificação estatística da comparação e os indicadores
de fronteira, como previsto no pré-projeto.

  ranks_medios      — posto médio de cada método por instância (base do Friedman)
  friedman          — o teste omnibus: há diferença entre os métodos?
  wilcoxon_holm     — comparações pareadas pós-hoc, com correção de Holm
  hipervolume       — volume dominado por um conjunto de soluções (2D/3D)
  cobertura         — fração das soluções de B dominadas por alguma de A
  pareto            — frente não-dominada de um conjunto de pontos

POR QUE HOLM, E NÃO BONFERRONI
    Com k métodos há k(k−1)/2 comparações; corrigir por Bonferroni é válido mas
    conservador, e perde diferenças reais. Holm é uniformemente mais poderoso e
    controla a mesma taxa de erro familiar — é o padrão na literatura de
    comparação de meta-heurísticas.

CONVENÇÃO DE SENTIDO
    Tudo aqui assume MINIMIZAÇÃO (peso queimado, área, custo, duração). Para um
    indicador em que maior é melhor, passe o simétrico.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon


@dataclass
class ResultadoTeste:
    estatistica: float
    p: float
    significativo: bool

    def __str__(self) -> str:
        return (f"estat={self.estatistica:.4g} p={self.p:.4g} "
                f"{'significativo' if self.significativo else 'n.s.'}")


def _matriz(por_metodo: Mapping[str, Sequence[float]]) -> tuple[list[str], np.ndarray]:
    nomes = sorted(por_metodo)
    M = np.array([list(por_metodo[n]) for n in nomes], dtype=float)
    if M.ndim != 2 or M.shape[1] < 2:
        raise ValueError("cada método precisa de >= 2 instâncias pareadas")
    tamanhos = {len(por_metodo[n]) for n in nomes}
    if len(tamanhos) != 1:
        raise ValueError(f"amostras desemparelhadas: {tamanhos}")
    return nomes, M


def ranks_medios(por_metodo: Mapping[str, Sequence[float]]) -> dict[str, float]:
    """Posto médio (1 = melhor) de cada método sobre as instâncias."""
    nomes, M = _matriz(por_metodo)
    postos = np.apply_along_axis(rankdata, 0, M)      # por instância (coluna)
    return {n: float(postos[i].mean()) for i, n in enumerate(nomes)}


def friedman(por_metodo: Mapping[str, Sequence[float]],
             alpha: float = 0.05) -> ResultadoTeste:
    """Teste de Friedman: os métodos diferem em alguma medida?"""
    nomes, M = _matriz(por_metodo)
    if len(nomes) < 3:
        raise ValueError("Friedman exige >= 3 métodos; com 2, use Wilcoxon")
    est, p = friedmanchisquare(*[M[i] for i in range(len(nomes))])
    return ResultadoTeste(float(est), float(p), bool(p < alpha))


def wilcoxon_holm(por_metodo: Mapping[str, Sequence[float]],
                  alpha: float = 0.05) -> list[dict]:
    """Wilcoxon pareado entre todos os pares, com correção de Holm.

    Devolve a lista ordenada por p bruto, já com o p corrigido e a decisão.
    """
    nomes, M = _matriz(por_metodo)
    brutos: list[dict] = []
    for i in range(len(nomes)):
        for j in range(i + 1, len(nomes)):
            a, b = M[i], M[j]
            if np.allclose(a, b):
                est, p = 0.0, 1.0        # amostras idênticas: sem diferença
            else:
                est, p = wilcoxon(a, b)
            brutos.append(dict(a=nomes[i], b=nomes[j], estatistica=float(est),
                               p=float(p),
                               mediana_a=float(np.median(a)),
                               mediana_b=float(np.median(b))))
    brutos.sort(key=lambda d: d["p"])
    k = len(brutos)
    maior = 0.0
    for idx, d in enumerate(brutos):     # Holm: passo a passo, p crescente
        ajustado = min(1.0, (k - idx) * d["p"])
        maior = max(maior, ajustado)     # monotonicidade do procedimento
        d["p_holm"] = maior
        d["significativo"] = bool(maior < alpha)
    return brutos


# ── indicadores de fronteira ──────────────────────────────────────────────────
def pareto(pontos: Sequence[Sequence[float]]) -> np.ndarray:
    """Frente não-dominada (minimização em todos os eixos)."""
    P = np.asarray(pontos, dtype=float)
    if P.size == 0:
        return P.reshape(0, 0)
    manter = np.ones(len(P), dtype=bool)
    for i in range(len(P)):
        if not manter[i]:
            continue
        domina = np.all(P <= P[i], axis=1) & np.any(P < P[i], axis=1)
        if domina.any():
            manter[i] = False
    return P[manter]


def domina(a: Sequence[float], b: Sequence[float]) -> bool:
    """`a` domina `b` (minimização): não é pior em nada e é melhor em algo."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all(a <= b) and np.any(a < b))


def cobertura(A: Sequence[Sequence[float]],
              B: Sequence[Sequence[float]]) -> float:
    """C(A,B): fração dos pontos de B dominados por algum ponto de A.

    C(A,B)=1 significa que A domina B inteiramente. Não é simétrica, e é por
    isso que se reporta os dois sentidos."""
    B = np.asarray(B, dtype=float)
    A = np.asarray(A, dtype=float)
    if len(B) == 0:
        return 0.0
    if len(A) == 0:
        return 0.0
    cobertos = sum(1 for b in B if any(domina(a, b) for a in A))
    return cobertos / len(B)


def hipervolume(pontos: Sequence[Sequence[float]],
                referencia: Sequence[float]) -> float:
    """Volume dominado pela frente, em relação ao ponto de referência.

    Minimização: a referência deve ser PIOR que todos os pontos em todos os
    eixos (tipicamente, o pior valor observado com folga). Implementação por
    inclusão-exclusão sobre os pontos não-dominados — exata, e adequada aos
    dois ou três objetivos que este trabalho compara.
    """
    F = pareto(pontos)
    ref = np.asarray(referencia, dtype=float)
    if F.size == 0:
        return 0.0
    F = np.array([p for p in F if np.all(p <= ref)])
    if F.size == 0:
        return 0.0
    if F.shape[1] > 3:
        raise ValueError("hipervolume exato aqui só até 3 objetivos")

    total = 0.0
    n = len(F)
    for mask in range(1, 1 << n):        # inclusão-exclusão
        bits = [i for i in range(n) if mask & (1 << i)]
        canto = F[bits].max(axis=0)      # pior ponto do subconjunto
        lados = np.maximum(ref - canto, 0.0)
        vol = float(np.prod(lados))
        total += vol if len(bits) % 2 else -vol
    return total


def resumo_comparacao(por_metodo: Mapping[str, Sequence[float]],
                      alpha: float = 0.05) -> str:
    """Bloco de texto pronto para conferência: postos, Friedman e pós-hoc."""
    linhas = ["postos médios (1 = melhor):"]
    for n, r in sorted(ranks_medios(por_metodo).items(), key=lambda t: t[1]):
        linhas.append(f"  {n:>10}  {r:.2f}")
    if len(por_metodo) >= 3:
        f = friedman(por_metodo, alpha)
        linhas.append(f"\nFriedman: {f}")
        if f.significativo:
            linhas.append("pós-hoc (Wilcoxon + Holm):")
            for d in wilcoxon_holm(por_metodo, alpha):
                marca = "*" if d["significativo"] else " "
                linhas.append(f"  {marca} {d['a']:>10} vs {d['b']:<10} "
                              f"p={d['p']:.4g} p_holm={d['p_holm']:.4g}")
        else:
            linhas.append("sem evidência de diferença entre os métodos")
    return "\n".join(linhas)


if __name__ == "__main__":
    print("estatistica: T17 — Friedman, Wilcoxon/Holm, hipervolume, cobertura")


# ══════════════════════════════════════════════════════════════════════════════
# Unidade de análise — a armadilha da pseudo-replicação
# ══════════════════════════════════════════════════════════════════════════════
def agrega_sementes(bruto: Mapping[str, Mapping[int, Sequence[float]]],
                    como: str = "mediana") -> dict[str, list[float]]:
    """{método: {instância: [valores por semente]}} -> {método: [1 por instância]}

    POR QUE ISTO EXISTE, E POR QUE É OBRIGATÓRIO
        Friedman e Wilcoxon pareado assumem BLOCOS INDEPENDENTES. Três sementes
        na MESMA instância não são três blocos — são medidas repetidas do mesmo
        bloco. Tratá-las como independentes é pseudo-replicação: infla o `n`,
        estreita os intervalos e produz significância que não existe.

        Medido nesta campanha (10 instâncias × 3 sementes, 6 métodos): usando os
        30 pares (instância, semente) como blocos, 13 de 15 comparações
        pós-hoc davam significativas. Com a unidade correta — 10 instâncias —
        sobram DUAS. Onze conclusões mudaram.

        O omnibus sobreviveu (p de 7,4e-21 para 2,7e-06), mas quase todo o
        pós-hoc era artefato.

    `como`:
        "mediana" — comportamento típico do método naquela instância (padrão)
        "melhor"  — o que se obtém rodando as sementes e ficando com a melhor,
                    que é o uso operacional; reporte junto com a mediana
        "media"   — só se a distribuição entre sementes for simétrica

    Para métodos determinísticos (PRH, gulosas) as sementes são idênticas e
    qualquer agregação dá o mesmo valor.
    """
    fn = {"mediana": np.median, "melhor": min, "media": np.mean}.get(como)
    if fn is None:
        raise ValueError(f"agregação desconhecida: {como!r}")
    metodos = sorted(bruto)
    instancias = sorted(bruto[metodos[0]])
    for m in metodos:
        if sorted(bruto[m]) != instancias:
            raise ValueError(f"método {m} não cobre as mesmas instâncias")
    return {m: [float(fn(bruto[m][i])) for i in instancias] for m in metodos}


def dominancia(por_metodo: Mapping[str, Sequence[float]],
               referencia: str) -> dict[str, dict]:
    """Quantas vezes cada método bate / perde de `referencia`, instância a
    instância.

    Não depende de teste nem de suposição distribucional, e por isso sobrevive
    a um `n` pequeno demais para o pós-hoc. Quando o teste não conclui, este é
    o resultado que ainda se pode afirmar.
    """
    nomes, M = _matriz(por_metodo)
    if referencia not in nomes:
        raise ValueError(f"referência {referencia!r} não está nos métodos")
    base = M[nomes.index(referencia)]
    out: dict[str, dict] = {}
    for i, n in enumerate(nomes):
        if n == referencia:
            continue
        v = M[i]
        melhor = int(np.sum(v < base - 1e-9))
        pior = int(np.sum(v > base + 1e-9))
        out[n] = dict(melhor=melhor, pior=pior,
                      empate=int(len(v) - melhor - pior), n=int(len(v)))
    return out
