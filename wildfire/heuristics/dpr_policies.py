#!/usr/bin/env python3
"""
dpr_policies.py — Parte 6a: políticas construtivas ADITIVAS sobre o DispatchEnv,
para comparação com a gulosa do simulador (menor viagem), o DQN e o MIP.

Todas operam sobre env.valid_actions() — o MESMO ground set do DQN e do MIP
(mesmo max_candidates), então a comparação é pareada por construção.

  • min_travel — a gulosa do simulador (menor tempo de viagem), aqui como
    chooser para reuso; idêntica à baseline de rl_train/rl_eval.
  • marginal   — gulosa de GANHO MARGINAL: a cada passo escolhe a ação que
    salva mais peso queimado AGORA (1 avaliação _burned_with_control por
    célula candidata). Usa o mesmo sinal da recompensa do env, mas sem visão
    de futuro — é o controle que separa "critério míope errado" (menor viagem)
    de "falta de antecipação" (o que só o MIP/DQN têm).
  • regret     — gulosa com REGRET-2 (clássica de VRP/atribuição): prioriza a
    célula cuja 2ª melhor guarnição chegaria muito depois da melhor (urgência
    de atendimento); célula alcançável por UMA única guarnição tem regret
    infinito (se não for ela agora, ninguém mais controla). Empate: menor
    chegada. A célula escolhida é atendida pela sua melhor guarnição.

Uso:
    from wildfire.heuristics.dpr_policies import CHOOSERS, rollout_chooser
    res = rollout_chooser(env, CHOOSERS["marginal"])
"""
from __future__ import annotations
import numpy as np

from wildfire.learning.rl_env import DispatchEnv


# ── choosers: (env, acts) -> ação ───────────────────────────────────────────────
def choose_min_travel(env: DispatchEnv, acts: list) -> tuple[int, int]:
    """Gulosa do simulador: menor tempo de viagem (feature 0 da ação)."""
    X, _ = env.features_all(acts)
    return acts[int(np.argmin(X[:, DispatchEnv.CTX_DIM + 0]))]


def _wburn_with(env: DispatchEnv, extra: int) -> float:
    """Peso queimado se `extra` for atacado além do que já está controlado.

    Delega ao ambiente: no regime de G^r o alvo é uma POSIÇÃO da malha viária,
    que bloqueia as células dentro do raio de ataque — recalcular o fogo aqui,
    tratando o alvo como célula, daria um número que não corresponde a plano
    algum."""
    return env.wburn_if(extra)


def choose_marginal(env: DispatchEnv, acts: list) -> tuple[int, int]:
    """Máximo peso salvo agora; empate → menor viagem (cacheia por célula)."""
    w_now = float(sum(env.w[i] for i in env.burned))
    saved_by_c: dict[int, float] = {}
    best, key_best = None, None
    for (r, c) in acts:
        if c not in saved_by_c:
            saved_by_c[c] = w_now - _wburn_with(env, c)
        key = (-saved_by_c[c], env._travel_min(r, c))
        if key_best is None or key < key_best:
            best, key_best = (r, c), key
    return best


def choose_regret(env: DispatchEnv, acts: list) -> tuple[int, int]:
    """Regret-2 sobre células: max (2ª melhor chegada − melhor chegada)."""
    by_c: dict[int, list[tuple[float, int]]] = {}
    for (r, c) in acts:
        arr = env.crews[r]["t"] + env._travel_min(r, c) + env.engage_min
        by_c.setdefault(c, []).append((arr, r))
    best, key_best = None, None
    for c, lst in by_c.items():
        lst.sort()
        arr1, r1 = lst[0]
        regret = (lst[1][0] - arr1) if len(lst) > 1 else np.inf
        key = (-regret, arr1)            # max regret; empate: chegada mais cedo
        if key_best is None or key < key_best:
            best, key_best = (r1, c), key
    return best


CHOOSERS = {
    "min_travel": choose_min_travel,
    "marginal":   choose_marginal,
    "regret":     choose_regret,
}


# ── gulosa PARAMETRIZADA por perfis de decisão (Parte 6d) ───────────────────────
# As três gulosas acima pontuam a célula por UMA variável. Aqui generalizamos: o
# score é uma combinação PONDERADA de 5 critérios já disponíveis no env/instância,
# cada um normalizado a [0,1] por min-max SOBRE OS CANDIDATOS DO PASSO (maior =
# mais desejável). Variar os pesos gera "perfis" que enfatizam variáveis distintas
# (proteção/cidades, contenção, custo, urgência, propagação) — e reproduz as
# gulosas clássicas como casos particulares (verificação de sanidade embutida).
CRITERIA = ("saved", "prot", "cost", "urg", "prop")


def _norm01(vals: dict) -> dict:
    """Min-max de {chave: valor} para [0,1]; tudo igual → 0.5 (neutro)."""
    if not vals:
        return {}
    lo = min(vals.values()); hi = max(vals.values())
    if hi - lo < 1e-12:
        return {k: 0.5 for k in vals}
    return {k: (v - lo) / (hi - lo) for k, v in vals.items()}


def _step_scores(env: DispatchEnv, acts: list, need: set | None = None) -> dict:
    """Para cada célula candidata c do passo, os critérios g_k já em [0,1]
    (maior = melhor escolher c agora). Empacota também a melhor guarnição por c
    (menor viagem) e a viagem correspondente, p/ o desempate e a execução.

    `need` limita QUAIS critérios são calculados (default: todos). Importante em
    escala fina: 'saved' faz uma reavaliação de fogo por candidato (caro) e só é
    computado se algum perfil o usar."""
    need = set(CRITERIA) if need is None else set(need)
    # melhor guarnição por célula (menor viagem) + urgência (folga até o fogo)
    best_r: dict[int, int] = {}
    trav_c: dict[int, float] = {}
    slack_c: dict[int, float] = {}
    for (r, c) in acts:
        tv = env._travel_min(r, c)
        if c not in trav_c or tv < trav_c[c]:
            trav_c[c] = tv; best_r[c] = r
            arr = env.crews[r]["t"] + tv + env.engage_min
            slack_c[c] = float(env._deadline(c) - arr)
    cells = list(trav_c)
    g = {}
    if "saved" in need:                                      # contenção (caro)
        w_now = float(sum(env.w[i] for i in env.burned))
        g["saved"] = _norm01({c: w_now - _wburn_with(env, c) for c in cells})
    if "prot" in need:                                       # proteção/cidades
        g["prot"] = _norm01({c: env._peso(c) for c in cells})
    if "cost" in need:                                       # menor viagem = melhor
        g["cost"] = _norm01({c: -trav_c[c] for c in cells})
    if "urg" in need:                                        # menor folga = melhor
        g["urg"] = _norm01({c: -slack_c[c] for c in cells})
    if "prop" in need:                                       # propagação adiante
        g["prop"] = _norm01({c: env._grau_saida(c) for c in cells})
    return dict(g=g, best_r=best_r, trav_c=trav_c, cells=cells)


def make_weighted_chooser(weights: dict):
    """Devolve um chooser (env, acts) -> (r, c) que escolhe argmax Σ_k w_k·g_k;
    desempate por menor viagem (mesma convenção da marginal)."""
    wv = {k: float(weights.get(k, 0.0)) for k in CRITERIA}
    active = {k for k in CRITERIA if abs(wv[k]) > 0.0}       # critérios usados

    def chooser(env: DispatchEnv, acts: list) -> tuple[int, int]:
        s = _step_scores(env, acts, need=active)
        g, best_r, trav_c = s["g"], s["best_r"], s["trav_c"]
        best, key_best = None, None
        for c in s["cells"]:
            score = sum(wv[k] * g[k][c] for k in active)
            key = (-score, trav_c[c])          # max score; empate: menor viagem
            if key_best is None or key < key_best:
                best, key_best = (best_r[c], c), key
        return best

    return chooser


# Perfis: vetores de peso sobre (saved, prot, cost, urg, prop).
PROFILES = {
    "protecao":   {"prot": 1.0, "saved": 0.2, "cost": 0.1, "urg": 0.1, "prop": 0.1},
    "contencao":  {"saved": 1.0},                       # ≡ marginal (sanity check)
    "viagem":     {"cost": 1.0},                        # ≡ min_travel (sanity check)
    "urgprop":    {"urg": 0.6, "prop": 0.6},
    "balanceada": {k: 1.0 for k in CRITERIA},
}
PROFILE_CHOOSERS = {name: make_weighted_chooser(w) for name, w in PROFILES.items()}


# ── rollout genérico (mesmo formato de saída do rl_eval.rollout) ────────────────
def rollout_chooser(env: DispatchEnv, chooser, protected=None) -> dict:
    """Roda o episódio inteiro com o chooser.

    → dict(area, wsum, n_ctrl, steps[, prot_burned, n_crews]).
    Se `protected` (máscara booleana por nó) for dado, agrega o peso de PROTEÇÃO
    queimado (p/ derivar 'proteção salva' contra a linha-de-base) e o nº de
    guarnições efetivamente usadas."""
    env.reset()
    steps = 0
    while True:
        acts = env.valid_actions()
        if not acts:
            break
        _, _r, done, _info = env.step(chooser(env, acts))
        steps += 1
        if done:
            break
    wsum = float(sum(env.w[i] for i in env.burned))
    out = dict(area=env.area, wsum=wsum,
               n_ctrl=len(env.controlled), steps=steps)
    if protected is not None:
        prot = np.asarray(protected, dtype=bool)
        out["prot_burned"] = float(sum(env.w[i] for i in env.burned if prot[i]))
        out["n_crews"] = int(sum(1 for cr in env.crews if cr["used"] > 0))
    return out


if __name__ == "__main__":
    print("dpr_policies: choosers construtivos (Parte 6a): "
          + ", ".join(CHOOSERS))
    print("perfis da gulosa parametrizada (Parte 6d): "
          + ", ".join(PROFILE_CHOOSERS))
