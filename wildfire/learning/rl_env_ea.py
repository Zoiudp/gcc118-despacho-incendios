#!/usr/bin/env python3
"""
rl_env_ea.py — ambiente de despacho para o ATAQUE ESTENDIDO.

POR QUE UM AMBIENTE NOVO, E NÃO UMA EMENDA NO `rl_env.py`
    O `DispatchEnv` legado tem um modo `use_gr` que portou a GEOMETRIA — a
    posição de ataque passa a ser nó de G^r em vez de célula — mas manteve a
    SEMÂNTICA de barreira do simulador antigo. Auditado em 29/09/2026:

        aspecto              rl_env.py (use_gr)      modelo estendido
        t^fr                 EA.INF                  180 min (Tab. 2)
        célula atacada       não arde                ARDE
        g^r                  10^6 (sem teto)         3
        preparo n^r          0                       30 direto / 5 indireto
        teto de ações        capacidade de água      g^r
        tipo de ataque       tudo direto             direto E indireto
        segurança 1ª perna   não verifica            verifica (desde 27/09)

    São dois PROBLEMAS diferentes, não duas versões do mesmo. Emendar o legado
    quebraria os números de ataque inicial já relatados; por isso, módulo novo.

O QUE ESTE AMBIENTE NÃO FAZ: CONTABILIDADE PRÓPRIA
    É a lição do ambiente antigo. Ele reimplementava a propagação, o teto e a
    validade, e divergiu do avaliador — hoje o legado aceita ação que o
    avaliador rejeita, porque a segurança da primeira perna foi ligada em um e
    não no outro.

    Aqui a transição, a validade e a recompensa saem TODAS de
    `heuristics.ea.solution.decode`, que chama `core.ea_model.evaluate`. O
    ambiente guarda apenas as sequências; quem decide o que é viável é o mesmo
    código que pontua os outros cinco métodos.

MDP
    Episódio  : uma instância.
    Estado    : contexto do incêndio + situação corrente (peso já comprometido,
                ataques restantes por unidade).
    Ação      : par (unidade u, posição p ∈ G^r).
    Validade  : `decode` devolve o plano COM o ataque acrescentado, sem reparo.
                Um ataque que o decodificador removeria não é ação válida.
    Transição : acrescenta p ao fim da rota de u e reavalia.
    Recompensa: (Z1 antes − Z1 depois) − λ · tempo de viagem da perna.
    Fim       : sem ação válida, ou todas as unidades no teto g^r.

Uso:
    from wildfire.learning.rl_env_ea import EADispatchEnv
    env = EADispatchEnv(inst, g_r=3, horizon=360.0)
    env.reset()
    for a in env.valid_actions():
        ...
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import EA_DIRECT, EA_INDIRECT, make_units
from wildfire.heuristics.ea.construct import candidatas
from wildfire.heuristics.ea.solution import decode

LAMBDA_TRAVEL = 0.05          # peso do custo de deslocamento na recompensa


class EADispatchEnv:
    """Ambiente de despacho sequencial sob o modelo de ataque estendido."""

    CTX_DIM = 6               # características do estado
    ACT_DIM = 8               # características de uma ação

    def __init__(
        self,
        inst: dict,
        *,
        g_r: int = 3,
        horizon: float = 360.0,
        n_direct: int = 2,
        n_indirect: int = 1,
        ctx: dict | None = None,
        lambda_travel: float = LAMBDA_TRAVEL,
        seed: int | None = None,
        **eval_kw,
    ) -> None:
        if not EA.has_res_net(inst):
            raise ValueError(
                "instância sem G^r: o ataque estendido exige a malha de "
                "recursos. Instâncias gravadas antes de T4b não servem.")
        self.inst = inst
        self.horizon = float(horizon)
        self.g_r = int(g_r)
        self.lam = float(lambda_travel)
        self.rng = np.random.default_rng(seed)
        self.kw = dict(water_capacity=False)
        self.kw.update(eval_kw)

        self.units = make_units(
            inst, n_direct=n_direct, n_indirect=n_indirect,
            direct=replace(EA_DIRECT, g_r=self.g_r),
            indirect=replace(EA_INDIRECT, g_r=self.g_r))
        self.res = {u.idx: u.resource for u in self.units}

        self.P = inst["params"]
        self.w = np.asarray(inst["node_weight"], dtype=float)
        self.a_r_m = float(self.P.get("ea_attack_radius_m", 1000.0))
        self.cand = list(candidatas(inst, self.horizon))
        self.b0 = EA.free_arrival(inst)

        # cobertura por posição, fixa no episódio
        self.cover = {p: set(int(c) for c in
                             EA.covered_cells(inst, p, self.a_r_m))
                      for p in self.cand}

        c = ctx or {}
        self.ctx = dict(wind_ms=float(c.get("wind_ms", 0.0)),
                        wind_from_deg=float(c.get("wind_from_deg", 0.0)),
                        moist=float(c.get("moist", 1.0)),
                        ros=float(c.get("ros", 1.0)))
        self.reset()

    # ── ciclo ────────────────────────────────────────────────────────────────
    def reset(self) -> np.ndarray:
        self.seqs: dict[int, list[int]] = {}
        self.usadas: set[int] = set()
        self._cache_acoes: list[tuple[int, int]] | None = None
        self._dec = decode(self.inst, self.units, {}, self.horizon, **self.kw)
        self.base_Z1 = float(self._dec.Z1)
        return self.observe()

    @property
    def Z1(self) -> float:
        return float(self._dec.Z1)

    def plan(self):
        """O episódio como `Plan` — o formato único de saída do projeto."""
        return self._dec.plan

    # ── ações ────────────────────────────────────────────────────────────────
    def _com(self, u: int, p: int) -> dict[int, list[int]]:
        novo = {k: list(v) for k, v in self.seqs.items()}
        novo.setdefault(int(u), []).append(int(p))
        return novo

    def _tenta(self, u: int, p: int):
        """Decodifica o plano COM (u,p). Válido só se nada foi reparado.

        Exigir `dropped == []` é mais rígido que exigir que (u,p) sobreviva: um
        ataque novo que force a REMOÇÃO de outro já colocado não é um passo do
        MDP, é uma troca — e uma troca não é representável como ação única.
        """
        d = decode(self.inst, self.units, self._com(u, p), self.horizon,
                   **self.kw)
        ok = (not d.dropped
              and d.seqs.get(int(u), [])[-1:] == [int(p)])
        return ok, d

    def valid_actions(self) -> list[tuple[int, int]]:
        """Acoes validas do estado corrente, memorizadas.

        O conjunto so muda quando o plano muda, e `step` e o unico lugar que o
        muda. Sem o cache, um passo do laco de treino paga DUAS varreduras: uma
        para escolher a acao e outra dentro de `step`, para decidir se o
        episodio acabou. Medido: 70 ms por varredura com |C| = 43.
        """
        if self._cache_acoes is not None:
            return self._cache_acoes
        out = []
        for u in self.units:
            if len(self.seqs.get(u.idx, [])) >= u.resource.g_r:
                continue          # (10): teto de ataques da unidade
            for p in self.cand:
                if p in self.usadas:
                    continue
                if self._tenta(u.idx, p)[0]:
                    out.append((u.idx, int(p)))
        self._cache_acoes = out
        return out

    def step(self, action: tuple[int, int]):
        u, p = int(action[0]), int(action[1])
        ok, d = self._tenta(u, p)
        if not ok:
            raise ValueError(f"ação inválida: {action}")
        viagem = self._viagem(u, p)
        antes = self.Z1
        self.seqs = d.seqs
        self.usadas.add(p)
        self._dec = d
        self._cache_acoes = None          # o estado mudou: recalcular
        recompensa = (antes - self.Z1) - self.lam * viagem
        pronto = not self.valid_actions()
        info = dict(Z1=self.Z1, viagem=viagem, n_ataques=self._dec.res.n_attacks)
        return self.observe(), float(recompensa), pronto, info

    # ── tempos e geometria ───────────────────────────────────────────────────
    def _origem(self, u: int) -> int | None:
        """Onde a unidade está: a última posição atacada, ou o nó do posto."""
        seq = self.seqs.get(u, [])
        if seq:
            return int(seq[-1])
        return self.inst.get("station_pos", {}).get(
            int(next(x for x in self.units if x.idx == u).station_id))

    def _viagem(self, u: int, p: int) -> float:
        o = self._origem(u)
        if o is None:
            return 0.0
        return float(EA.move_time(self.inst, o, int(p), self.res[u]))

    def _folga(self, p: int) -> float:
        """Menor tempo de chegada do fogo entre as células cobertas por p."""
        tf = self._dec.res.t_fire
        vals = [float(tf[c]) for c in self.cover.get(p, ()) if np.isfinite(tf[c])]
        return min(vals) if vals else float("inf")

    # ── características ──────────────────────────────────────────────────────
    def observe(self) -> np.ndarray:
        """Contexto do incêndio e situação corrente, 6 números."""
        restantes = sum(max(0, u.resource.g_r - len(self.seqs.get(u.idx, [])))
                        for u in self.units)
        total = sum(u.resource.g_r for u in self.units)
        ang = np.radians(self.ctx["wind_from_deg"])
        return np.array([
            self.ctx["wind_ms"] / 20.0,
            np.sin(ang), np.cos(ang),
            self.ctx["ros"],
            restantes / max(1, total),
            self.Z1 / max(1e-9, self.base_Z1),
        ], dtype=np.float32)

    def action_features(self, action: tuple[int, int]) -> np.ndarray:
        """Oito números que descrevem (unidade, posição).

        MUDOU EM RELAÇÃO AO AMBIENTE LEGADO. Lá as características eram da
        CÉLULA-alvo; aqui a ação é uma POSIÇÃO que cobre um conjunto de células,
        e duas grandezas novas passam a importar: quantas células o disco de
        raio a^r cobre, e quantos ataques ainda restam àquela unidade — esta
        última é o que separa o ataque estendido do inicial e sem ela a rede
        não distingue a primeira perna da última.
        """
        u, p = int(action[0]), int(action[1])
        H = max(1.0, self.horizon)
        viagem = self._viagem(u, p)
        res = self.res[u]
        chegada = viagem + (res.n_r if not self.seqs.get(u) else 0.0)
        folga = self._folga(p)
        cob = self.cover.get(p, set())
        peso = float(sum(self.w[c] for c in cob))
        grau = float(sum(1 for (i, j, _t) in self.inst["fire_arcs"]
                         if int(i) in cob))
        restam = max(0, res.g_r - len(self.seqs.get(u, [])))
        return np.array([
            viagem / H,
            chegada / H,
            0.0 if not np.isfinite(folga) else min(folga, H) / H,
            min(len(cob), 12) / 12.0,
            peso / 50.0,
            min(grau, 60) / 60.0,
            restam / max(1, res.g_r),
            1.0 if res.attack == "direct" else 0.0,
        ], dtype=np.float32)

    def features_all(self, actions=None):
        """(X, acoes): uma linha por acao valida, na mesma ordem.

        Devolve o PAR, e nao so a matriz, para ser peca de reposicao do
        `DispatchEnv` legado no `DQNAgent` — e porque quem recebe os escores
        precisa saber a que acao cada linha corresponde.
        """
        acts = self.valid_actions() if actions is None else list(actions)
        if not acts:
            return (np.zeros((0, self.CTX_DIM + self.ACT_DIM),
                             dtype=np.float32), [])
        ctx = self.observe()
        X = np.stack([np.concatenate([ctx, self.action_features(a)])
                      for a in acts])
        return X, acts


if __name__ == "__main__":
    print("rl_env_ea: ambiente de ataque estendido. "
          "EADispatchEnv(inst, g_r=3, horizon=360.0)")
