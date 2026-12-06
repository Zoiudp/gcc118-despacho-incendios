#!/usr/bin/env python3
"""
rl_env.py — Parte 1 do RL: ambiente de despacho (DispatchEnv) para Aprendizado
por Reforço sobre o problema DPR (Despacho, Posicionamento e Roteamento).

MDP
  Episódio  : um incidente (instância de dpr_instance.build_instance — recorte
              da grade hexagonal com fogo, postos e pesos de proteção).
  Estado    : contexto do incidente (vento, umidade, ros, recursos restantes) +
              situação corrente (área/peso queimado, células controladas,
              posição/tempo de cada guarnição).
  Ação      : par (guarnição r, célula-alvo c) dentre as VÁLIDAS — a guarnição
              chega a c antes do fogo livre (arrival < b0[c]). A sequência de
              ações cobre naturalmente o reaproveitamento entre alvos.
  Transição : guarnição viaja (rede rodoviária na 1ª perna; off-road entre
              alvos), controla c, e o fogo é recomputado COM BLOQUEIO
              (acoplamento da Fase 1) → área queimada decisão-dependente.
  Recompensa: (peso queimado antes − depois)·área_célula − λ·tempo_viagem.
  Fim       : sem ações válidas ou sem capacidade de água/recursos.

O ambiente é NumPy puro (sem torch) — o agente DQN (rl_agent.py) é que usa
PyTorch. Q(s,a) é avaliado por FEATURES DA AÇÃO (action_features), permitindo
espaço de ações de tamanho variável e generalização entre instâncias.

Uso:
    from wildfire.databridge.dpr_instance import build_instance
    from wildfire.learning.rl_env import DispatchEnv
    env = DispatchEnv(inst, n_resources=3, horizon=120.0)
    obs = env.reset()
    acts = env.valid_actions()
    obs, r, done, info = env.step(acts[0])
"""
from __future__ import annotations
import numpy as np

import wildfire.core.simulador_hexagonal as S
from wildfire.core import ea_model as EA
from wildfire.databridge.dpr_benchmark import _free_arrival, _burned_with_control

ENGAGE_MIN_DEFAULT = 15.0
LAMBDA_TRAVEL = 0.05          # penalidade [recompensa/min de viagem]


class DispatchEnv:
    """Ambiente Gym-like de despacho sequencial de guarnições."""

    # dimensões fixas das features (p/ o agente dimensionar a rede)
    CTX_DIM = 6                # contexto do estado
    ACT_DIM = 7                # features de uma ação

    def __init__(
        self,
        inst: dict,
        n_resources: int = 3,
        horizon: float = 120.0,
        engage_min: float = ENGAGE_MIN_DEFAULT,
        ctx: dict | None = None,
        lambda_travel: float = LAMBDA_TRAVEL,
        seed: int | None = None,
        max_candidates: int | None = None,
        flame_length_max: float | None = None,   # segurança: chama > L → inseguro
        n_air: int = 0,                           # nº de recursos aéreos
        air_speed_mpm: float = 4000.0,            # velocidade aérea [m/min]
    ) -> None:
        self.inst       = inst
        self.horizon    = float(horizon)
        self.engage_min = float(engage_min)
        self.lam        = float(lambda_travel)
        self.rng        = np.random.default_rng(seed)
        self.flame_max     = flame_length_max
        self.air_speed_mpm = float(air_speed_mpm)

        self.n     = inst["n_nodes"]
        self.arcs  = inst["fire_arcs"]
        self.foci  = list(inst["foci"])
        self.w     = np.asarray(inst["node_weight"], dtype=float)
        self.lons  = np.asarray(inst["lons"], dtype=float)
        self.lats  = np.asarray(inst["lats"], dtype=float)
        self.travel = inst["travel"]
        self.P     = inst["params"]
        self.stations = list(inst["stations"])[:n_resources]
        if not self.stations:
            raise ValueError("Instância sem postos.")
        # tipos de recurso: os últimos n_air são AÉREOS (voo em linha reta, mais
        # rápidos e não sujeitos à restrição de segurança); os demais, terrestres
        n_air = max(0, min(int(n_air), len(self.stations)))
        self.crew_kinds = (["ground"] * (len(self.stations) - n_air)
                           + ["air"] * n_air)
        self.flame = np.asarray(inst.get("node_flame",
                                np.zeros(inst["n_nodes"])), dtype=float)

        # contexto do incidente (vai nas features de estado)
        c = ctx or {}
        self.ctx = dict(wind_ms=float(c.get("wind_ms", 0.0)),
                        wind_from_deg=float(c.get("wind_from_deg", 0.0)),
                        moist=float(c.get("moist", 1.0)),
                        ros=float(c.get("ros", 1.0)))

        # água: nº de engajamentos por tanque (Fase 2 usa o mesmo cálculo)
        self.n_eng = max(1, int(self.P["water_tank_l"] /
                                max(self.P["water_use_lpm"] * self.engage_min,
                                    1e-6)))

        # ── Regime: posições de ataque sobre G^r (fiel a [EA]) ou células ─────
        # Instâncias gravadas antes de T4b não trazem `res_net`; nelas a posição
        # de ataque é a própria célula e TUDO abaixo se comporta como sempre.
        self.use_gr = EA.has_res_net(inst)
        self.a_r_m = float(self.P.get("ea_attack_radius_m", 1000.0))
        # recurso terrestre equivalente ao que o env simula, para reusar os
        # tempos de deslocamento do avaliador (única fonte de verdade)
        self._res_ground = EA.Resource(
            name="env_terrestre", kind="ground", attack="direct",
            g_r=10 ** 6, n_r=0.0, d_r=self.engage_min, a_r_m=self.a_r_m,
            s_r_m=float(self.P.get("ea_safety_radius_m", 500.0)), t_fr=EA.INF)

        # chegada livre do fogo e candidatos (fixos por episódio)
        self.b0 = _free_arrival(self.n, self.arcs, self.foci)
        reach = self.b0 <= self.horizon
        if self.use_gr:
            # candidata é a POSIÇÃO da malha que cobre alguma célula ameaçada;
            # posição que não cobre nada não é alvo, é só passagem
            ameacadas = set(np.where(reach)[0].tolist())
            self.cover: dict[int, set[int]] = {}
            for p in range(EA.n_positions(inst)):
                cov = {int(c) for c in EA.covered_cells(inst, p, self.a_r_m)}
                cov &= ameacadas
                if cov:
                    self.cover[p] = cov
            self.cand = sorted(self.cover)
        else:
            self.cover = {}
            self.cand = [i for i in range(self.n)
                         if reach[i] and i not in self.foci]
        # restringe ao mesmo conjunto-base do MIP (top-N por chegada do fogo) —
        # garante comparação justa RL × MIP no mesmo ground set
        if max_candidates is not None and len(self.cand) > max_candidates:
            self.cand.sort(key=self._urgencia)
            self.cand = self.cand[:max_candidates]
        # células inseguras (comprimento de chama acima do limiar) — recursos
        # terrestres não podem atacá-las; aéreos sim. No regime de G^r a
        # segurança de [EA] é o raio s^r, verificado pelo avaliador ao longo do
        # caminho, e este filtro por chama não se aplica a posições de via.
        self.unsafe = (set(i for i in range(self.n)
                           if self.flame[i] > self.flame_max)
                       if (self.flame_max is not None and not self.use_gr)
                       else set())
        # grau de saída "queimável" de cada nó (proxy de quanto bloquear ajuda)
        self.out_deg = np.zeros(self.n)
        for i, j, _t in self.arcs:
            if reach[i] and reach[j] and self.b0[i] < self.b0[j]:
                self.out_deg[i] += 1.0

        self._wmax = max(float(self.w.max()), 1.0)
        self.reset()

    # ── urgência de um alvo: quando o fogo chega ao que ele protege ───────────
    def _urgencia(self, alvo: int) -> float:
        """Chegada livre do fogo ao alvo. Para uma célula, é o seu próprio b0;
        para uma posição de G^r, o menor b0 entre as células que ela cobre."""
        if not self.use_gr:
            return float(self.b0[alvo])
        return min(float(self.b0[c]) for c in self.cover[alvo])

    def _deadline(self, alvo: int) -> float:
        """Instante-limite do ataque neste alvo.

        No regime de G^r usa-se a chegada CORRENTE do fogo (já com os atrasos
        dos ataques anteriores), como faz o avaliador; antes do primeiro cálculo
        vale a chegada livre. No regime antigo, b0, como sempre foi."""
        if not self.use_gr:
            return float(self.b0[alvo])
        tf = getattr(self, "tf", self.b0)
        return min(float(tf[c]) for c in self.cover[alvo])

    def _peso(self, alvo: int) -> float:
        """Peso de proteção em jogo: da célula, ou o MAIOR entre as cobertas."""
        if not self.use_gr:
            return float(self.w[alvo])
        return max(float(self.w[c]) for c in self.cover[alvo])

    def _grau_saida(self, alvo: int) -> float:
        """Potencial de bloqueio: grau de saída da célula, ou o maior da
        cobertura — quanto mais o alvo alimenta a propagação adiante."""
        if not self.use_gr:
            return float(self.out_deg[alvo])
        return max(float(self.out_deg[c]) for c in self.cover[alvo])

    def _dist_foco(self, alvo: int) -> float:
        """Tempo em linha reta do alvo ao primeiro foco [min]."""
        f0 = self.foci[0]
        if not self.use_gr:
            return self._tnode(alvo, f0)
        plons, plats = EA.position_coords(self.inst)
        dlat = (self.lats[f0] - plats[alvo]) * S.m_per_lat
        dlon = (self.lons[f0] - plons[alvo]) * S.m_per_lon
        return float(np.hypot(dlat, dlon) / S.SPEED_OFFROAD_BASE)

    # ── ciclo do episódio ──────────────────────────────────────────────────────
    def reset(self) -> np.ndarray:
        self.controlled: set[int] = set()
        self.crews = [{"sid": s, "pos": None, "t": 0.0, "used": 0,
                       "kind": k, "seq": []}
                      for s, k in zip(self.stations, self.crew_kinds)]
        self.t_step = 0
        self._update_burn()
        return self.observe()

    def _update_burn(self) -> None:
        if self.use_gr:
            # posições atacadas atrasam a transmissão a partir das células que
            # cobrem (restrição 12); com t_fr infinito, bloqueiam-na
            delay = np.zeros(self.n)
            bloqueadas: set[int] = set()
            for p in self.controlled:
                cells = EA.covered_cells(self.inst, p, self.a_r_m)
                delay[cells] = EA.INF
                bloqueadas.update(int(c) for c in cells)
            self.tf = EA.fire_arrival(self.n, self.arcs, self.foci,
                                      delay_out=delay)
            burned = {i for i in range(self.n) if self.tf[i] <= self.horizon}
            burned -= bloqueadas          # semântica de barreira do simulador
        else:
            self.tf = self.b0
            burned = _burned_with_control(self.n, self.arcs, self.foci,
                                          self.horizon, self.controlled,
                                          self.b0)
        self.burned = burned
        self.weighted = float(sum(self.w[i] for i in burned)) \
            * self.P["hex_area_km2"]
        self.area = len(burned) * self.P["hex_area_km2"]

    def units(self) -> list:
        """As unidades do episódio no contrato de ea_model, para que o plano
        produzido aqui possa ser pontuado pelo avaliador comum."""
        aereo = EA.Resource(name="env_aereo", kind="air", attack="direct",
                            g_r=10 ** 6, n_r=0.0, d_r=self.engage_min,
                            a_r_m=self.a_r_m, s_r_m=0.0, t_fr=EA.INF,
                            speed_mpm=self.air_speed_mpm)
        return [EA.Unit(idx=r, station_id=int(cr["sid"]),
                        resource=aereo if cr["kind"] == "air"
                        else self._res_ground)
                for r, cr in enumerate(self.crews)]

    def plan(self):
        """O episódio como `Plan`: por guarnição, a sequência de alvos atacados
        na ordem em que o foram. É o formato único de saída do projeto."""
        return EA.Plan.from_sequences(
            self.units(),
            {r: list(cr["seq"]) for r, cr in enumerate(self.crews)
             if cr["seq"]})

    def wburn_if(self, alvo: int) -> float:
        """Peso queimado SE `alvo` fosse atacado além do já controlado.

        Único ponto que sabe traduzir alvo→efeito nos dois regimes (posição de
        G^r ou célula); as políticas chamam isto em vez de recalcular fogo por
        conta própria, que é o que as fazia divergir do avaliador."""
        antes = set(self.controlled)
        self.controlled = antes | {alvo}
        try:
            self._update_burn()
            return float(sum(self.w[i] for i in self.burned))
        finally:
            self.controlled = antes
            self._update_burn()

    def _tnode(self, i: int, j: int) -> float:
        dlat = (self.lats[j] - self.lats[i]) * S.m_per_lat
        dlon = (self.lons[j] - self.lons[i]) * S.m_per_lon
        return float(np.hypot(dlat, dlon) / S.SPEED_OFFROAD_BASE)

    def _air_travel(self, r: int, c: int) -> float:
        """Voo em linha reta (m/min) do posto/última posição do recurso até c."""
        crew = self.crews[r]
        if crew["pos"] is None:
            sta = S.CIDADES[int(crew["sid"])]
            lon0, lat0 = float(sta[4]), float(sta[3])
        else:
            lon0, lat0 = self.lons[crew["pos"]], self.lats[crew["pos"]]
        dlat = (self.lats[c] - lat0) * S.m_per_lat
        dlon = (self.lons[c] - lon0) * S.m_per_lon
        return float(np.hypot(dlat, dlon) / self.air_speed_mpm)

    def _travel_min(self, r: int, c: int) -> float:
        crew = self.crews[r]
        if crew["kind"] == "air":
            return self._air_travel(r, c)
        if self.use_gr:
            # posto → posição pela malha viária; entre posições, caminho mínimo
            # sobre G^r (restrição 8) — não mais linha reta fora de estrada
            if crew["pos"] is None:
                return float(self.inst["travel_pos"][(crew["sid"], c)])
            return EA.move_time(self.inst, crew["pos"], c, self._res_ground)
        if crew["pos"] is None:
            return float(self.travel[(crew["sid"], c)])
        return self._tnode(crew["pos"], c)

    def valid_actions(self) -> list[tuple[int, int]]:
        """Pares (r, c): guarnição r alcança a célula c antes do fogo livre.
        Recursos terrestres não atacam células inseguras (chama alta)."""
        out = []
        for r, crew in enumerate(self.crews):
            if crew["used"] >= self.n_eng:
                continue
            ground = crew["kind"] == "ground"
            for c in self.cand:
                if c in self.controlled:
                    continue
                if ground and c in self.unsafe:
                    continue
                if self._chega_a_tempo(r, c):
                    out.append((r, c))
        return out

    # ── Tempos da rota ────────────────────────────────────────────────────────
    # No regime de G^r seguem-se as restrições (13), (19) e (20)-(21) de [EA]:
    # a unidade CHEGA antes do fogo e, no ataque direto, só PARTE depois de a
    # supressão terminar em toda a cobertura. O regime antigo mantém a aritmética
    # do simulador (parte logo após o engajamento) para não alterar os resultados
    # já publicados sobre as instâncias gravadas.
    def _chegada(self, r: int, c: int) -> float:
        return self.crews[r]["t"] + self._travel_min(r, c)

    def _partida(self, r: int, c: int) -> float:
        t_arrive = self._chegada(r, c)
        if not self.use_gr:
            return t_arrive + self.engage_min
        tf = getattr(self, "tf", self.b0)
        fim_fogo = max((float(tf[i]) for i in self.cover[c]
                        if np.isfinite(tf[i])), default=t_arrive)
        return max(t_arrive, fim_fogo) + self.engage_min

    def _chega_a_tempo(self, r: int, c: int) -> bool:
        if not self.use_gr:
            return self._partida(r, c) < self._deadline(c)
        t_arrive = self._chegada(r, c)
        # (20) chegar antes do fogo E dentro do horizonte. O limite do horizonte
        # não é redundante: um alvo cujas células cobertas já não ardem tem
        # prazo infinito, e sem isto a guarnição "chegaria a tempo" aos 1362 min.
        if not (t_arrive < self._deadline(c) and t_arrive <= self.horizon):
            return False
        # (17) o caminho até lá tem de ser seguro. Só se verifica entre posições:
        # a perna posto→posição não passa por G^r, e o avaliador também não a
        # verifica — os dois têm de concordar.
        crew = self.crews[r]
        if crew["pos"] is None or crew["kind"] == "air":
            return True
        return EA.path_is_safe(self.inst, self._res_ground, crew["pos"], c,
                               crew["t"], getattr(self, "tf", self.b0))

    def step(self, action: tuple[int, int]):
        r, c = action
        trav = self._travel_min(r, c)
        if c in self.controlled or not self._chega_a_tempo(r, c):
            raise ValueError(f"Ação inválida: {action}")
        arr = self._chegada(r, c)
        saida = self._partida(r, c)

        w_before = self.weighted
        self.controlled.add(c)
        crew = self.crews[r]
        crew["pos"] = c
        crew["t"]   = saida            # a próxima perna parte daqui (8)
        crew["used"] += 1
        crew["seq"].append(int(c))
        self.t_step += 1
        self._update_burn()

        reward = (w_before - self.weighted) - self.lam * trav
        done = len(self.valid_actions()) == 0
        info = dict(area_km2=self.area, weighted=self.weighted,
                    n_controlled=len(self.controlled),
                    travel_min=trav, arrival_min=arr, depart_min=saida)
        return self.observe(), float(reward), bool(done), info

    # ── features p/ o agente (Q por features da ação) ──────────────────────────
    def observe(self) -> np.ndarray:
        """Vetor de contexto do estado (CTX_DIM)."""
        rem = sum(1 for c in self.crews if c["used"] < self.n_eng)
        free_area = float((self.b0 <= self.horizon).sum()) \
            * self.P["hex_area_km2"]
        return np.array([
            self.ctx["wind_ms"] / 15.0,
            np.sin(np.radians(self.ctx["wind_from_deg"])),
            np.cos(np.radians(self.ctx["wind_from_deg"])),
            self.ctx["moist"],
            rem / max(len(self.crews), 1),
            self.area / max(free_area, 1e-6),
        ], dtype=np.float32)

    def action_features(self, action: tuple[int, int]) -> np.ndarray:
        """Features (ACT_DIM) do par (r, c) — entrada do Q(s,a)."""
        r, c = action
        trav = self._travel_min(r, c)
        arr  = self.crews[r]["t"] + trav + self.engage_min
        prazo = self._deadline(c)                     # chegada do fogo ao alvo
        slack = prazo - arr                           # folga até o fogo chegar
        d_focus = self._dist_foco(c)                  # proximidade do foco [min]
        return np.array([
            trav / 60.0,
            arr / max(self.horizon, 1.0),
            slack / max(self.horizon, 1.0),
            prazo / max(self.horizon, 1.0),
            self._peso(c) / self._wmax,
            self._grau_saida(c) / 6.0,
            d_focus / 60.0,
        ], dtype=np.float32)

    def features_all(self, actions=None):
        """(ctx tiled + act features) p/ um lote de ações — conveniência DQN."""
        acts = self.valid_actions() if actions is None else actions
        if not acts:
            return np.zeros((0, self.CTX_DIM + self.ACT_DIM),
                            dtype=np.float32), []
        ctx = self.observe()
        X = np.stack([np.concatenate([ctx, self.action_features(a)])
                      for a in acts])
        return X.astype(np.float32), acts


if __name__ == "__main__":
    print("rl_env: DispatchEnv (Parte 1 do RL). "
          "Smoke test: python rl_env_test.py")
