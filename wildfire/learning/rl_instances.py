#!/usr/bin/env python3
"""
rl_instances.py — Parte 2 do RL: amostrador de incidentes REALISTAS para o
DispatchEnv, sobre a grade fina de MG com vento ECMWF SEMPRE FRESCO.

POLÍTICA DE VENTO (exigência do projeto):
  • O campo de vento vem SEMPRE da rede (ECMWF IFS open-data, último ciclo).
  • Cache em disco só é reutilizado se for DO MESMO DIA (UTC) — reuso
    intradiário evita martelar o servidor durante um treino com milhares de
    episódios, sem perder o realismo do dia.
  • Campos de dias anteriores NUNCA são reutilizados: se o download falhar e
    não existir cache de hoje, o sampler LEVANTA ERRO (sem fallback obsoleto).

Fluxo:
    sampler = IncidentSampler(resolution="Detalhada (~2 km)", seed=0)
    inst, ctx = sampler.sample()              # incidente realista
    env = sampler.make_env(inst, ctx)         # DispatchEnv pronto p/ DQN
    sampler.refresh_wind()                    # força novo download (mesmo dia)
"""
from __future__ import annotations
import datetime as _dt
from pathlib import Path
import numpy as np
from scipy.interpolate import RegularGridInterpolator

import earthkit.data
import wildfire.core.simulador_hexagonal as S
from wildfire.databridge.dpr_instance import build_instance
from wildfire.databridge.dpr_benchmark import build_app_headless
from wildfire.learning.rl_env import DispatchEnv

from wildfire.paths import WIND_CACHE as WIND_CACHE_DIR
_MID_FPM = 0.4 * 196.85          # m/s → ft/min midflame (igual ao simulador)


# ── Vento fresco (política: só do dia) ──────────────────────────────────────────
def _today_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d")


def fetch_wind_fresh(force_download: bool = False) -> dict:
    """Devolve o campo de vento DO DIA: baixa do ECMWF (ou reusa cache de hoje).

    Levanta RuntimeError se a rede falhar e não houver campo de hoje — campos
    de dias anteriores são descartados, nunca reutilizados."""
    WIND_CACHE_DIR.mkdir(exist_ok=True)
    today = _today_utc()

    # remove caches de dias anteriores (política: nunca reutilizar)
    for p in WIND_CACHE_DIR.glob("wind_*.npz"):
        if not p.stem.startswith(f"wind_{today}"):
            try:
                p.unlink()
            except OSError:
                pass

    todays = sorted(WIND_CACHE_DIR.glob(f"wind_{today}_*.npz"))
    if todays and not force_download:
        d = np.load(todays[-1], allow_pickle=False)
        return dict(lat=d["lat"], lon=d["lon"], u10=d["u10"], v10=d["v10"],
                    stamp=todays[-1].stem)

    try:
        ds    = earthkit.data.from_source(
            "ecmwf-open-data", param=["10u", "10v"], step=0, date=-1)
        ll    = ds.sel(shortName="10u")[0].to_latlon()
        lat_w = ll["lat"][:, 0][::-1].copy()
        lon_w = ll["lon"][0, :].copy()
        u10   = ds.sel(shortName="10u")[0].to_numpy()[::-1, :].copy()
        v10   = ds.sel(shortName="10v")[0].to_numpy()[::-1, :].copy()
    except Exception as exc:
        if todays:                       # rede caiu agora, mas há campo DE HOJE
            d = np.load(todays[-1], allow_pickle=False)
            return dict(lat=d["lat"], lon=d["lon"], u10=d["u10"], v10=d["v10"],
                        stamp=todays[-1].stem + " (cache de hoje; rede falhou)")
        raise RuntimeError(
            "Vento fresco indisponível: download ECMWF falhou e não há campo "
            f"de hoje ({today}). Política do projeto proíbe usar dias "
            f"anteriores. Erro: {exc}") from exc

    stamp = f"wind_{today}_{_dt.datetime.now(_dt.timezone.utc):%H%M}"
    np.savez_compressed(WIND_CACHE_DIR / f"{stamp}.npz",
                        lat=lat_w, lon=lon_w, u10=u10, v10=v10)
    return dict(lat=lat_w, lon=lon_w, u10=u10, v10=v10, stamp=stamp)


# ── Amostrador de incidentes ────────────────────────────────────────────────────
class IncidentSampler:
    """Gera incidentes realistas (instância + contexto) na grade fina de MG."""

    def __init__(
        self,
        resolution: str = "Detalhada (~2 km)",
        seed: int | None = None,
        half_deg: float = 0.30,
        n_stations: int = 6,
        protect_weight: float = 50.0,
        app=None,
    ) -> None:
        self.rng        = np.random.default_rng(seed)
        self.half_deg   = float(half_deg)
        self.n_stations = int(n_stations)
        self.protect_weight = float(protect_weight)
        # grade SEM vento embutido (skip_wind) — o vento entra fresco abaixo
        self.app = app if app is not None else build_app_headless(
            resolution, skip_wind=True)
        self.wind = None
        self.refresh_wind()
        self._comb = np.where(self.app._fuel_ids > 0)[0]

    def refresh_wind(self, force_download: bool = False) -> str:
        """(Re)baixa o vento do dia e interpola na grade."""
        self.wind = fetch_wind_fresh(force_download=force_download)
        pts = np.column_stack([self.app._lats, self.app._lons])
        gi_u = RegularGridInterpolator(
            (self.wind["lat"], self.wind["lon"]), self.wind["u10"],
            bounds_error=False, fill_value=0.0)
        gi_v = RegularGridInterpolator(
            (self.wind["lat"], self.wind["lon"]), self.wind["v10"],
            bounds_error=False, fill_value=0.0)
        self._u10 = gi_u(pts)            # m/s por hexágono
        self._v10 = gi_v(pts)
        self.app._U_fpm = self._u10 * _MID_FPM
        self.app._V_fpm = self._v10 * _MID_FPM
        self._wind_speed = np.hypot(self._u10, self._v10)   # m/s por hexágono
        return self.wind["stamp"]

    def _ctx_at(self, hex_idx: int, moist: float, ros: float) -> dict:
        u = float(self._u10[hex_idx]); v = float(self._v10[hex_idx])
        speed = float(np.hypot(u, v))
        from_deg = float(np.degrees(np.arctan2(-u, -v)) % 360.0)
        return dict(wind_ms=speed, wind_from_deg=from_deg,
                    moist=moist, ros=ros)

    def sample(self, severity: str | None = None,
               wind_bias: bool = True) -> tuple[dict, dict]:
        """Um incidente: (instância p/ DispatchEnv, contexto real do ponto).

        severity: nome em FIRE_SEVERITY ou None (sorteia). O vento usado na
        propagação é o campo REAL do dia (sem multiplicador sintético).
        wind_bias=True enviesa a IGNIÇÃO para células onde o vento real de hoje é
        mais forte — i.e., treina nos focos com risco real de propagação no dia
        (continua sendo o vento real; só foca onde há o que conter)."""
        if severity is None:
            severity = str(self.rng.choice(list(S.FIRE_SEVERITY.keys())))
        moist, _wind_mult, ros = S.FIRE_SEVERITY[severity]

        if wind_bias:
            sp = self._wind_speed[self._comb]
            p = sp ** 3                      # favorece fortemente os ventosos
            tot = float(p.sum())
            if tot > 0:
                g = int(self.rng.choice(self._comb, p=p / tot))
            else:
                g = int(self._comb[self.rng.integers(len(self._comb))])
        else:
            g = int(self._comb[self.rng.integers(len(self._comb))])
        cx = float(self.app._lons[g]); cy = float(self.app._lats[g])
        bbox = (cx - self.half_deg, cy - self.half_deg,
                cx + self.half_deg, cy + self.half_deg)
        inst = build_instance(
            self.app, bbox, [g], n_stations=self.n_stations,
            moist_mult=moist, wind_mult=1.0, ros_mult=ros,
            protect_weight=self.protect_weight)
        ctx = self._ctx_at(g, moist, ros)
        ctx["severity"] = severity
        ctx["wind_stamp"] = self.wind["stamp"]
        return inst, ctx

    def make_env(self, inst: dict, ctx: dict, n_resources: int = 3,
                 horizon: float = 120.0, seed: int | None = None) -> DispatchEnv:
        return DispatchEnv(inst, n_resources=n_resources, horizon=horizon,
                           ctx=ctx, seed=seed)


# ── Persistência opcional de instâncias (reprodutibilidade) ────────────────────
def save_instance(inst: dict, ctx: dict, path: str | Path) -> None:
    arcs = np.array(inst["fire_arcs"], dtype=float)
    tkeys = np.array([(s, i) for (s, i) in inst["travel"]], dtype=np.int64)
    tvals = np.array([inst["travel"][k] for k in inst["travel"]], dtype=float)
    np.savez_compressed(
        Path(path),
        lons=inst["lons"], lats=inst["lats"], fuel_id=inst["fuel_id"],
        node_weight=inst["node_weight"], protected=inst["protected"],
        node_flame=np.asarray(inst.get("node_flame",
                                       np.zeros(len(inst["lons"])))),
        node_global=np.array(inst["node_global"]), arcs=arcs,
        foci=np.array(inst["foci"]), stations=np.array(inst["stations"]),
        travel_keys=tkeys, travel_vals=tvals,
        bbox=np.array(inst["bbox"]),
        params=np.array([inst["params"][k] for k in sorted(inst["params"])]),
        param_names=np.array(sorted(inst["params"]), dtype="U24"),
        # porte da instância (T4): |N^f|,|A^f|,|N^r|,|A^r| — alimenta a tabela
        # de tamanhos de rede do artigo
        sizes=np.array([inst.get("sizes", {}).get(k, 0)
                        for k in ("N_f", "A_f", "N_r", "A_r", "n_stations")],
                       dtype=np.int64),
        ctx_vals=np.array([ctx["wind_ms"], ctx["wind_from_deg"],
                           ctx["moist"], ctx["ros"]]),
        severity=np.array([ctx.get("severity", "?")], dtype="U24"),
        wind_stamp=np.array([ctx.get("wind_stamp", "?")], dtype="U40"))


def load_instance(path: str | Path) -> tuple[dict, dict]:
    d = np.load(Path(path), allow_pickle=False)
    travel = {(int(s), int(i)): float(t)
              for (s, i), t in zip(d["travel_keys"], d["travel_vals"])}
    params = {str(n): float(v)
              for n, v in zip(d["param_names"], d["params"])}
    node_flame = (d["node_flame"] if "node_flame" in d.files
                  else np.zeros(len(d["lons"])))
    # instâncias gravadas antes de T4 não trazem `sizes`: o que dá para
    # reconstruir (rede de fogo) é reconstruído; o que não dá fica em 0
    if "sizes" in d.files:
        sz = [int(v) for v in d["sizes"]]
    else:
        sz = [len(d["lons"]), len(d["arcs"]), 0, 0, len(d["stations"])]
    sizes = dict(zip(("N_f", "A_f", "N_r", "A_r", "n_stations"), sz))
    inst = dict(
        n_nodes=len(d["lons"]), lons=d["lons"], lats=d["lats"], sizes=sizes,
        fuel_id=d["fuel_id"], node_weight=d["node_weight"],
        node_flame=node_flame,
        protected=d["protected"], node_global=d["node_global"].tolist(),
        fire_arcs=[(int(i), int(j), float(t)) for i, j, t in d["arcs"]],
        foci=d["foci"].tolist(), stations=d["stations"].tolist(),
        travel=travel, params=params, bbox=tuple(d["bbox"]))
    cv = d["ctx_vals"]
    ctx = dict(wind_ms=float(cv[0]), wind_from_deg=float(cv[1]),
               moist=float(cv[2]), ros=float(cv[3]),
               severity=str(d["severity"][0]),
               wind_stamp=str(d["wind_stamp"][0]))
    return inst, ctx


if __name__ == "__main__":
    print("rl_instances: amostrador realista (Parte 2). Vento sempre fresco "
          "(política: só campos do dia).")
