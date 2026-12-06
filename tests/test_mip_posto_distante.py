#!/usr/bin/env python3
"""Regressão: guarnição em posto DISTANTE não pode tornar o MIP infactível.

O BUG (encontrado em 26/09/2026, corrigido no mesmo dia)
    A restrição da primeira perna era escrita sem relaxação por `x`:

        ta[u,p] >= n^r + viagem(posto, p) - M * Σ_q ordem[u,q,p]

    e portanto valia também para posições que a unidade NUNCA ataca. Uma
    unidade em posto distante recebia `ta >= 936 min` para uma posição
    qualquer; a janela de ataque indireto (22), que deveria estar desligada por
    `x = 0`, usa `T = 360` como big-M e não absorvia esse valor. O modelo
    ficava INFACTÍVEL na origem — o presolve do SCIP detectava antes de
    ramificar.

    Medido no foco 53462: das oito guarnições possíveis, só as dos postos 68 e
    70 mantinham o modelo factível, e o posto 70 escapava por 14,9 min. As
    instâncias que "funcionavam" funcionavam por sorte de geografia.

    Em [EA] esse piso não existe: os tempos de chegada se ligam apenas pela
    restrição (13), relaxada pela variável de arco. O termo `-M(1-x)` restaura
    isso — o piso só vale onde a unidade de fato ataca.

POR QUE O TESTE É CONSTRUÍDO ASSIM
    Basta UM posto longe o bastante para que `n^r + viagem + d^r` ultrapasse
    `b0 + T` em alguma célula coberta. Com o fixture `corredor` o fogo chega às
    células em 0, 10, 20, 30 e 40 min, então qualquer viagem acima de ~400 min
    dispara a condição.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from wildfire.core.ea_model import EA_DIRECT, EA_INDIRECT, Unit
from tests.test_auditoria_ea import corredor  # noqa: F401  (fixture do pytest)

pyscipopt = pytest.importorskip("pyscipopt")
from wildfire.optimize.mip_ea import solve_ea_mip  # noqa: E402

KW = dict(water_capacity=False, check_windows=False, check_safety=False)
LONGE = 900.0          # min: muito além do horizonte de chegada do fogo


def _resolve(inst, units):
    return solve_ea_mip(inst, units, 360.0, max_pos=4, time_limit=20,
                        solver="scip", **KW)


def test_posto_distante_nao_torna_infactivel(corredor):
    """O caso que quebrava: terceira unidade num posto longe."""
    corredor["travel_pos"] = {(e, k): (LONGE if e == 2 else 5.0)
                              for e in (0, 1, 2)
                              for k in range(corredor["n_nodes"])}
    units = [Unit(idx=0, resource=replace(EA_DIRECT, g_r=3), station_id=0),
             Unit(idx=1, resource=replace(EA_DIRECT, g_r=3), station_id=1),
             Unit(idx=2, resource=replace(EA_INDIRECT, g_r=3), station_id=2)]
    r = _resolve(corredor, units)
    assert "infeasible" not in str(r["status"]).lower(), (
        f"posto distante tornou o modelo infactível: {r['status']}")


def test_posto_distante_simplesmente_nao_e_usado(corredor):
    """Não basta ser factível: a unidade distante não deve atacar nada.

    Chegar a 900 min a uma célula que arde aos 40 é impossível — o modelo tem
    de deixá-la parada, não inventar um ataque inviável."""
    corredor["travel_pos"] = {(e, k): (LONGE if e == 2 else 5.0)
                              for e in (0, 1, 2)
                              for k in range(corredor["n_nodes"])}
    units = [Unit(idx=0, resource=replace(EA_DIRECT, g_r=3), station_id=0),
             Unit(idx=2, resource=replace(EA_INDIRECT, g_r=3), station_id=2)]
    r = _resolve(corredor, units)
    assert "infeasible" not in str(r["status"]).lower()
    rotas = r["plan"].routes
    assert not rotas.get(2), "unidade inalcançável recebeu ataque"


def test_todos_os_postos_proximos_continua_factivel(corredor):
    """Controle: sem posto distante, nada muda."""
    units = [Unit(idx=0, resource=replace(EA_DIRECT, g_r=3), station_id=0),
             Unit(idx=1, resource=replace(EA_DIRECT, g_r=3), station_id=1),
             Unit(idx=2, resource=replace(EA_INDIRECT, g_r=3), station_id=2)]
    r = _resolve(corredor, units)
    assert "infeasible" not in str(r["status"]).lower()
