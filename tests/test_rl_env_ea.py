#!/usr/bin/env python3
"""
test_rl_env_ea.py — o ambiente de ataque estendido concorda com o avaliador?

É O TESTE QUE O AMBIENTE LEGADO NÃO TEM, e por isso divergiu.
O `rl_env.py` mantém contabilidade própria da propagação e do que é ação
válida; quando a segurança da primeira perna foi ligada no avaliador em
27/09/2026, ele não acompanhou, e passou a aceitar ação que o avaliador
rejeita. Aqui, cada propriedade do ambiente é conferida CONTRA
`ea_model.evaluate`, que é quem pontua todos os métodos do artigo.

    python -m pytest tests/test_rl_env_ea.py -v
"""
from __future__ import annotations

import numpy as np
import pytest

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import Plan, evaluate
from wildfire.learning.rl_env_ea import EADispatchEnv

HORIZONTE = 360.0
KW = dict(water_capacity=False)


@pytest.fixture(scope="module")
def inst():
    from wildfire.databridge.dpr_instance import build_instance
    from wildfire.experiments.bancada import carrega_app
    from wildfire.experiments.run_gr import (HALF, N_POSTOS, ROS_MULT)
    app = carrega_app("Detalhada (~2 km)", vento_ms=12.0, vento_de=90.0)
    foco = 55553
    cx, cy = float(app._lons[foco]), float(app._lats[foco])
    return build_instance(app, (cx - HALF, cy - HALF, cx + HALF, cy + HALF),
                          [foco], n_stations=N_POSTOS, ros_mult=ROS_MULT)


@pytest.fixture
def env(inst):
    return EADispatchEnv(inst, g_r=3, horizon=HORIZONTE, seed=0)


def test_parametros_sao_os_do_modelo_estendido(env):
    """O ambiente legado usava t_fr infinito, g_r=10^6 e n_r=0."""
    for u in env.units:
        assert np.isfinite(u.resource.t_fr), "t^fr tem de ser finito"
        assert u.resource.t_fr == 180.0, "Tab. 2 de [EA]"
        assert u.resource.g_r == 3
    tipos = {u.resource.attack for u in env.units}
    assert tipos == {"direct", "indirect"}, "faltam os dois tipos de ataque"
    diretos = [u for u in env.units if u.resource.attack == "direct"]
    assert diretos[0].resource.n_r == 30.0, "preparo do direto"


def test_ha_acao_valida_no_inicio(env):
    acts = env.valid_actions()
    assert acts, "instância sem ação válida não serve de fixture"
    assert all(isinstance(a, tuple) and len(a) == 2 for a in acts)


def test_plano_do_ambiente_e_viavel_no_avaliador(env):
    """A propriedade que o ambiente legado quebra."""
    for _ in range(6):
        acts = env.valid_actions()
        if not acts:
            break
        env.step(acts[0])
    plano = env.plan()
    res = evaluate(env.inst, plano, HORIZONTE, **KW)
    assert res.feasible, res.violations


def test_Z1_do_ambiente_e_o_do_avaliador(env):
    """Sem contabilidade própria: o número do ambiente É o do avaliador."""
    acts = env.valid_actions()
    env.step(acts[0])
    res = evaluate(env.inst, env.plan(), HORIZONTE, **KW)
    assert env.Z1 == pytest.approx(res.Z1, abs=1e-9)


def test_teto_g_r_e_respeitado(env):
    for _ in range(40):
        acts = env.valid_actions()
        if not acts:
            break
        env.step(acts[0])
    for u in env.units:
        assert len(env.seqs.get(u.idx, [])) <= u.resource.g_r


def test_recompensa_acumulada_e_a_reducao_de_Z1(env):
    """Soma das recompensas + custo de viagem = Z1 inicial − Z1 final."""
    base, total, viagens = env.Z1, 0.0, 0.0
    for _ in range(6):
        acts = env.valid_actions()
        if not acts:
            break
        _o, r, _d, info = env.step(acts[0])
        total += r
        viagens += info["viagem"]
    assert total + env.lam * viagens == pytest.approx(base - env.Z1, abs=1e-6)


def test_acao_invalida_e_recusada(env):
    acts = set(env.valid_actions())
    u0 = env.units[0].idx
    fora = next((p for p in env.cand if (u0, p) not in acts), None)
    if fora is None:
        pytest.skip("todas as posições são válidas nesta instância")
    with pytest.raises(ValueError):
        env.step((u0, fora))


def test_posicao_nao_se_repete(env):
    for _ in range(9):
        acts = env.valid_actions()
        if not acts:
            break
        env.step(acts[0])
    todas = [p for seq in env.seqs.values() for p in seq]
    assert len(todas) == len(set(todas)), "posição atacada duas vezes"


def test_features_tem_a_dimensao_declarada(env):
    X, acts = env.features_all()
    assert X.shape[1] == env.CTX_DIM + env.ACT_DIM
    assert np.isfinite(X).all(), "característica não finita quebra o treino"
    assert len(acts) == X.shape[0], "uma linha por ação, na mesma ordem"


def test_ataques_restantes_entra_nas_features(env):
    """A grandeza que separa ataque estendido de inicial não pode sumir."""
    a = env.valid_actions()[0]
    antes = env.action_features(a)[6]
    env.step(a)
    depois = env.action_features((a[0], env.valid_actions()[0][1])) \
        if any(x[0] == a[0] for x in env.valid_actions()) else None
    if depois is not None:
        assert depois[6] < antes, "restam menos ataques e a feature não caiu"
