#!/usr/bin/env python3
"""
test_c1_dados.py — a troca das linhas do GRASP na C1 e as suas travas.

Dados sinteticos com 2 focos, conferiveis a mao. Cada trava tem de RECUSAR o
caso que ela existe para pegar (teste que nunca falhou nao provou nada), e a
troca valida tem de mexer so no GRASP.

    python -m pytest tests/test_c1_dados.py -v
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.experiments import c1_dados as D

C1_COLS = ["inst", "foco", "g_r", "metodo", "semente", "n_cand", "n_celulas",
           "ameacadas", "base_Z1", "Z1", "Z2_km2", "Z3", "Z4_min", "Zpop",
           "n_ataques", "viavel", "t_decisao_s", "t_resposta_min"]
NOVO_COLS = ["run_id", "commit", "inicio_sessao", "metodo", "versao", "config",
             "inst", "foco", "g_r", "semente", "base_Z1", "Z1", "Z2_km2", "Z3",
             "Z4_min", "Zpop", "n_ataques", "viavel", "t_decisao_s",
             "t_resposta_min", "lentidao_inst", "lentidao_janela"]
INC = {"alpha": 0.9, "tentativas_por_viz": 32}
PAD = {"alpha": 0.3, "tentativas_por_viz": 12}
FOCOS = (11, 22)


def _grava(p, cols, linhas):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(linhas)


def _c1():
    out = []
    for k, g in enumerate(FOCOS, 1):
        base = dict(inst=k, foco=g, n_cand=40 + k, n_celulas=100, ameacadas=30,
                    base_Z1=50.0, Z2_km2=1, Z3=1, Z4_min=1, Zpop=1, n_ataques=2,
                    viavel=1, t_decisao_s=20.0, t_resposta_min=60)
        for g_r in (1, 3):
            out.append(dict(base, g_r=g_r, metodo="feixe", semente="", Z1=40.0))
            for s in (0, 1, 2):
                out.append(dict(base, g_r=g_r, metodo="grasp", semente=s, Z1=45.0))
    return out


def _novo(z_cal=41.0, lent=1.1, cfg=INC, ctrl_z=45.0, sem_semente=None):
    out = []
    base = dict(run_id="r", commit="c", inicio_sessao="t", metodo="grasp",
                base_Z1=50.0, Z2_km2=2, Z3=2, Z4_min=2, Zpop=2, n_ataques=3,
                viavel=1, t_decisao_s=20.1, t_resposta_min=55,
                lentidao_inst=lent, lentidao_janela=lent)
    for k, g in enumerate(FOCOS, 1):
        out.append(dict(base, versao="padrao_controle", config=json.dumps(PAD),
                        inst=k, foco=g, g_r=1, semente=0, Z1=ctrl_z))
        for g_r in (1, 3):
            for s in (0, 1, 2):
                if (g, g_r, s) == sem_semente:
                    continue
                out.append(dict(base, versao="calibrado", config=json.dumps(cfg),
                                inst=k, foco=g, g_r=g_r, semente=s, Z1=z_cal))
    return out


@pytest.fixture
def pasta(tmp_path):
    (tmp_path / "smac").mkdir()
    json.dump({"incumbente": INC}, open(tmp_path / D.INC, "w", encoding="utf-8"))
    _grava(tmp_path / D.C1, C1_COLS, _c1())
    return tmp_path


def _rec(pasta, **kw):
    _grava(pasta / D.GRASP, NOVO_COLS, _novo(**kw))
    return D.le_c1(pasta)


def test_troca_valida_mexe_so_no_grasp(pasta):
    linhas, info = _rec(pasta)
    assert info["grasp"] == "calibrada" and info["controle"] == (2, 2)
    g = [x for x in linhas if x["metodo"] == "grasp"]
    f = [x for x in linhas if x["metodo"] == "feixe"]
    assert len(g) == 12 and all(float(x["Z1"]) == 41.0 for x in g)
    assert len(f) == 4 and all(float(x["Z1"]) == 40.0 for x in f)
    # o que e da instancia vem da C1; o que e do metodo, da campanha nova
    assert {x["n_cand"] for x in g} == {"41", "42"}
    assert {x["Z4_min"] for x in g} == {"2"} and {x["t_resposta_min"] for x in g} == {"55"}
    assert set(g[0]) == set(C1_COLS)


def test_sem_arquivo_devolve_a_original(pasta):
    linhas, info = D.le_c1(pasta)
    assert info["grasp"] != "calibrada" and "ausente" in info["motivo"]
    assert all(float(x["Z1"]) == 45.0 for x in linhas if x["metodo"] == "grasp")


@pytest.mark.parametrize("kw, motivo", [
    (dict(lent=1.3), "lentidao"),
    (dict(ctrl_z=44.0), "controle"),
    (dict(cfg=PAD), "configuracao"),
    (dict(sem_semente=(22, 3, 2)), "nao batem"),
])
def test_cada_trava_recusa_o_seu_caso(pasta, kw, motivo):
    linhas, info = _rec(pasta, **kw)
    assert info["grasp"] != "calibrada" and motivo in info["motivo"], info
    assert all(float(x["Z1"]) == 45.0 for x in linhas if x["metodo"] == "grasp")


def test_limite_da_tolerancia_dos_dois_lados(pasta):
    assert _rec(pasta, lent=D.TOLERANCIA)[1]["grasp"] == "calibrada"
    assert _rec(pasta, lent=D.TOLERANCIA + 0.001)[1]["grasp"] != "calibrada"


def test_pedido_sem_calibracao(pasta):
    _grava(pasta / D.GRASP, NOVO_COLS, _novo())
    linhas, info = D.le_c1(pasta, calibrado=False)
    assert all(float(x["Z1"]) == 45.0 for x in linhas if x["metodo"] == "grasp")
