# -*- coding: utf-8 -*-
"""A campanha C1 como o artigo a usa: GRASP com a configuracao calibrada.

O PROBLEMA
    A C1 (`c1_metodos.csv`, 27-30/09/2026) rodou todos os metodos com a
    configuracao escolhida a mao. A calibracao com o SMAC3 (21/11/2026) mudou
    de forma mensuravel so o GRASP, e as linhas dele foram refeitas com o
    incumbente em `c1_grasp_calibrado.csv` (`calibra_smac c1`). As tabelas
    (`paper/gera_numeros.py`) e as figuras (`fig_c1_*`) tem de usar as MESMAS
    linhas: por isso a troca mora aqui, num lugar so.
A REGRA
    So troca se o arquivo novo passar nas travas abaixo. Senao devolve a C1
    original, com o motivo, e quem chamou avisa.
    1. nome final (o .parcial e execucao inacabada);
    2. cobre os mesmos focos da C1, com g^r e sementes da C1;
    3. toda linha viavel e com lentidao_janela <= TOLERANCIA;
    4. o controle (configuracao padrao, g^r = 1, semente 0) reproduz a C1 em
       pelo menos CONTROLE_MIN das instancias;
    5. a configuracao gravada e a do incumbente do SMAC.
O QUE NAO E
    Nao altera `c1_metodos.csv`: a verificacao 3 do SMAC compara com a C1
    ORIGINAL, e ela continua lendo o arquivo antigo.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from wildfire.paths import RL_DATA

C1, GRASP, INC = "c1_metodos.csv", "c1_grasp_calibrado.csv", "smac/incumbente_grasp.json"
TOLERANCIA = 1.25            # a mesma do pre-voo (calibra_smac.PREVOO_TOLERANCIA)
CONTROLE_MIN = 0.85          # a mesma de calibra_smac.C1_CONTROLE_MIN
# colunas que sao da INSTANCIA, nao do metodo: copiadas da C1
DA_INSTANCIA = ("n_cand", "n_celulas", "ameacadas")


def _le(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def grasp_calibrado(c1: list[dict], dados: Path = RL_DATA):
    """(linhas no formato da C1, info) ou (None, info com o motivo)."""
    info = {"grasp": "configuracao a mao (C1 original)"}
    arq = Path(dados) / GRASP
    if not arq.exists():
        info["motivo"] = "%s ausente (a campanha terminou?)" % arq.name
        return None, info
    novo = _le(arq)
    cal = [x for x in novo if x["versao"] == "calibrado"]
    ctrl = [x for x in novo if x["versao"] == "padrao_controle"]
    chave = lambda x: (int(float(x["foco"])), int(x["g_r"]), x["semente"])
    orig = {chave(x): x for x in c1 if x["metodo"] == "grasp"}
    if {chave(x) for x in cal} != set(orig):
        info["motivo"] = "focos, g^r ou sementes nao batem com a C1"
        return None, info
    if any(x["viavel"] != "1" for x in novo):
        info["motivo"] = "ha linha inviavel"
        return None, info
    lent = [float(x["lentidao_janela"]) for x in novo]
    if max(lent) > TOLERANCIA:
        info["motivo"] = "lentidao %.2fx acima de %.2fx" % (max(lent), TOLERANCIA)
        return None, info
    iguais = sum(1 for x in ctrl
                 if abs(float(x["Z1"]) - float(orig[chave(x)]["Z1"])) < 1e-9)
    if not ctrl or iguais < CONTROLE_MIN * len(ctrl):
        info["motivo"] = "controle reproduz a C1 em %d de %d" % (iguais, len(ctrl))
        return None, info
    inc = json.load(open(Path(dados) / INC, encoding="utf-8"))["incumbente"]
    if any(json.loads(x["config"]) != inc for x in cal):
        info["motivo"] = "configuracao gravada difere do incumbente"
        return None, info
    linhas = []
    for x in cal:
        o = orig[chave(x)]
        y = dict(o)                                   # formato e colunas da C1
        y.update({k: x[k] for k in o if k in x and k not in DA_INSTANCIA
                  and k not in ("inst", "foco", "metodo")})
        linhas.append(y)
    info = dict(grasp="calibrada", config=inc, controle=(iguais, len(ctrl)),
                lentidao=(min(lent), max(lent)), arquivo=arq,
                run_ids=sorted({x["run_id"] for x in novo}))
    return linhas, info


def le_c1(dados: Path = RL_DATA, calibrado: bool = True) -> tuple[list[dict], dict]:
    """As linhas da C1; com `calibrado`, as do GRASP vem da campanha nova."""
    c1 = _le(Path(dados) / C1)
    if not calibrado:
        return c1, {"grasp": "configuracao a mao (pedido)"}
    novas, info = grasp_calibrado(c1, dados)
    if novas is None:
        print("AVISO: GRASP da C1 original (%s)" % info["motivo"], file=sys.stderr)
        return c1, info
    return [x for x in c1 if x["metodo"] != "grasp"] + novas, info
