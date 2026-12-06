#!/usr/bin/env python3
"""
test_estatistica.py — T17: testes estatísticos e indicadores de fronteira.

Casos com resposta conhecida: um método uniformemente melhor, métodos idênticos,
e geometrias de Pareto calculáveis à mão.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wildfire.experiments.estatistica import (cobertura, domina, friedman,
                                              hipervolume, pareto,
                                              ranks_medios, resumo_comparacao,
                                              wilcoxon_holm)


# ── postos e Friedman ─────────────────────────────────────────────────────────
def test_posto_medio_de_metodo_sempre_melhor_e_um():
    dados = {"bom": [1, 1, 1, 1, 1], "medio": [2, 2, 2, 2, 2],
             "ruim": [3, 3, 3, 3, 3]}
    r = ranks_medios(dados)
    assert r["bom"] == pytest.approx(1.0)
    assert r["ruim"] == pytest.approx(3.0)


def test_friedman_detecta_diferenca_sistematica():
    dados = {"bom": [1, 2, 1, 2, 1, 2, 1, 2],
             "medio": [5, 6, 5, 6, 5, 6, 5, 6],
             "ruim": [9, 10, 9, 10, 9, 10, 9, 10]}
    assert friedman(dados).significativo


def test_friedman_nao_acusa_diferenca_onde_nao_ha():
    rng = np.random.default_rng(0)
    base = rng.normal(size=20)
    dados = {f"m{i}": list(base + rng.normal(scale=1e-9, size=20))
             for i in range(3)}
    assert not friedman(dados).significativo


def test_friedman_exige_tres_metodos():
    with pytest.raises(ValueError):
        friedman({"a": [1, 2, 3], "b": [2, 3, 4]})


def test_amostras_desemparelhadas_sao_recusadas():
    with pytest.raises(ValueError):
        ranks_medios({"a": [1, 2, 3], "b": [1, 2]})


# ── pós-hoc com Holm ──────────────────────────────────────────────────────────
def test_holm_corrige_para_cima_e_e_monotono():
    dados = {"a": list(range(1, 13)),
             "b": [x + 5 for x in range(1, 13)],
             "c": [x + 10 for x in range(1, 13)]}
    saida = wilcoxon_holm(dados)
    assert len(saida) == 3
    for d in saida:
        assert d["p_holm"] >= d["p"] - 1e-12
    ps = [d["p_holm"] for d in saida]
    assert ps == sorted(ps), "p de Holm tem de ser não-decrescente"


def test_metodos_identicos_nao_diferem():
    dados = {"a": [1, 2, 3, 4, 5, 6], "b": [1, 2, 3, 4, 5, 6],
             "c": [1, 2, 3, 4, 5, 6]}
    assert not any(d["significativo"] for d in wilcoxon_holm(dados))


# ── dominância, Pareto, cobertura ─────────────────────────────────────────────
def test_dominancia():
    assert domina([1, 1], [2, 2])
    assert domina([1, 2], [1, 3])
    assert not domina([1, 3], [2, 2])       # troca: nenhum domina
    assert not domina([1, 1], [1, 1])       # iguais não se dominam


def test_pareto_mantem_so_a_frente():
    pontos = [[1, 5], [2, 3], [3, 1], [4, 6], [2, 4]]
    frente = pareto(pontos)
    assert sorted(map(list, frente)) == [[1, 5], [2, 3], [3, 1]]


def test_cobertura_e_assimetrica():
    A = [[1, 1]]
    B = [[2, 2], [3, 3]]
    assert cobertura(A, B) == 1.0
    assert cobertura(B, A) == 0.0


def test_cobertura_com_conjunto_vazio():
    assert cobertura([], [[1, 1]]) == 0.0
    assert cobertura([[1, 1]], []) == 0.0


# ── hipervolume ───────────────────────────────────────────────────────────────
def test_hipervolume_de_um_ponto_e_o_retangulo():
    assert hipervolume([[1.0, 1.0]], [3.0, 3.0]) == pytest.approx(4.0)


def test_hipervolume_de_dois_pontos_desconta_a_sobreposicao():
    # (1,2) -> 2x1=2 ; (2,1) -> 1x2=2 ; interseção (2,2) -> 1x1=1
    assert hipervolume([[1.0, 2.0], [2.0, 1.0]], [3.0, 3.0]) == pytest.approx(3.0)


def test_frente_melhor_tem_hipervolume_maior():
    ruim = [[2.0, 2.0]]
    boa = [[1.0, 1.0]]
    ref = [3.0, 3.0]
    assert hipervolume(boa, ref) > hipervolume(ruim, ref)


def test_ponto_pior_que_a_referencia_nao_conta():
    assert hipervolume([[5.0, 5.0]], [3.0, 3.0]) == 0.0


def test_resumo_sai_legivel():
    dados = {"a": [1, 2, 1, 2, 1, 2], "b": [3, 4, 3, 4, 3, 4],
             "c": [5, 6, 5, 6, 5, 6]}
    txt = resumo_comparacao(dados)
    assert "postos médios" in txt and "Friedman" in txt


# ══════════════════════════════════════════════════════════════════════════════
# Unidade de análise — regressão da pseudo-replicação
# ══════════════════════════════════════════════════════════════════════════════
# Erro real: reportei Friedman sobre 30 pares (instância, semente). Sementes da
# mesma instância são medidas repetidas, não blocos. Com a unidade correta,
# 11 de 15 comparações pós-hoc deixaram de ser significativas.
from wildfire.experiments.estatistica import agrega_sementes, dominancia


def test_agrega_reduz_a_uma_observacao_por_instancia():
    bruto = {"a": {0: [1, 2, 3], 1: [4, 5, 6]},
             "b": {0: [2, 2, 2], 1: [1, 1, 1]}}
    out = agrega_sementes(bruto)
    assert len(out["a"]) == 2, "sobrou mais de um valor por instância"
    assert out["a"] == [2.0, 5.0]


def test_agrega_melhor_pega_o_minimo():
    bruto = {"a": {0: [9, 3, 7]}, "b": {0: [1, 1, 1]}}
    assert agrega_sementes(bruto, "melhor")["a"] == [3.0]


def test_agrega_exige_as_mesmas_instancias():
    bruto = {"a": {0: [1], 1: [2]}, "b": {0: [1]}}
    with pytest.raises(ValueError):
        agrega_sementes(bruto)


def test_agrega_rejeita_agregacao_desconhecida():
    with pytest.raises(ValueError):
        agrega_sementes({"a": {0: [1]}}, "qualquer")


def test_deterministico_nao_muda_com_a_agregacao():
    """PRH e gulosas repetem entre sementes: toda agregação coincide."""
    bruto = {"prh": {0: [7, 7, 7], 1: [3, 3, 3]}}
    assert (agrega_sementes(bruto, "mediana")
            == agrega_sementes(bruto, "melhor")
            == agrega_sementes(bruto, "media"))


def test_pseudo_replicacao_infla_significancia():
    """O teste que prova o problema: os MESMOS dados, repetidos como se fossem
    blocos novos, produzem p menor. Se este teste falhar, a distinção entre as
    duas unidades de análise deixou de existir e algo está errado."""
    rng = np.random.default_rng(7)
    inst = {i: None for i in range(8)}
    a = {i: list(rng.normal(10, 1, 3)) for i in inst}
    b = {i: list(rng.normal(10.6, 1, 3)) for i in inst}
    c = {i: list(rng.normal(11.2, 1, 3)) for i in inst}
    correto = agrega_sementes({"a": a, "b": b, "c": c})
    inflado = {m: [v for i in inst for v in d[i]]
               for m, d in (("a", a), ("b", b), ("c", c))}
    p_correto = friedman(correto).p
    p_inflado = friedman(inflado).p
    assert p_inflado < p_correto, (
        "a pseudo-replicação deixou de inflar — verifique a agregação")


def test_dominancia_nao_depende_de_teste():
    """Quando o pós-hoc não conclui por n pequeno, a dominância ainda vale."""
    dados = {"bom": [1, 1, 1, 1], "ruim": [2, 2, 2, 2], "igual": [1, 1, 1, 1]}
    d = dominancia(dados, "bom")
    assert d["ruim"] == dict(melhor=0, pior=4, empate=0, n=4)
    assert d["igual"] == dict(melhor=0, pior=0, empate=4, n=4)


def test_dominancia_exige_referencia_valida():
    with pytest.raises(ValueError):
        dominancia({"a": [1, 2], "b": [2, 3]}, "inexistente")
