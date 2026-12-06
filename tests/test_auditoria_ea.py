#!/usr/bin/env python3
"""
AUDITORIA do avaliador contra as restrições de [EA] declaradas no artigo.

Não relê o código: constrói um VERIFICADOR INDEPENDENTE e confronta. Onze dos
doze erros deste projeto foram pegos assim, e nenhum por releitura atenta
(ver .claude/skills/revisao-cientifica/references/erros-cometidos.md).

Cada teste aponta para a restrição numerada em
`paper/trecho_B_metodos_e_mip_detalhado.tex`, para que a auditoria possa ser
refeita quando o texto mudar.

O que se audita:
    (6)      teto g^r de ataques por unidade
    (7)-(8)  saída após preparo e encadeamento das pernas
    (10)     retenção durante o ataque
    (11)-(12) propagação com atraso t^fr
    (14)     segurança nos nós visitados
    (15)-(16) janela do ataque DIRETO
    (17)-(18) janela do ataque INDIRETO
    (19)     célula queimada até o horizonte
    Z1,Z3,Z4 objetivos
"""
from __future__ import annotations

import heapq
from dataclasses import replace

import numpy as np
import pytest

from wildfire.core import ea_model as EA
from wildfire.core.ea_model import (BARRIER_DIRECT, EA_DIRECT, EA_INDIRECT,
                                    Plan, Unit, evaluate)

INF = float("inf")


# ══════════════════════════════════════════════════════════════════════════════
# Verificador independente
# ══════════════════════════════════════════════════════════════════════════════
def dijkstra_ref(n, arcs, foci, delay_out):
    """Chegada do fogo, reimplementada do zero a partir de (11)-(12).

    Deliberadamente ingênuo e independente de `ea_model`: se os dois
    concordarem, é improvável que ambos errem do mesmo jeito.
    """
    dist = [INF] * n
    fila = []
    for f in foci:
        dist[f] = 0.0                                   # (11)
        heapq.heappush(fila, (0.0, f))
    viz = {}
    for i, j, m in arcs:
        viz.setdefault(i, []).append((j, m))
    while fila:
        d, i = heapq.heappop(fila)
        if d > dist[i] + 1e-12:
            continue
        atraso = delay_out[i]
        if not np.isfinite(atraso):
            continue                                    # arco de saída bloqueado
        for j, m in viz.get(i, []):
            nd = d + m + atraso                         # (12)
            if nd < dist[j] - 1e-12:
                dist[j] = nd
                heapq.heappush(fila, (nd, j))
    return np.array(dist)


def atrasos_ref(inst, plan, units, a_r):
    """delay_out por célula, a partir das posições atacadas."""
    delay = np.zeros(inst["n_nodes"])
    for a in plan.attacks:
        res = units[a.unit].resource
        for c in EA.covered_cells(inst, a.pos, res.a_r_m):
            if res.t_fr == INF:
                delay[int(c)] = INF
            elif np.isfinite(delay[int(c)]):
                delay[int(c)] += res.t_fr
    return delay


# ══════════════════════════════════════════════════════════════════════════════
# Instância sintética controlada: corredor de células em linha
# ══════════════════════════════════════════════════════════════════════════════
@pytest.fixture
def corredor():
    """5 células em fila, fogo na 0, 1 posição de ataque por célula.

    Tempo de travessia 10 min por arco: o fogo livre chega em 0,10,20,30,40.
    Posições coincidem com as células (raio pequeno cobre exatamente uma).
    """
    n = 5
    lons = np.array([-44.0 - 0.05 * i for i in range(n)])
    lats = np.full(n, -19.0)
    arcs = [(i, i + 1, 10.0) for i in range(n - 1)]
    inst = {
        "n_nodes": n,
        "node_global": list(range(n)),
        "lons": lons, "lats": lats,
        "fire_arcs": arcs,
        "foci": [0],
        "node_weight": np.ones(n),
        "protected": np.zeros(n, dtype=bool),
        "stations": [0, 1, 2],
        "res_net": {"lons": lons.copy(), "lats": lats.copy(),
                    "arcs": [(i, i + 1, 300.0) for i in range(n - 1)]
                            + [(i + 1, i, 300.0) for i in range(n - 1)]},
        "travel_pos": {(e, k): 5.0 for e in (0, 1, 2) for k in range(n)},
        "params": {"m_per_lat": 111320.0, "m_per_lon": 105000.0,
                   "hex_area_km2": 10.0, "speed_offroad_mpm": 500.0,
                   "ea_attack_radius_m": 100.0, "ea_safety_radius_m": 100.0},
        "sizes": {"N_f": n, "A_f": len(arcs), "N_r": n, "A_r": 2 * (n - 1)},
    }
    return inst


def _unidade(rec, g_r=3, station=0, idx=0):
    return Unit(idx=idx, resource=replace(rec, g_r=g_r), station_id=station)


# ── (11)-(12) propagação ─────────────────────────────────────────────────────
def test_fogo_livre_confere_com_dijkstra_independente(corredor):
    livre = EA.free_arrival(corredor)
    ref = dijkstra_ref(5, corredor["fire_arcs"], [0], np.zeros(5))
    assert np.allclose(livre, ref)
    assert np.allclose(livre, [0, 10, 20, 30, 40]), "corredor mal construído"


def test_atraso_bloqueia_arcos_que_SAEM_da_celula(corredor):
    """`delay_out` atrasa a saída, não a chegada. A célula atacada AINDA queima
    no tempo dela — o que muda é o que vem depois. Confundir isso inverteria a
    leitura de todas as janelas."""
    u = _unidade(BARRIER_DIRECT)          # t_fr = INF
    plan = Plan.from_sequences([u], {0: [2]})
    r = evaluate(corredor, plan, 360.0, water_capacity=False,
                 check_windows=False, check_safety=False)
    assert np.isfinite(r.t_fire[2]), "a célula atacada deixou de queimar"
    assert r.t_fire[2] == pytest.approx(20.0), "chegada na atacada mudou"
    assert not np.isfinite(r.t_fire[3]), "a barreira não bloqueou a jusante"


def test_propagacao_com_atraso_confere_com_referencia(corredor):
    u = _unidade(EA_DIRECT)               # t_fr finito
    plan = Plan.from_sequences([u], {0: [1]})
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False, check_safety=False)
    ref = dijkstra_ref(5, corredor["fire_arcs"], [0],
                       atrasos_ref(corredor, plan, {0: u},
                                   EA_DIRECT.a_r_m))
    assert np.allclose(r.t_fire, ref, equal_nan=True)


# ── (6) teto de ataques ──────────────────────────────────────────────────────
def test_teto_g_r_e_violacao(corredor):
    u = _unidade(BARRIER_DIRECT, g_r=2)
    plan = Plan.from_sequences([u], {0: [1, 2, 3]})
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False, check_safety=False)
    assert not r.feasible
    assert any("g_r" in v for v in r.violations)


# ── (7)-(8), (10) cronologia da rota ─────────────────────────────────────────
def test_rota_acumula_tempo_entre_pernas(corredor):
    """Bug real deste projeto: o múltiplo ataque saía DE GRAÇA porque a perna
    seguinte não partia do instante da anterior."""
    u = _unidade(BARRIER_DIRECT)
    plan = Plan.from_sequences([u], {0: [1, 3]})
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False, check_safety=False)
    a1, a2 = r.plan.routes[0]
    assert a2.t_arrive > a1.t_depart, "2ª perna não partiu do fim da 1ª"
    passeio = EA.move_time(corredor, 1, 3, u.resource)
    assert a2.t_arrive == pytest.approx(a1.t_depart + passeio)


def test_primeira_perna_parte_apos_o_preparo(corredor):
    """(7): a unidade só deixa o posto depois de n^r."""
    rec = replace(BARRIER_DIRECT, n_r=25.0)
    u = Unit(idx=0, resource=replace(rec, g_r=3), station_id=0)
    plan = Plan.from_sequences([u], {0: [1]})
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False, check_safety=False)
    a = r.plan.routes[0][0]
    assert a.t_arrive == pytest.approx(25.0 + 5.0)   # n^r + viagem


def test_ataque_retem_a_unidade_por_d_r(corredor):
    """(10): a unidade fica na posição pela duração do ataque."""
    rec = replace(BARRIER_DIRECT, d_r=17.0)
    u = Unit(idx=0, resource=replace(rec, g_r=3), station_id=0)
    plan = Plan.from_sequences([u], {0: [4]})        # célula que não queima cedo
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False, check_safety=False)
    a = r.plan.routes[0][0]
    assert a.t_depart - a.t_arrive >= 17.0 - 1e-9


# ── (15) janela do ataque DIRETO ─────────────────────────────────────────────
def test_direto_chegando_depois_do_fogo_e_inviavel(corredor):
    """(15): a unidade direta tem de chegar ANTES do fogo na célula coberta.

    Célula 1 queima em 10 min; com preparo de 60 min a unidade chega em 65.
    """
    rec = replace(BARRIER_DIRECT, n_r=60.0)
    u = Unit(idx=0, resource=replace(rec, g_r=3), station_id=0)
    plan = Plan.from_sequences([u], {0: [1]})
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False)
    assert not r.feasible, "chegou depois do fogo e passou"
    assert any("depois do fogo" in v for v in r.violations)


def test_direto_chegando_antes_do_fogo_e_viavel(corredor):
    u = _unidade(BARRIER_DIRECT)          # n_r = 0, chega em 5 min
    plan = Plan.from_sequences([u], {0: [1]})         # fogo em 10 min
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False)
    assert r.feasible, r.violations


# ── (17)-(18) janela do ataque INDIRETO ──────────────────────────────────────
def test_indireto_precisa_concluir_antes_do_fogo(corredor):
    """(17): chegada + d^r <= chegada do fogo."""
    rec = replace(EA_INDIRECT, n_r=0.0, d_r=100.0, t_fr=INF, a_r_m=100.0)
    u = Unit(idx=0, resource=replace(rec, g_r=3), station_id=0)
    plan = Plan.from_sequences([u], {0: [1]})         # fogo em 10 min
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False)
    assert not r.feasible
    assert any("conclui a obra" in v for v in r.violations)


# ── (19) e objetivos ─────────────────────────────────────────────────────────
def test_queimada_e_exatamente_quem_chega_ate_o_horizonte(corredor):
    """(19): y_i = 1 sse t^f_i <= T."""
    u = _unidade(BARRIER_DIRECT)
    plan = Plan.from_sequences([u], {})
    for T in (5.0, 15.0, 25.0, 100.0):
        r = evaluate(corredor, plan, T, water_capacity=False)
        esperado = {i for i in range(5) if EA.free_arrival(corredor)[i] <= T}
        assert r.burned == esperado, f"T={T}"
        assert r.Z1 == pytest.approx(len(esperado))


def test_Z3_conta_unidades_acionadas_nao_ataques(corredor):
    """Erro real deste projeto: afirmei que a perna extra custa Z3. Não custa —
    Z3 conta UNIDADES, e é Z4 que separa planos com o mesmo Z1."""
    u = _unidade(BARRIER_DIRECT)
    um = evaluate(corredor, Plan.from_sequences([u], {0: [3]}), 10_000.0,
                  water_capacity=False, check_windows=False, check_safety=False)
    dois = evaluate(corredor, Plan.from_sequences([u], {0: [3, 4]}), 10_000.0,
                    water_capacity=False, check_windows=False,
                    check_safety=False)
    assert um.Z3 == dois.Z3, "Z3 mudou com o número de ataques"
    assert dois.Z4 > um.Z4, "Z4 não penalizou a perna extra"


def test_Z4_e_ida_e_volta_ao_posto_sem_o_preparo(corredor):
    """Z4 = t^{ru,a}_{l^r} - t^{ru,b}_{l^r}: volta ao posto menos a saída."""
    u = _unidade(BARRIER_DIRECT)
    r = evaluate(corredor, Plan.from_sequences([u], {0: [2]}), 10_000.0,
                 water_capacity=False, check_windows=False, check_safety=False)
    a = r.plan.routes[0][0]
    volta = EA._first_leg_min(corredor, u, 2)
    assert r.Z4 == pytest.approx(a.t_depart + volta - u.resource.n_r)


def test_plano_vazio_nao_gasta_recurso(corredor):
    u = _unidade(BARRIER_DIRECT)
    r = evaluate(corredor, Plan([u], {}), 100.0, water_capacity=False)
    assert r.Z3 == 0.0 and r.Z4 == 0.0 and r.n_attacks == 0
    assert r.feasible


# ══════════════════════════════════════════════════════════════════════════════
# (14) SEGURANÇA — a lacuna que a auditoria procura
# ══════════════════════════════════════════════════════════════════════════════
def test_seguranca_e_checada_entre_posicoes_de_ataque(corredor):
    """Da 2ª perna em diante o caminho é percorrido e a segurança, verificada."""
    rec = replace(BARRIER_DIRECT, s_r_m=1e7)   # tudo fica inseguro
    u = Unit(idx=0, resource=replace(rec, g_r=3), station_id=0)
    plan = Plan.from_sequences([u], {0: [4, 0]})   # volta para junto do fogo
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False)
    assert not r.feasible, "travessia insegura entre posições passou"


def test_LACUNA_seguranca_da_PRIMEIRA_perna_nao_e_checada(corredor):
    """DOCUMENTA UMA RELAXAÇÃO CONHECIDA, não um comportamento desejado.

    O artigo afirma (14) para 'qualquer nó visitado'. O avaliador só verifica a
    partir da 2ª perna, porque `travel_pos` guarda o TEMPO posto->posição e
    descarta o CAMINHO: não há por onde andar.

    Consequência: um plano cuja primeira perna atravesse o fogo é aceito. A
    relaxação atinge todos os métodos igualmente (comparações seguem válidas),
    mas a afirmação 'zero planos inviáveis' é mais fraca do que parece e tem de
    ser declarada no artigo.

    Se algum dia a primeira perna passar a ser verificada, este teste falha —
    e aí é só invertê-lo.
    """
    rec = replace(BARRIER_DIRECT, s_r_m=1e7, n_r=0.0)
    u = Unit(idx=0, resource=replace(rec, g_r=3), station_id=0)
    plan = Plan.from_sequences([u], {0: [4]})
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False, check_safety=True)
    assert r.feasible, (
        "a primeira perna passou a ser verificada — ótimo! "
        "inverta este teste e atualize o artigo")


# ══════════════════════════════════════════════════════════════════════════════
# TIPO DO ATAQUE DERIVADO DA DISTÂNCIA À FRENTE DE FOGO
# ══════════════════════════════════════════════════════════════════════════════
# DIVERGÊNCIA DECLARADA de [EA]: lá o tipo é do RECURSO (R particionado em D e
# E); aqui pode ser derivado da geometria de cada ataque. Motivo operacional: a
# mesma guarnição ataca a chama quando está sobre ela e abre aceiro quando está
# à frente dela. Com o tipo fixo, uma unidade "indireta" colada na frente era
# avaliada pelas janelas do indireto, o que não descreve nada real.
def test_dist_frente_e_infinita_antes_do_fogo(corredor):
    """Em t antes de qualquer queima não há frente: distância infinita."""
    tf = EA.free_arrival(corredor)          # 0, 10, 20, 30, 40
    assert EA.dist_frente(corredor, 4, -1.0, tf) == INF


def test_dist_frente_mede_ate_a_celula_mais_proxima_ja_queimada(corredor):
    tf = EA.free_arrival(corredor)
    # em t=0 só a célula 0 queimou; a posição 0 coincide com ela
    assert EA.dist_frente(corredor, 0, 0.0, tf) == pytest.approx(0.0, abs=1.0)
    # em t=0, a posição 4 está a 4 células de distância da frente
    longe = EA.dist_frente(corredor, 4, 0.0, tf)
    assert longe > 10_000, longe


def test_dist_frente_encolhe_conforme_o_fogo_avanca(corredor):
    """A frente se aproxima: a mesma posição fica cada vez mais perto dela."""
    tf = EA.free_arrival(corredor)
    d = [EA.dist_frente(corredor, 4, t, tf) for t in (0.0, 10.0, 20.0, 40.0)]
    assert all(b <= a + 1e-9 for a, b in zip(d, d[1:])), d
    assert d[-1] == pytest.approx(0.0, abs=1.0)   # o fogo chegou à posição


def test_tipo_perto_da_frente_e_direto(corredor):
    tf = EA.free_arrival(corredor)
    assert EA.tipo_do_ataque(corredor, 0, 0.0, tf, limiar_m=1000.0) == "direct"


def test_tipo_longe_da_frente_e_indireto(corredor):
    tf = EA.free_arrival(corredor)
    assert EA.tipo_do_ataque(corredor, 4, 0.0, tf, limiar_m=1000.0) == "indirect"


def test_limiar_maior_transforma_indireto_em_direto(corredor):
    """O limiar é o único parâmetro: aumentá-lo move a fronteira."""
    tf = EA.free_arrival(corredor)
    d = EA.dist_frente(corredor, 4, 0.0, tf)
    assert EA.tipo_do_ataque(corredor, 4, 0.0, tf, d * 0.5) == "indirect"
    assert EA.tipo_do_ataque(corredor, 4, 0.0, tf, d * 2.0) == "direct"


def test_avaliador_registra_o_tipo_aplicado(corredor):
    u = _unidade(BARRIER_DIRECT)
    plan = Plan.from_sequences([u], {0: [3]})
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False, check_safety=False,
                 tipo_limiar_m=1000.0)
    a = r.plan.routes[0][0]
    assert a.kind in ("direct", "indirect"), a.kind


def test_sem_limiar_o_tipo_continua_sendo_o_do_recurso(corredor):
    """None preserva [EA] — é o padrão, e os 198 testes anteriores dependem
    disso."""
    u = _unidade(EA_INDIRECT)
    plan = Plan.from_sequences([u], {0: [3]})
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False, check_safety=False)
    assert r.plan.routes[0][0].kind == "indirect"


def test_tipo_derivado_muda_a_janela_cobrada(corredor):
    """O ponto da mudança: a janela aplicada segue o tipo DERIVADO.

    Uma unidade de recurso INDIRETO que chega colada na frente passa a ser
    cobrada pela janela do DIRETO — que é mais permissiva quanto a permanecer,
    e portanto viável onde a do indireto não era.
    """
    # recurso indireto com ataque longo: não conclui antes do fogo (17)
    rec = replace(EA_INDIRECT, n_r=0.0, d_r=100.0, t_fr=INF, a_r_m=100.0)
    u = Unit(idx=0, resource=replace(rec, g_r=3), station_id=0)
    plan = Plan.from_sequences([u], {0: [1]})       # fogo em 10 min

    como_ea = evaluate(corredor, plan, 10_000.0, water_capacity=False)
    assert not como_ea.feasible, "a janela do indireto deveria barrar"

    # limiar enorme: tudo vira direto, e o direto só exige chegar antes do fogo
    derivado = evaluate(corredor, Plan.from_sequences([u], {0: [1]}),
                        10_000.0, water_capacity=False, tipo_limiar_m=1e9)
    assert derivado.plan.routes[0][0].kind == "direct"
    assert derivado.feasible, derivado.violations


# ══════════════════════════════════════════════════════════════════════════════
# A GUARNIÇÃO ESPERA O FOGO? — segunda divergência declarada de [EA]
# ══════════════════════════════════════════════════════════════════════════════
# (16) manda a unidade direta permanecer até `t^f + d^r`: ela chega, fica parada
# até o fogo alcançá-la e só então conclui. MEDIDO: 39 min de espera por ataque,
# até 172 min, 66% de todo o tempo de guarnição. Operacionalmente, a guarnição
# que chega antes elimina o foco, trabalha e segue. `direto_espera_fogo=False`
# é esse regime.
def test_direto_espera_o_fogo_por_padrao(corredor):
    """Fiel a [EA]: chega cedo e fica presa até o fogo chegar."""
    u = _unidade(BARRIER_DIRECT)
    plan = Plan.from_sequences([u], {0: [3]})      # célula 3 queima em 30 min
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False, check_safety=False)
    a = r.plan.routes[0][0]
    assert a.t_arrive < 30.0, "o cenário precisa de chegada antes do fogo"
    assert a.t_depart == pytest.approx(30.0 + u.resource.d_r), (
        "não esperou o fogo: (16) deixou de valer")


def test_sem_espera_trabalha_d_r_e_segue(corredor):
    u = _unidade(BARRIER_DIRECT)
    plan = Plan.from_sequences([u], {0: [3]})
    r = evaluate(corredor, plan, 10_000.0, water_capacity=False,
                 check_windows=False, check_safety=False,
                 direto_espera_fogo=False)
    a = r.plan.routes[0][0]
    assert a.t_depart == pytest.approx(a.t_arrive + u.resource.d_r)


def test_sem_espera_libera_a_rota_para_o_proximo_ataque(corredor):
    """O efeito que interessa: a perna seguinte parte antes.

    A ORDEM importa: em [3, 1] o segundo ataque bloqueia a propagação e a
    célula do primeiro nunca queima — não há o que esperar, e os dois regimes
    coincidem. Ataca-se primeiro a montante (1), que queima aos 10 min.
    """
    u = _unidade(BARRIER_DIRECT)
    seqs = {0: [1, 3]}
    com = evaluate(corredor, Plan.from_sequences([u], seqs), 10_000.0,
                   water_capacity=False, check_windows=False,
                   check_safety=False)
    sem = evaluate(corredor, Plan.from_sequences([u], seqs), 10_000.0,
                   water_capacity=False, check_windows=False,
                   check_safety=False, direto_espera_fogo=False)
    assert sem.plan.routes[0][1].t_arrive < com.plan.routes[0][1].t_arrive


def test_sem_espera_encurta_Z4(corredor):
    """Menos tempo parada = rotas mais curtas = Z4 menor."""
    u = _unidade(BARRIER_DIRECT)
    seqs = {0: [3]}
    com = evaluate(corredor, Plan.from_sequences([u], seqs), 10_000.0,
                   water_capacity=False, check_windows=False,
                   check_safety=False)
    sem = evaluate(corredor, Plan.from_sequences([u], seqs), 10_000.0,
                   water_capacity=False, check_windows=False,
                   check_safety=False, direto_espera_fogo=False)
    assert sem.Z4 < com.Z4


def test_indireto_nao_muda_com_a_opcao(corredor):
    """A opção só toca o ataque DIRETO — o indireto já não esperava."""
    u = _unidade(EA_INDIRECT)
    seqs = {0: [3]}
    a = evaluate(corredor, Plan.from_sequences([u], seqs), 10_000.0,
                 water_capacity=False, check_windows=False, check_safety=False)
    b = evaluate(corredor, Plan.from_sequences([u], seqs), 10_000.0,
                 water_capacity=False, check_windows=False,
                 check_safety=False, direto_espera_fogo=False)
    assert a.Z4 == pytest.approx(b.Z4)


def test_sem_espera_nao_altera_o_que_queima(corredor):
    """A supressão vale pelo CONJUNTO de posições atacadas (restrição 12), não
    pelo tempo que a guarnição fica parada. Sair antes não desfaz a barreira."""
    u = _unidade(BARRIER_DIRECT)
    seqs = {0: [2]}
    com = evaluate(corredor, Plan.from_sequences([u], seqs), 360.0,
                   water_capacity=False, check_windows=False,
                   check_safety=False)
    sem = evaluate(corredor, Plan.from_sequences([u], seqs), 360.0,
                   water_capacity=False, check_windows=False,
                   check_safety=False, direto_espera_fogo=False)
    assert com.burned == sem.burned
    assert com.Z1 == pytest.approx(sem.Z1)
