# -*- coding: utf-8 -*-
"""Calibracao dos parametros das meta-heuristicas com SMAC3.

O PROBLEMA
    Os parametros de GRASP, ALNS e busca em feixe foram fixados a mao. Toda
    comparacao entre eles herda essa escolha: um metodo mal calibrado perde por
    causa do parametro, nao do metodo. A Fase 3 de GCC118 mostrou um caso
    concreto -- a busca local do GRASP sorteia 12 vizinhos por vizinhanca, e
    com 200 a mesma busca local melhora a gulosa em 6 de 16 instancias contra 0.

    O SMAC (Lindauer et al., JMLR 2022) procura a configuracao que minimiza o
    custo medio sobre um conjunto de instancias, com um modelo substituto
    (random forest) e intensificacao: so promove uma configuracao a incumbente
    depois de compara-la, nas mesmas instancias e sementes, com a atual.

O DESENHO, E POR QUE CADA ESCOLHA
    Treino e teste DISJUNTOS. Calibrar nas instancias em que se vai medir e
    selecao pelo resultado: o numero final fica otimista. O teste e o corpus
    de 150 instancias do artigo (`c1_metodos.csv`), como pede o parecer de
    26/10/2026, item 6; as 16 da Fase 3 de GCC118 sao um subconjunto dele. O
    treino sao 20 instancias sorteadas com outra semente, pela MESMA regra
    (`escolhe_focos`), excluidos os focos do corpus. O programa confere a
    disjuncao e para se ela falhar.

        HISTORICO. A primeira versao (20/11/2026) excluia do treino so as 16 da
        Fase 3, e as tres calibracoes foram lancadas assim. Conferido em
        seguida: nenhum dos 20 focos de treino esta entre os 150 do corpus, de
        modo que a calibracao vale para o desenho correto. So a avaliacao
        mudou de conjunto.

    Mesmo cenario, frota, horizonte e avaliador da Fase 3. A configuracao
    calibrada vale para ESTE regime (vento de 12 m/s, propagacao dobrada).

    Orcamento de 20 s por execucao, o do artigo e o da Fase 3. Calibrar com
    outro orcamento acharia a melhor configuracao para outra pergunta: com
    pouco tempo, ganha quem converge rapido; com muito, quem explora.

    Custo = Z1 / Z1 sem despacho: a fracao do peso que ainda arde. As
    instancias tem peso-base de 29 a 1.751; Z1 cru faria as maiores decidirem
    sozinhas a calibracao.

    Mesmo esforco de calibracao para os tres metodos: mesmo numero de
    tentativas, mesmo orcamento, mesmo treino. Calibrar so um deles daria a ele
    uma vantagem que nao e do metodo.

    A configuracao padrao entra no desenho inicial do SMAC, de modo que o
    incumbente final so difere dela se a venceu nas mesmas instancias-semente.

O QUE NAO SE CALIBRA, E POR QUE
    A busca local isolada (gulosa + busca local) para sozinha: nao tem
    orcamento. Calibrar `tentativas_por_viz` so pela qualidade levaria sempre
    ao maximo, porque mais sorteios nunca pioram e o custo em tempo nao entra
    na conta. Fica fora; a troca qualidade x tempo dela ja foi medida na Fase 3.
    Os premios da roleta da ALNS (33, 9, 13) ficam nos valores de Ropke e
    Pisinger: seriam tres dimensoes a mais para um efeito de segunda ordem.

AS VERIFICACOES QUE DIRIAM QUE A MEDIDA ESTA ERRADA
    1. Disjuncao treino x teste (assercao em `prepara`).
    2. As instancias gravadas em disco avaliam igual as recem-construidas
       (Z1 sem despacho e Z1 da gulosa, que e deterministica).
    3. Na avaliacao final, a configuracao PADRAO rodada hoje tem de reproduzir,
       aproximadamente, a campanha C1 do artigo (`c1_metodos.csv`, g^r = 3,
       20 s, semente 0 em GRASP e ALNS, execucao unica no feixe) nas mesmas
       150 instancias. Nao bit a bit -- o metodo para por relogio, e a carga da
       maquina muda quantas avaliacoes cabem em 20 s --, mas a mediana por
       instancia tem de bater, e o Z1 sem despacho tem de ser identico. Se nao
       bater, o ambiente mudou e a comparacao com a campanha do artigo nao
       vale. (A primeira versao comparava com a Fase 3, que so cobre 16 dos
       150 focos; trocada em 21/11/2026, antes de qualquer resumo rodar.)
    4. Pre-voo (`prevoo`): antes de calibrar ou avaliar, a gulosa e
       cronometrada contra os tempos da C1; acima de 1,25x, recusa. Foi a
       verificacao 3 que mostrou a falta dele: a primeira rodada (20-21/11)
       teve a maquina ~3x mais lenta e foi descartada; os arquivos ficaram
       como `teste_<m>_MAQUINA_LENTA.csv`.

USO
    python -m wildfire.experiments.calibra_smac prepara
    python -m wildfire.experiments.calibra_smac calibra --metodo grasp
    python -m wildfire.experiments.calibra_smac calibra --metodo alns
    python -m wildfire.experiments.calibra_smac calibra --metodo feixe
    python -m wildfire.experiments.calibra_smac avalia  --metodo grasp
    python -m wildfire.experiments.calibra_smac resume
    python -m wildfire.experiments.calibra_smac c1 --metodo grasp [--retoma]
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import pickle
import statistics as st
import sys
import time
from datetime import datetime
from importlib.metadata import version

import numpy as np

from wildfire.core.ea_model import Plan, evaluate
from wildfire.experiments.run_fase3 import G_R, SAIDA as FASE3_CSV, _commit
from wildfire.experiments.run_gr import HORIZONTE, KW, RESOLUCAO, ROS_MULT
from wildfire.experiments.run_mip_cenarios import _unidades
from wildfire.heuristics.ea import alns, beam, grasp
from wildfire.heuristics.ea.construct import candidatas, greedy_regret
from wildfire.paths import RL_DATA

PASTA = RL_DATA / "smac"
INSTANCIAS = PASTA / "instancias.pkl"
SEMENTE_FASE3 = 20260918
SEMENTE_TREINO = 20261120
N_TREINO = 20
ORCAMENTO = 20.0
N_TENTATIVAS = 150
SEMENTES_TESTE = (0,)          # uma semente: 150 instancias x 2 versoes x 20 s
CORPUS_CSV = RL_DATA / "c1_metodos.csv"

METODOS = {"grasp": grasp.solve, "alns": alns.solve, "feixe": beam.solve}
ROTULO = {"grasp": "GRASP", "alns": "ALNS", "feixe": "busca em feixe"}


# ── espacos de configuracao ──────────────────────────────────────────────────
def espaco(metodo: str):
    """Faixas largas em torno do padrao; o padrao esta SEMPRE dentro delas."""
    from ConfigSpace import (ConfigurationSpace, Float,
                             ForbiddenGreaterThanRelation, Integer)
    cs = ConfigurationSpace(seed=0)
    if metodo == "grasp":
        cs.add([
            Float("alpha", (0.0, 1.0), default=0.3),
            Integer("tentativas_por_viz", (2, 500), log=True, default=12),
        ])
    elif metodo == "alns":
        cs.add([
            Float("frac", (0.05, 0.7), default=0.3),
            Float("t0_rel", (1e-4, 0.3), log=True, default=0.02),
            Integer("paciencia", (5, 1000), log=True, default=60),
            Float("decaimento", (0.0, 0.99), default=0.8),
            Integer("segmento", (2, 200), log=True, default=25),
        ])
    elif metodo == "feixe":
        k0 = Integer("largura_inicial", (1, 64), log=True, default=4)
        km = Integer("largura_max", (8, 1024), log=True, default=256)
        cs.add([k0, km, Float("fator", (1.25, 4.0), default=2.0)])
        # a largura inicial nao pode passar da maxima
        cs.add(ForbiddenGreaterThanRelation(k0, km))
    else:
        raise ValueError(metodo)
    return cs


def padrao(metodo: str) -> dict:
    return dict(espaco(metodo).get_default_configuration())


# ── instancias ───────────────────────────────────────────────────────────────
def _focos_fase3() -> list[int]:
    """Os 16 focos do regime B da Fase 3, lidos do resultado que os usou."""
    L = list(csv.DictReader(open(FASE3_CSV, encoding="utf-8")))
    return sorted({int(x["foco"]) for x in L if x["regime"] == "B"},
                  key=lambda g: next(int(x["inst"]) for x in L
                                     if int(x["foco"]) == g))


def _focos_teste() -> list[int]:
    """Os 150 focos do corpus do artigo, na ordem em que foram sorteados."""
    L = list(csv.DictReader(open(CORPUS_CSV, encoding="utf-8")))
    vistos: dict[int, int] = {}
    for x in L:
        vistos.setdefault(int(float(x["foco"])), int(float(x["inst"])))
    return sorted(vistos, key=vistos.get)


def _caracteristicas(inst, units, base) -> list[float]:
    """O que o substituto do SMAC sabe de cada instancia."""
    n_cand = len(candidatas(inst, HORIZONTE))
    return [float(n_cand), math.log(max(base, 1.0)),
            float(inst["n_nodes"]), float(len(inst["res_net"]["lons"]))]


def prepara() -> int:
    from wildfire.experiments.bancada import carrega_app
    from wildfire.experiments.run_mip_cenarios import _monta, escolhe_focos

    teste = _focos_teste()
    assert len(teste) == 150, len(teste)
    assert set(_focos_fase3()) <= set(teste), "a Fase 3 deveria estar no corpus"
    sorteio = escolhe_focos(N_TREINO + len(teste), SEMENTE_TREINO)
    treino = [g for g in sorteio if g not in set(teste)][:N_TREINO]
    assert len(treino) == N_TREINO and not set(treino) & set(teste)
    print("teste  (corpus do artigo): %d focos" % len(teste))
    print("treino (semente %d): %s" % (SEMENTE_TREINO, treino))

    app = carrega_app(RESOLUCAO, vento_ms=12.0, vento_de=90.0, quieto=True)
    dados = {"treino": {}, "teste": {}, "feat": {}, "base": {}}
    for papel, focos in (("treino", treino), ("teste", teste)):
        for g in focos:
            inst = _monta(app, g, ROS_MULT)
            units = _unidades(inst, G_R)
            base = evaluate(inst, Plan(units, {}), HORIZONTE, **KW).Z1
            dados[papel][g] = inst
            dados["base"][g] = base
            dados["feat"][g] = _caracteristicas(inst, units, base)
            print("  %-6s foco %-6d |C|=%3d base=%.0f"
                  % (papel, g, dados["feat"][g][0], base), flush=True)
    dados["meta"] = dict(criado=datetime.now().isoformat(timespec="seconds"),
                         commit=_commit(), resolucao=RESOLUCAO,
                         ros_mult=ROS_MULT, horizonte=HORIZONTE, g_r=G_R,
                         semente_treino=SEMENTE_TREINO)

    # verificacao 2: gravar e reler nao muda a instancia. O pickle e feito
    # com instancias SEM caches, recem-construidas, para que o disco nao
    # carregue estado de uma avaliacao anterior.
    PASTA.mkdir(parents=True, exist_ok=True)
    tmp = INSTANCIAS.with_suffix(".parcial")
    with open(tmp, "wb") as f:
        pickle.dump(dados, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(tmp, "rb") as f:
        relido = pickle.load(f)
    for g in (treino[0], teste[0]):
        papel = "treino" if g in treino else "teste"
        a = _monta(app, g, ROS_MULT)
        b = relido[papel][g]
        ua, ub = _unidades(a, G_R), _unidades(b, G_R)
        za = greedy_regret(a, ua, HORIZONTE, **KW).Z1
        zb = greedy_regret(b, ub, HORIZONTE, **KW).Z1
        assert abs(relido["base"][g] - dados["base"][g]) < 1e-9
        assert abs(za - zb) < 1e-9, (g, za, zb)
        print("  verificacao de gravacao, foco %d: gulosa %.0f = %.0f" % (g, za, zb))
    os.replace(tmp, INSTANCIAS)
    print("-> %s" % INSTANCIAS)
    del app
    gc.collect()
    return 0


def _carrega():
    with open(INSTANCIAS, "rb") as f:
        return pickle.load(f)


# ── pre-voo: a maquina esta na velocidade da campanha do artigo? ─────────────
PREVOO_N = 6
PREVOO_TOLERANCIA = 1.25


def _tempos_gulosa_c1() -> dict[int, float]:
    """Tempo da gulosa na C1, por foco, com g^r = G_R (a referencia de velocidade)."""
    return {int(x["foco"]): float(x["t_decisao_s"]) for x in
            csv.DictReader(open(CORPUS_CSV, encoding="utf-8"))
            if x["g_r"] == str(G_R) and x["metodo"] == "gulosa"}


def _razao_gulosa(inst, units, ref_s: float, medidas: int = 1) -> float:
    """Tempo da gulosa agora / tempo na C1, na mesma instancia (cache quente).

    Com `medidas` > 1 fica o MENOR tempo: um pico passageiro de carga atrasa
    uma medida, nao todas."""
    greedy_regret(inst, units, HORIZONTE, **KW)
    ts = []
    for _ in range(medidas):
        t = time.perf_counter()
        greedy_regret(inst, units, HORIZONTE, **KW)
        ts.append(time.perf_counter() - t)
    return min(ts) / ref_s


def prevoo(dados) -> float:
    """Lentidao da maquina AGORA contra a da campanha C1, no mesmo trabalho.

    O PROBLEMA
        GRASP, ALNS e feixe param por RELOGIO. Se a maquina esta lenta, cabem
        menos iteracoes em 20 s e o metodo e outro. Em 21/11/2026 a calibracao
        e a avaliacao no teste rodaram com um jogo aberto (~5 nucleos): a
        gulosa levou ~3x o tempo gravado na C1 (mediana em 6 focos), o GRASP
        fez 4 iteracoes em 20 s, e o padrao saiu PIOR que a C1 em 43 de 150
        instancias e melhor em nenhuma. Nao era o codigo: o de 27/09 e o de
        hoje, cronometrados intercalados, deram o mesmo Z1 e o mesmo tempo.
    A REGRA
        Cronometra a gulosa (deterministica, sem relogio; 2a chamada, cache
        quente, como na C1) com g^r = 3 nas primeiras PREVOO_N instancias de
        teste e devolve a mediana de tempo_hoje / tempo_C1. Acima de
        PREVOO_TOLERANCIA, `calibra` e `avalia` recusam rodar (salvo --forca).
    O QUE NAO E
        Nao torna o orcamento por relogio reprodutivel entre maquinas; so
        impede comparar com a C1 numa maquina visivelmente mais lenta. Confere
        so no INICIO: uma carga aberta no meio da execucao passa. O orcamento
        robusto e por numero de avaliacoes.
    """
    ref = _tempos_gulosa_c1()
    razoes = [_razao_gulosa(inst, _unidades(inst, G_R), ref[g])
              for g, inst in list(dados["teste"].items())[:PREVOO_N]]
    r = float(st.median(razoes))
    print("pre-voo: gulosa leva %.2fx o tempo da C1 (mediana de %d focos; "
          "tolerancia %.2fx)" % (r, len(razoes), PREVOO_TOLERANCIA), flush=True)
    return r


def _recusa(lentidao: float, forca: bool) -> bool:
    if lentidao <= PREVOO_TOLERANCIA or forca:
        return False
    print("RECUSADO: a maquina esta %.2fx mais lenta que na campanha do "
          "artigo. Feche o que estiver consumindo CPU, ou rode com --forca "
          "sabendo que o resultado nao se compara com a C1." % lentidao)
    return True


# ── calibracao ───────────────────────────────────────────────────────────────
def calibra(metodo: str, n_tentativas: int, forca: bool = False) -> int:
    from smac import AlgorithmConfigurationFacade as ACF
    from smac import Scenario

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    dados = _carrega()
    lentidao = prevoo(dados)
    if _recusa(lentidao, forca):
        return 3
    treino = dados["treino"]
    units = {g: _unidades(inst, G_R) for g, inst in treino.items()}
    for g, inst in treino.items():               # aquece os caches FORA do
        greedy_regret(inst, units[g], HORIZONTE, **KW)   # relogio da calibracao
    resolve = METODOS[metodo]
    cab = dict(run_id=datetime.now().strftime("%Y%m%d-%H%M%S"),
               commit=_commit(), smac=version("smac"),
               configspace=version("ConfigSpace"), lentidao=round(lentidao, 3))

    log = PASTA / ("tentativas_%s.parcial.csv" % metodo)
    colunas = ["run_id", "commit", "smac", "configspace", "lentidao", "metodo",
               "n", "config", "foco", "semente", "Z1", "base", "custo",
               "tempo_s"]
    f = open(log, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=colunas)
    w.writeheader()
    contador = {"n": 0}

    def alvo(config, instance: str, seed: int = 0) -> float:
        g = int(instance)
        params = dict(config)
        t = time.perf_counter()
        d = resolve(treino[g], units[g], HORIZONTE, ORCAMENTO, int(seed),
                    **params, **KW)
        dt = time.perf_counter() - t
        assert d.res.feasible
        custo = d.Z1 / dados["base"][g]
        contador["n"] += 1
        w.writerow(dict(cab, metodo=metodo, n=contador["n"],
                        config=json.dumps(params, sort_keys=True), foco=g,
                        semente=int(seed), Z1=d.Z1, base=dados["base"][g],
                        custo=round(custo, 6), tempo_s=round(dt, 3)))
        f.flush()
        return custo

    sc = Scenario(
        espaco(metodo), name=metodo, output_directory=PASTA / "smac_saida",
        deterministic=False, n_trials=n_tentativas, seed=0,
        instances=[str(g) for g in treino],
        instance_features={str(g): dados["feat"][g] for g in treino})
    smac = ACF(sc, alvo, overwrite=True, logging_level=30)
    print("calibrando %s: %d tentativas de %.0f s em %d instancias de treino"
          % (metodo, n_tentativas, ORCAMENTO, len(treino)), flush=True)
    inc = smac.optimize()
    f.close()
    os.replace(log, PASTA / ("tentativas_%s.csv" % metodo))

    # o que o SMAC estima para o incumbente e para o padrao, nas
    # instancias-semente em que os DOIS foram avaliados
    rh = smac.runhistory
    cfg_pad = espaco(metodo).get_default_configuration()
    def custos(cfg):
        return {(k.instance, k.seed): v.cost for k, v in rh.items()
                if rh.get_config(k.config_id) == cfg}
    ci, cp = custos(inc), custos(cfg_pad)
    comuns = sorted(set(ci) & set(cp))
    resumo = dict(cab, metodo=metodo, incumbente=dict(inc), padrao=padrao(metodo),
                  n_tentativas=n_tentativas, orcamento_s=ORCAMENTO,
                  treino=sorted(treino), pares_incumbente=len(ci),
                  pares_comuns=len(comuns),
                  custo_medio_incumbente_comuns=(
                      float(np.mean([ci[k] for k in comuns])) if comuns else None),
                  custo_medio_padrao_comuns=(
                      float(np.mean([cp[k] for k in comuns])) if comuns else None),
                  fim=datetime.now().isoformat(timespec="seconds"))
    with open(PASTA / ("incumbente_%s.json" % metodo), "w", encoding="utf-8") as g:
        json.dump(resumo, g, indent=1, ensure_ascii=False)
    print(json.dumps(resumo, indent=1, ensure_ascii=False))
    return 0


# ── avaliacao no teste ───────────────────────────────────────────────────────
def avalia(metodo: str, forca: bool = False) -> int:
    """Padrao e calibrado, intercalados, nas 150 instancias de teste.

    Intercalar importa: os dois rodam sob a mesma carga da maquina, instancia a
    instancia, de modo que uma variacao de carga atinge os dois por igual."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    dados = _carrega()
    lentidao = prevoo(dados)
    if _recusa(lentidao, forca):
        return 3
    teste = dados["teste"]
    inc = json.load(open(PASTA / ("incumbente_%s.json" % metodo),
                         encoding="utf-8"))
    configs = {"padrao": padrao(metodo), "calibrado": inc["incumbente"]}
    resolve = METODOS[metodo]
    cab = dict(run_id=datetime.now().strftime("%Y%m%d-%H%M%S"),
               commit=_commit(), lentidao=round(lentidao, 3), metodo=metodo)
    tmp = PASTA / ("teste_%s.parcial.csv" % metodo)
    colunas = ["run_id", "commit", "lentidao", "metodo", "versao", "config",
               "foco", "semente", "Z1", "base", "evitado_pct", "tempo_s"]
    f = open(tmp, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=colunas)
    w.writeheader()
    for g, inst in teste.items():
        units = _unidades(inst, G_R)
        greedy_regret(inst, units, HORIZONTE, **KW)          # aquece
        for s in SEMENTES_TESTE:
            for versao in ("padrao", "calibrado"):
                t = time.perf_counter()
                d = resolve(inst, units, HORIZONTE, ORCAMENTO, s,
                            **configs[versao], **KW)
                dt = time.perf_counter() - t
                assert d.res.feasible
                base = dados["base"][g]
                w.writerow(dict(cab, versao=versao,
                                config=json.dumps(configs[versao], sort_keys=True),
                                foco=g, semente=s, Z1=d.Z1, base=base,
                                evitado_pct=round(100 * (base - d.Z1) / base, 4),
                                tempo_s=round(dt, 3)))
                f.flush()
        print("  %s foco %d" % (metodo, g), flush=True)
    f.close()
    os.replace(tmp, PASTA / ("teste_%s.csv" % metodo))
    print("-> %s" % (PASTA / ("teste_%s.csv" % metodo)))
    return 0


# ── a campanha C1 refeita com o incumbente ───────────────────────────────────
C1_SEMENTES = (0, 1, 2)
C1_GS = (1, 3)
C1_CONTROLE_N = 20            # instancias do controle de reproducao (g^r = 1)
C1_CONTROLE_MIN = 0.85        # fracao minima que tem de reproduzir a C1
JANELA = 5                    # instancias na mediana movel de lentidao
ESPERA_S, ESPERA_MAX_S = 60, 30 * 60
# Os objetivos com o MESMO nome e arredondamento de `run_c1.COLUNAS`: as
# linhas trocadas na C1 nao podem ficar com colunas vazias (a primeira versao
# desta acao gravava so Z1; parada aos 8 min, em 29/11/2026, antes de servir).
C1_COLUNAS = ["run_id", "commit", "inicio_sessao", "metodo", "versao", "config",
              "inst", "foco", "g_r", "semente", "base_Z1", "Z1", "Z2_km2", "Z3",
              "Z4_min", "Zpop", "n_ataques", "viavel", "t_decisao_s",
              "t_resposta_min", "lentidao_inst", "lentidao_janela"]


def c1_csv(metodo: str):
    return RL_DATA / ("c1_%s_calibrado.csv" % metodo)


def c1(metodo: str, retoma: bool = False, forca: bool = False) -> int:
    """As linhas de `metodo` na campanha C1, com a configuracao calibrada.

    O PROBLEMA
        A Secao 7 do artigo usa a configuracao a mao. Calibrado, o GRASP
        melhorou no teste (g^r = 3, semente 0); a Secao 7 precisa das linhas
        dele com 3 sementes e g^r = 1 e 3, como as dos outros metodos.
    A REGRA
        Mesmas 150 instancias (as de teste do SMAC, que reproduzem a C1),
        mesmas sementes, mesmos g^r, mesmo orcamento. So muda a configuracao.
    AS VERIFICACOES, gravadas por linha
        1. Controle: a configuracao PADRAO, g^r = 1, semente 0, nas primeiras
           C1_CONTROLE_N instancias, tem de reproduzir a C1 em pelo menos
           C1_CONTROLE_MIN delas. O teste do SMAC so conferiu g^r = 3.
        2. Velocidade a cada instancia, e nao so no inicio: o pre-voo antigo
           nao via uma carga aberta no meio de 5 h. Mediana movel de JANELA
           razoes gulosa-hoje / gulosa-C1 (g^r = 3); acima de
           PREVOO_TOLERANCIA, espera ESPERA_S e mede de novo, ate ESPERA_MAX_S;
           depois desiste, e o arquivo fica .parcial (retomavel).
    RETOMADA
        --retoma continua o .parcial.csv, pulando o que ja foi gravado. Uma
        reinicializacao do Windows no meio nao perde as horas ja rodadas.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    dados = _carrega()
    teste = dados["teste"]
    inc = json.load(open(PASTA / ("incumbente_%s.json" % metodo), encoding="utf-8"))
    configs = {"calibrado": inc["incumbente"], "padrao_controle": padrao(metodo)}
    resolve = METODOS[metodo]
    c1_ref = list(csv.DictReader(open(CORPUS_CSV, encoding="utf-8")))
    num_inst = {int(float(x["foco"])): int(float(x["inst"])) for x in c1_ref}
    z_c1 = {(int(float(x["foco"])), int(x["g_r"]), x["semente"]): float(x["Z1"])
            for x in c1_ref if x["metodo"] == metodo}
    ref3 = _tempos_gulosa_c1()

    tmp = c1_csv(metodo).with_suffix(".parcial.csv")
    feitos = set()
    if retoma and tmp.exists():
        for x in csv.DictReader(open(tmp, encoding="utf-8")):
            feitos.add((x["versao"], int(x["foco"]), int(x["g_r"]), int(x["semente"])))
        print("retomando: %d linhas ja gravadas" % len(feitos), flush=True)
    elif tmp.exists() and not forca:
        print("RECUSADO: %s existe. Use --retoma para continuar, ou apague-o."
              % tmp)
        return 3
    lentidao = prevoo(dados)
    if _recusa(lentidao, forca):
        return 3
    novo = not (retoma and tmp.exists())
    f = open(tmp, "w" if novo else "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=C1_COLUNAS)
    if novo:
        w.writeheader()
    cab = dict(run_id=datetime.now().strftime("%Y%m%d-%H%M%S"), commit=_commit(),
               inicio_sessao=datetime.now().isoformat(timespec="seconds"),
               metodo=metodo)
    janela: list[float] = []

    def mede(inst, g) -> tuple[float, float]:
        r = _razao_gulosa(inst, _unidades(inst, G_R), ref3[g], medidas=2)
        janela.append(r)
        del janela[:-JANELA]
        return r, float(st.median(janela))

    unidades = {}

    def roda(versao, inst, g, g_r, s, r_inst, r_jan):
        if (g, g_r) not in unidades:                  # cache quente, uma vez
            unidades.clear()                          # por instancia e g^r
            unidades[(g, g_r)] = _unidades(inst, g_r)
            greedy_regret(inst, unidades[(g, g_r)], HORIZONTE, **KW)
        units = unidades[(g, g_r)]
        t = time.perf_counter()
        d = resolve(inst, units, HORIZONTE, ORCAMENTO, s, **configs[versao], **KW)
        dt = time.perf_counter() - t
        assert d.res.feasible
        r = d.res
        tr = r.t_primeiro_ataque
        w.writerow(dict(cab, versao=versao,
                        config=json.dumps(configs[versao], sort_keys=True),
                        inst=num_inst[g], foco=g, g_r=g_r, semente=s,
                        base_Z1=dados["base"][g], Z1=round(r.Z1, 2),
                        Z2_km2=round(r.Z2, 3), Z3=round(r.Z3, 2),
                        Z4_min=round(r.Z4, 1), Zpop=round(r.Zpop, 1),
                        n_ataques=r.n_attacks, viavel=int(r.feasible),
                        t_decisao_s=round(dt, 3),
                        t_resposta_min=("" if math.isinf(tr) else round(tr, 1)),
                        lentidao_inst=round(r_inst, 3),
                        lentidao_janela=round(r_jan, 3)))
        f.flush()
        return d.Z1

    # 1. controle de reproducao, g^r = 1
    focos = list(teste)
    iguais = n_ctrl = 0
    for g in focos[:C1_CONTROLE_N]:
        if ("padrao_controle", g, 1, 0) in feitos:
            continue
        r_inst, r_jan = mede(teste[g], g)
        z = roda("padrao_controle", teste[g], g, 1, 0, r_inst, r_jan)
        n_ctrl += 1
        iguais += abs(z - z_c1[(g, 1, "0")]) < 1e-9
    if n_ctrl:
        print("controle (padrao, g^r=1, semente 0): reproduz a C1 em %d de %d"
              % (iguais, n_ctrl), flush=True)
        if iguais < C1_CONTROLE_MIN * n_ctrl and not forca:
            print("RECUSADO: o controle nao reproduz a C1; a comparacao nao vale.")
            f.close()
            return 4

    # 2. a campanha
    t0, feitas = time.perf_counter(), 0
    for k, g in enumerate(focos, start=1):
        falta = [(g_r, s) for g_r in C1_GS for s in C1_SEMENTES
                 if ("calibrado", g, g_r, s) not in feitos]
        if not falta:
            continue
        r_inst, r_jan = mede(teste[g], g)
        esperou = 0
        while r_jan > PREVOO_TOLERANCIA and esperou < ESPERA_MAX_S:
            print("  maquina lenta (%.2fx na mediana movel): esperando %d s"
                  % (r_jan, ESPERA_S), flush=True)
            time.sleep(ESPERA_S)
            esperou += ESPERA_S
            janela.pop()
            r_inst, r_jan = mede(teste[g], g)
        if r_jan > PREVOO_TOLERANCIA:
            print("DESISTI: a maquina continua %.2fx mais lenta depois de %d min. "
                  "Arquivo parcial preservado; rode de novo com --retoma."
                  % (r_jan, ESPERA_MAX_S // 60), flush=True)
            f.close()
            return 5
        for g_r, s in falta:
            roda("calibrado", teste[g], g, g_r, s, r_inst, r_jan)
            feitas += 1
        resta = sum(1 for h in focos[k:] for g_r in C1_GS for s in C1_SEMENTES
                    if ("calibrado", h, g_r, s) not in feitos)
        print("  %s %d/%d foco %d | lentidao %.2fx (janela %.2fx) | ~%.0f min restantes"
              % (metodo, k, len(focos), g, r_inst, r_jan,
                 (time.perf_counter() - t0) / feitas * resta / 60), flush=True)
    f.close()
    os.replace(tmp, c1_csv(metodo))
    print("-> %s" % c1_csv(metodo), flush=True)
    return 0


# ── resumo ───────────────────────────────────────────────────────────────────
def _holm(ps):
    ordem = sorted(range(len(ps)), key=lambda i: ps[i])
    aj, teto = [0.0] * len(ps), 0.0
    for r, i in enumerate(ordem):
        teto = max(teto, min(1.0, (len(ps) - r) * ps[i]))
        aj[i] = teto
    return aj


def resume() -> int:
    from scipy.stats import wilcoxon
    c1 = list(csv.DictReader(open(CORPUS_CSV, encoding="utf-8")))
    linhas, ps = [], []
    for m in METODOS:
        cam = PASTA / ("teste_%s.csv" % m)
        if not cam.exists():
            print("%s: sem avaliacao no teste ainda" % m)
            continue
        inc = json.load(open(PASTA / ("incumbente_%s.json" % m), encoding="utf-8"))
        L = list(csv.DictReader(open(cam, encoding="utf-8")))
        focos = sorted({x["foco"] for x in L})
        # recalculado de Z1 e base, NAO lido de `evitado_pct`: a coluna e
        # gravada com 4 casas, e a verificacao 3 compara com a C1 por igualdade
        # (pego em 21/11: 11 de 150 "identicas" pela coluna, 122 pelo Z1).
        ev = {v: {g: st.median(100 * (float(x["base"]) - float(x["Z1"]))
                               / float(x["base"]) for x in L
                               if x["foco"] == g and x["versao"] == v)
                  for g in focos} for v in ("padrao", "calibrado")}
        d = np.array([ev["calibrado"][g] - ev["padrao"][g] for g in focos])
        p = 1.0 if np.all(d == 0) else float(wilcoxon(d).pvalue)
        ps.append(p)

        # verificacao 3: o padrao de hoje reproduz a campanha C1 do artigo?
        # Mesma semente (0) nos estocasticos; o feixe tem execucao unica.
        ref = {x["foco"]: x for x in c1
               if x["g_r"] == str(G_R) and x["metodo"] == m
               and x["semente"] in ("", str(SEMENTES_TESTE[0]))}
        faltam = set(focos) - set(ref)
        assert not faltam, "focos do teste ausentes da C1: %s" % sorted(faltam)[:5]
        bases = {x["foco"]: float(x["base"]) for x in L}
        difbase = [g for g in focos
                   if abs(bases[g] - float(ref[g]["base_Z1"])) > 1e-9]
        assert not difbase, "Z1 sem despacho difere da C1 em %s" % difbase[:5]
        f3 = {g: 100 * (float(ref[g]["base_Z1"]) - float(ref[g]["Z1"]))
                 / float(ref[g]["base_Z1"]) for g in focos}
        rep = np.array([ev["padrao"][g] - f3[g] for g in focos])
        linhas.append(dict(
            metodo=m, n=len(focos), incumbente=inc["incumbente"],
            padrao=inc["padrao"],
            pad=st.median(ev["padrao"].values()),
            cal=st.median(ev["calibrado"].values()),
            dif=float(np.median(d)), melhor=int((d > 1e-9).sum()),
            igual=int((abs(d) <= 1e-9).sum()), pior=int((d < -1e-9).sum()),
            p=p, f3=st.median(f3.values()),
            rep_igual=int((abs(rep) <= 1e-9).sum()),
            rep_med=float(np.median(rep))))
    for x, h in zip(linhas, _holm(ps)):
        print("\n=== %s ===" % ROTULO[x["metodo"]])
        if x["incumbente"] == x["padrao"]:
            # A MESMA configuracao rodada duas vezes, intercalada: o que
            # diferir e efeito do relogio. E a regua de ruido das outras.
            print("CONTROLE DE RUIDO: o SMAC manteve o padrao; as duas versoes "
                  "sao a mesma configuracao")
        print("padrao    : %s" % json.dumps(x["padrao"], sort_keys=True))
        print("calibrado : %s" % json.dumps(x["incumbente"], sort_keys=True))
        print("fogo evitado, mediana por instancia (n=%d): padrao %.2f%% | "
              "calibrado %.2f%%" % (x["n"], x["pad"], x["cal"]))
        print("diferenca pareada (calibrado - padrao): mediana %+.2f p.p.; "
              "melhor em %d, igual em %d, pior em %d; Wilcoxon p=%.4f, Holm=%.4f"
              % (x["dif"], x["melhor"], x["igual"], x["pior"], x["p"], h))
        print("verificacao 3 -- padrao de hoje contra a C1 do artigo: mediana %.2f%% "
              "contra %.2f%%; instancias identicas %d de %d; diferenca mediana "
              "%+.2f p.p." % (x["pad"], x["f3"], x["rep_igual"], x["n"],
                               x["rep_med"]))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("acao", choices=["prepara", "calibra", "avalia", "resume", "c1"])
    ap.add_argument("--metodo", choices=list(METODOS))
    ap.add_argument("--n-tentativas", type=int, default=N_TENTATIVAS)
    ap.add_argument("--forca", action="store_true",
                    help="roda mesmo se o pre-voo acusar maquina lenta")
    ap.add_argument("--retoma", action="store_true",
                    help="c1: continua o arquivo .parcial, pulando o ja gravado")
    a = ap.parse_args()
    if a.acao == "prepara":
        return prepara()
    if a.acao == "c1":
        return c1(a.metodo, a.retoma, a.forca)
    if a.acao == "calibra":
        return calibra(a.metodo, a.n_tentativas, a.forca)
    if a.acao == "avalia":
        return avalia(a.metodo, a.forca)
    return resume()


if __name__ == "__main__":
    sys.exit(main())
