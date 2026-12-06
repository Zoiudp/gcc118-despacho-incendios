#!/usr/bin/env python3
"""
Cache da grade (`wildfire/core/grade_cache.py`).

O perigo de um cache não é falhar — é funcionar QUASE. Dois modos concretos:

  • trazer o vento de volta. O campo do ECMWF muda todo dia; servir o de ontem
    faria a simulação parecer normal e estar errada. Por isso o vento é
    excluído ao gravar e recalculado ao carregar.
  • ser lido com regras diferentes das que o gravaram. Daí a chave incluir a
    resolução e uma versão de formato, e um cache que não case ser ignorado em
    vez de lido pela metade.
"""
from __future__ import annotations

import pickle

import numpy as np
import pytest

from wildfire.core import grade_cache as GC


class _AppFalso:
    """App COMPLETO o bastante para o cache aceitar: todos os ESSENCIAIS mais
    os campos de vento, que nunca devem sobreviver a uma ida e volta."""

    def __init__(self, n=5):
        self._N = n
        self._lons = np.linspace(-45.0, -44.0, n)
        self._lats = np.linspace(-20.0, -19.0, n)
        self._fuel_ids = np.ones(n, dtype=np.int8)
        for chave in GC.ESSENCIAIS:
            if not hasattr(self, chave):
                setattr(self, chave, np.zeros(n))
        self._wind_grid = ("grade", "de", "vento", "velha")
        self._U_fpm = np.full(n, 123.0)
        self._V_fpm = np.full(n, 456.0)


@pytest.fixture
def cache_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(GC, "DIR_GRADE", tmp_path / "grade")
    return tmp_path


# ── chave e versão ───────────────────────────────────────────────────────────
def test_resolucoes_diferentes_arquivos_diferentes(cache_tmp):
    a = GC.caminho("Detalhada (~2 km)")
    b = GC.caminho("Média (~5 km)")
    assert a != b
    assert "detalhada" in a.name and "media" in b.name


def test_nome_sem_acento_nem_espaco(cache_tmp):
    for rot in ("Média (~5 km)", "Máxima (~1 km)", "Detalhada (~2 km)"):
        nome = GC.caminho(rot).name
        assert nome.isascii(), nome
        assert " " not in nome, nome


def test_versao_entra_no_nome(cache_tmp):
    assert f"_v{GC.VERSAO}" in GC.caminho("Detalhada (~2 km)").name


def test_cache_de_outra_versao_e_ignorado(cache_tmp, monkeypatch):
    app = _AppFalso()
    GC.salvar(app, "Detalhada (~2 km)")
    assert GC.existe("Detalhada (~2 km)")
    monkeypatch.setattr(GC, "VERSAO", GC.VERSAO + 1)
    assert not GC.existe("Detalhada (~2 km)"), "leu cache de formato antigo"


# ── o vento nunca vem do cache ───────────────────────────────────────────────
def test_vento_nao_e_gravado(cache_tmp):
    GC.salvar(_AppFalso(), "Detalhada (~2 km)")
    estado = pickle.loads(GC.caminho("Detalhada (~2 km)").read_bytes())
    for k in ("_wind_grid", "_U_fpm", "_V_fpm"):
        assert k not in estado, f"{k} foi para o cache"


def test_vento_volta_como_none(cache_tmp):
    GC.salvar(_AppFalso(), "Detalhada (~2 km)")
    novo = _AppFalso()
    novo._wind_grid = "lixo de antes"
    assert GC.carregar(novo, "Detalhada (~2 km)") is not None
    assert novo._wind_grid is None
    assert novo._U_fpm is None and novo._V_fpm is None


def test_aplicar_vento_nulo_zera_os_campos(cache_tmp):
    app = _AppFalso()
    GC.aplicar_vento(app, None)
    assert np.all(app._U_fpm == 0) and np.all(app._V_fpm == 0)
    assert len(app._U_fpm) == app._N


def test_aplicar_vento_interpola_na_grade(cache_tmp):
    app = _AppFalso()
    lat = np.linspace(-25.0, -10.0, 8)
    lon = np.linspace(-52.0, -38.0, 8)
    GC.aplicar_vento(app, (lat, lon, np.full((8, 8), -5.0),
                           np.full((8, 8), 3.0)))
    assert len(app._U_fpm) == app._N
    assert app._U_fpm.mean() < 0 and app._V_fpm.mean() > 0
    assert app._wind_grid is not None


# ── integridade do que é guardado ────────────────────────────────────────────
def test_ida_e_volta_preserva_a_grade(cache_tmp):
    orig = _AppFalso(7)
    GC.salvar(orig, "Detalhada (~2 km)")
    novo = _AppFalso.__new__(_AppFalso)
    GC.carregar(novo, "Detalhada (~2 km)")
    assert novo._N == orig._N
    assert np.array_equal(novo._lons, orig._lons)
    assert np.array_equal(novo._fuel_ids, orig._fuel_ids)


def test_atributo_fora_da_lista_nem_e_tentado(cache_tmp):
    """Com lista de INCLUSÃO, o desconhecido sai por desenho — não aparece
    como 'descartado', porque nunca foi candidato."""
    app = _AppFalso()
    app._algo_qualquer = lambda x: x
    _, perdidos = GC.salvar(app, "Detalhada (~2 km)")
    estado = pickle.loads(GC.caminho("Detalhada (~2 km)").read_bytes())
    assert "_algo_qualquer" not in estado
    assert perdidos == []


def test_chave_permitida_que_nao_serializa_e_registrada(cache_tmp):
    """Se um campo LEGÍTIMO deixar de serializar, o descarte tem de aparecer —
    senão o cache sairia incompleto em silêncio."""
    app = _AppFalso()
    app._road_tree = lambda x: x                # chave permitida, valor inválido
    _, perdidos = GC.salvar(app, "Detalhada (~2 km)")
    assert "_road_tree" in perdidos, "descarte silencioso de campo legítimo"


def test_cache_corrompido_nao_derruba_a_aplicacao(cache_tmp):
    alvo = GC.caminho("Detalhada (~2 km)")
    alvo.parent.mkdir(parents=True, exist_ok=True)
    alvo.write_bytes(b"isto nao e um pickle")
    assert GC.carregar(_AppFalso(), "Detalhada (~2 km)") is None


def test_gravacao_e_atomica(cache_tmp):
    """Grava-se em .tmp e renomeia: um cache pela metade nunca é encontrado."""
    GC.salvar(_AppFalso(), "Detalhada (~2 km)")
    sobras = list(GC.caminho("Detalhada (~2 km)").parent.glob("*.tmp"))
    assert not sobras, f"temporário deixado para trás: {sobras}"


def test_carregar_sem_cache_devolve_none(cache_tmp):
    assert GC.carregar(_AppFalso(), "Detalhada (~2 km)") is None


# ── regressão: o cache não pode carregar estado de interface ─────────────────
# Bug real: a primeira versão usava lista de EXCLUSÃO e gravava todo o resto.
# Figuras e artistas do matplotlib SÃO serializáveis, então o simulador gráfico
# mandava para o cache a figura viva, os 59.639 polígonos de hexágono e o cache
# de instâncias — e ao carregar trocava a figura viva por uma cópia morta,
# desligada do canvas. A janela travava ao reconstruir a grade.
class _AppComInterface(_AppFalso):
    def __init__(self, n=5):
        super().__init__(n)
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        self._fig = Figure()
        self._ax = self._fig.add_subplot(111)
        self._hex_coll, = self._ax.plot([1, 2], [3, 4])   # artista qualquer
        self._all_verts = [np.zeros((6, 2)) for _ in range(n)]
        self._ea_inst_cache = {("x",): {"pesado": np.zeros(1000)}}
        self._units = [{"qualquer": "coisa"}]


def test_figura_e_artistas_nao_vao_para_o_cache(cache_tmp):
    GC.salvar(_AppComInterface(), "Detalhada (~2 km)")
    estado = pickle.loads(GC.caminho("Detalhada (~2 km)").read_bytes())
    for k in ("_fig", "_ax", "_hex_coll", "_all_verts", "_ea_inst_cache",
              "_units"):
        assert k not in estado, f"{k} foi para o cache"


def test_carregar_nao_substitui_a_figura_viva(cache_tmp):
    """O modo de falha exato: `__dict__.update` trocando a figura do canvas."""
    GC.salvar(_AppComInterface(), "Detalhada (~2 km)")
    vivo = _AppComInterface()
    fig_viva, ax_vivo = vivo._fig, vivo._ax
    GC.carregar(vivo, "Detalhada (~2 km)")
    assert vivo._fig is fig_viva, "a figura viva foi substituída"
    assert vivo._ax is ax_vivo, "o eixo vivo foi substituído"


def test_cache_permissivo_antigo_nao_injeta_interface(cache_tmp):
    """Mesmo um arquivo gravado por código permissivo tem de ser filtrado NA
    LEITURA — a restrição vale nas duas pontas."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    alvo = GC.caminho("Detalhada (~2 km)")
    alvo.parent.mkdir(parents=True, exist_ok=True)
    bom = {k: getattr(_AppFalso(), k, None) for k in GC.ESSENCIAIS}
    bom["_fig"] = Figure()                       # intruso
    alvo.write_bytes(pickle.dumps(bom))
    vivo = _AppComInterface()
    fig_viva = vivo._fig
    GC.carregar(vivo, "Detalhada (~2 km)")
    assert vivo._fig is fig_viva


def test_lista_de_inclusao_cobre_o_essencial(cache_tmp):
    assert GC.ESSENCIAIS <= GC.CHAVES


def test_cache_incompleto_e_recusado(cache_tmp):
    """Meio carregado é pior que não carregado: quebraria longe da causa."""
    alvo = GC.caminho("Detalhada (~2 km)")
    alvo.parent.mkdir(parents=True, exist_ok=True)
    alvo.write_bytes(pickle.dumps({"_lons": np.zeros(3)}))   # falta o resto
    assert GC.carregar(_AppFalso(), "Detalhada (~2 km)") is None


def test_app_headless_completo_e_aceito(cache_tmp):
    """O caso normal continua funcionando."""
    app = _AppFalso()
    for k in GC.ESSENCIAIS:
        if getattr(app, k, None) is None:
            setattr(app, k, np.zeros(3))
    GC.salvar(app, "Detalhada (~2 km)")
    assert GC.carregar(_AppFalso(), "Detalhada (~2 km)") is not None
