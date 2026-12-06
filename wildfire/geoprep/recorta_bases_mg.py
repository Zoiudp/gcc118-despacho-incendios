#!/usr/bin/env python3
"""
recorta_bases_mg.py — o pacote de bases de Minas Gerais que acompanha o código.

O PROBLEMA
    A grade de MG é montada a partir de bases nacionais: seis camadas da BC250
    do IBGE, o mapa de vegetação do IBGE e a grade populacional de 1 km do IBGE
    (BR1KM), mais o relevo e os territórios. Juntas somam ~2,8 GB, e um arquivo
    passa de 1 GB. Nada disso cabe num repositório git, e pedir a quem quer
    reproduzir que baixe o Brasil inteiro para usar um estado é desperdício.

A REGRA
    O simulador lê TODA camada vetorial com o mesmo filtro espacial: o retângulo
    (LON_W, LAT_S, LON_E, LAT_N) de `simulador_hexagonal`. O recorte guarda
    exatamente os registros que essa leitura devolve, copiados BYTE A BYTE do
    .shp e do .dbf de origem. Geometria e atributos não são regravados: não há
    arredondamento de número, reordenação de anel nem troca de codificação.
    Ler o recorte com o mesmo retângulo devolve as mesmas feições, na mesma
    ordem, e daí em diante o simulador faz o que sempre fez.

    O relevo (`mg_dem_cache.npy`) e os territórios já são de MG: seguem inteiros.
    O índice espacial (.sbn/.sbx) e os metadados (.shp.xml) ficam de fora: o
    índice ficaria velho, e um índice velho filtra errado sem avisar.

A VERIFICAÇÃO
    Para cada camada, antes de empacotar: lê-se o recorte com o retângulo e
    compara-se com a leitura da base nacional — mesmo número de feições, mesmas
    geometrias (WKB idêntico), mesmos atributos. Qualquer diferença aborta.
    A conferência de ponta a ponta (a grade montada a partir do recorte é igual
    à montada a partir das bases nacionais) é feita fora daqui, comparando as
    duas grades arranjo por arranjo.

O QUE NÃO É
    Não é um recorte geométrico: feição que cruza a borda do retângulo segue
    inteira, como o simulador a lê. Também não serve a outro estado: o
    retângulo é o de MG, fixado no simulador.

USO
    python -m wildfire.geoprep.recorta_bases_mg --saida PASTA

    Grava PASTA/bases_mg_v1.zip. Descompactado dentro de `data/`, recria
    bc250/, vege_area/, pop_ibge/, altimetria/ e territorios/ com os nomes que
    `wildfire.paths` e o simulador esperam.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import struct
import zipfile
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from wildfire.core import simulador_hexagonal as S

VERSAO = "v1"
NOME_ZIP = f"bases_mg_{VERSAO}.zip"
MANIFESTO = "BASES_MG_MANIFESTO.json"
BBOX = (S.LON_W, S.LAT_S, S.LON_E, S.LAT_N)

# (destino relativo a data/, sem extensão) -> shapefile de origem.
# A origem vem das constantes do próprio simulador: um lugar só.
CAMADAS = {
    "bc250/lml_unidade_federacao_a": S.BC250_SHP,
    "bc250/lml_municipio_a": S.MUNI_SHP,
    "bc250/lml_area_densamente_edificada_a": S.URB_SHP,
    "bc250/hid_massa_dagua_a": S.WATER_SHP,
    "bc250/rod_trecho_rodoviario_l": S.ROAD_SHP,
    "bc250/rod_via_deslocamento_l": S.ROAD2_SHP,
    "vege_area/vege_area": S.VEGE_SHP,
    # o nome "BR1KM.shp" está fixo em HexFireSimApp._load_sources
    "pop_ibge/BR1KM": S.POP_IBGE / "BR1KM.shp",
}
# copiados inteiros
INTEIROS = {"altimetria/mg_dem_cache.npy": S.DEM_CACHE}
EXTS_TERRITORIOS = (".gpkg", ".shp", ".shx", ".dbf", ".prj", ".cpg", ".geojson")

TIPOS_ACEITOS = {3, 5}            # PolyLine e Polygon, sem Z/M
DATA_FIXA = (2026, 12, 6, 0, 0, 0)  # zip determinístico: mesma entrada, mesmo hash


def _fids_no_retangulo(shp: Path) -> np.ndarray:
    """Os FIDs que `gpd.read_file(shp, bbox=BBOX)` devolve, em ordem."""
    df = pyogrio.read_dataframe(shp, bbox=BBOX, fid_as_index=True, columns=[])
    fids = df.index.to_numpy(dtype=np.int64)
    assert np.all(np.diff(fids) > 0), f"{shp.name}: FIDs fora de ordem"
    return fids


def _copia_registros(origem: Path, destino: Path, fids: np.ndarray) -> None:
    """Escreve destino.shp/.shx/.dbf só com os registros `fids`, byte a byte."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    with open(origem, "rb") as fs, open(origem.with_suffix(".shx"), "rb") as fx, \
            open(origem.with_suffix(".dbf"), "rb") as fd:
        shp = mmap.mmap(fs.fileno(), 0, access=mmap.ACCESS_READ)
        shx = mmap.mmap(fx.fileno(), 0, access=mmap.ACCESS_READ)
        dbf = mmap.mmap(fd.fileno(), 0, access=mmap.ACCESS_READ)
        tipo = struct.unpack("<i", shp[32:36])[0]
        assert tipo in TIPOS_ACEITOS, f"{origem.name}: tipo {tipo} não previsto"
        n_dbf = struct.unpack("<I", dbf[4:8])[0]
        hlen, rlen = struct.unpack("<HH", dbf[8:12])
        assert fids.max() < n_dbf, f"{origem.name}: FID além do .dbf"

        corpo, indice = bytearray(), bytearray()
        caixa = [np.inf, np.inf, -np.inf, -np.inf]
        pos = 100                                       # bytes, após o cabeçalho
        for k, fid in enumerate(fids):
            off_w, len_w = struct.unpack(">ii", shx[100 + 8 * fid: 108 + 8 * fid])
            ini = off_w * 2 + 8
            conteudo = shp[ini: ini + len_w * 2]
            t = struct.unpack("<i", conteudo[:4])[0]
            if t != 0:                                  # 0 = forma nula
                assert t == tipo, f"{origem.name}: FID {fid} de tipo {t}"
                xmin, ymin, xmax, ymax = struct.unpack("<4d", conteudo[4:36])
                caixa = [min(caixa[0], xmin), min(caixa[1], ymin),
                         max(caixa[2], xmax), max(caixa[3], ymax)]
            corpo += struct.pack(">ii", k + 1, len_w) + conteudo
            indice += struct.pack(">ii", pos // 2, len_w)
            pos += 8 + len_w * 2

        def cabecalho(tamanho_bytes: int) -> bytes:
            h = bytearray(shp[:100])
            h[24:28] = struct.pack(">i", tamanho_bytes // 2)
            h[36:68] = struct.pack("<4d", *caixa)
            return bytes(h)

        registros = bytearray()
        for fid in fids:
            r = dbf[hlen + fid * rlen: hlen + (fid + 1) * rlen]
            assert r[:1] == b" ", f"{origem.name}: FID {fid} apagado no .dbf"
            registros += r
        cab_dbf = bytearray(dbf[:hlen])
        cab_dbf[4:8] = struct.pack("<I", len(fids))

        destino.with_suffix(".shp").write_bytes(cabecalho(pos) + corpo)
        destino.with_suffix(".shx").write_bytes(
            cabecalho(100 + 8 * len(fids)) + indice)
        destino.with_suffix(".dbf").write_bytes(bytes(cab_dbf) + registros + b"\x1a")
        for m in (shp, shx, dbf):
            m.close()
    for ext in (".prj", ".cpg"):
        p = origem.with_suffix(ext)
        if p.exists():
            destino.with_suffix(ext).write_bytes(p.read_bytes())


def _confere(origem: Path, destino: Path) -> int:
    """Lê os dois como o simulador lê e exige igualdade exata."""
    a = gpd.read_file(origem, bbox=BBOX)
    b = gpd.read_file(destino.with_suffix(".shp"), bbox=BBOX)
    assert len(a) == len(b), f"{destino.name}: {len(a)} contra {len(b)} feições"
    assert list(a.columns) == list(b.columns), f"{destino.name}: colunas"
    assert a.crs == b.crs, f"{destino.name}: CRS"
    wa = shapely.to_wkb(a.geometry.values)
    wb = shapely.to_wkb(b.geometry.values)
    assert all(x == y for x, y in zip(wa, wb)), f"{destino.name}: geometria"
    pd.testing.assert_frame_equal(a.drop(columns="geometry"),
                                  b.drop(columns="geometry"))
    return len(b)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def monta(saida: Path) -> Path:
    stage = saida / "bases_mg"
    if stage.exists() and any(stage.iterdir()):
        raise SystemExit(f"{stage} não está vazia; apague-a antes")
    stage.mkdir(parents=True, exist_ok=True)

    camadas = {}
    for rel, origem in CAMADAS.items():
        fids = _fids_no_retangulo(origem)
        n_total = pyogrio.read_info(origem)["features"]
        destino = stage / rel
        _copia_registros(origem, destino, fids)
        n = _confere(origem, destino)
        camadas[rel + ".shp"] = {"origem": origem.name, "feicoes_origem": n_total,
                                 "feicoes_recorte": n}
        print(f"  {rel:42s} {n:>9d} de {n_total:>9d} feições  conferido", flush=True)

    for rel, origem in INTEIROS.items():
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        (stage / rel).write_bytes(origem.read_bytes())
    terr = sorted(p for p in S.TERRITORIOS_DIR.iterdir()
                  if p.suffix.lower() in EXTS_TERRITORIOS)
    assert terr, f"nenhum território em {S.TERRITORIOS_DIR}"
    (stage / "territorios").mkdir(exist_ok=True)
    for p in terr:
        (stage / "territorios" / p.name).write_bytes(p.read_bytes())

    arquivos = sorted(p for p in stage.rglob("*") if p.is_file())
    manifesto = {
        "pacote": NOME_ZIP,
        "gerado_em": date.today().isoformat(),
        "gerado_por": "python -m wildfire.geoprep.recorta_bases_mg",
        "sha256_do_script": _sha256(Path(__file__)),
        "retangulo_lon_lat": BBOX,
        "pyogrio": pyogrio.__version__,
        "gdal": pyogrio.__gdal_version_string__,
        "camadas": camadas,
        "arquivos": {p.relative_to(stage).as_posix():
                     {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                     for p in arquivos},
    }
    (stage / MANIFESTO).write_text(json.dumps(manifesto, indent=1,
                                              ensure_ascii=False),
                                   encoding="utf-8", newline="\n")

    final = saida / NOME_ZIP
    tmp = final.with_suffix(".zip.parcial")
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for p in sorted(p for p in stage.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(p.relative_to(stage).as_posix(), DATA_FIXA)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(p, "rb") as fin, z.open(info, "w", force_zip64=True) as fout:
                for bloco in iter(lambda: fin.read(1 << 20), b""):
                    fout.write(bloco)
    tmp.replace(final)
    print(f"-> {final}  ({final.stat().st_size / 1e6:.0f} MB)  sha256 {_sha256(final)}")
    return final


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--saida", type=Path, required=True,
                    help="pasta onde gravar bases_mg_v1.zip")
    monta(ap.parse_args().saida)
