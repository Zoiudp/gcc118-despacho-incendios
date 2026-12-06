#!/usr/bin/env python3
"""
baixa_bases_mg.py — instala em `data/` o pacote de bases de Minas Gerais.

O PROBLEMA
    Montar a grade de MG exige bases do IBGE que não cabem no repositório. Elas
    vão num anexo da Release do GitHub (`bases_mg_v1.zip`, gerado por
    `wildfire.geoprep.recorta_bases_mg`). Este módulo baixa esse anexo e o
    instala onde `wildfire.paths` e o simulador procuram.

A REGRA
    1. O arquivo baixado só é aceito se o SHA-256 bater com `SHA256` abaixo.
       Download truncado ou trocado é recusado antes de tocar em `data/`.
    2. Só entram no disco membros do zip que estejam na lista de inclusão
       (`PERMITIDOS`) e que não saiam de `data/`.
    3. Nunca sobrescreve um arquivo existente com conteúdo diferente: se
       `data/` já tem bases (as nacionais, por exemplo, com os mesmos nomes),
       aborta e lista os conflitos. Arquivo idêntico é pulado.
    4. Depois de extrair, confere cada arquivo contra o manifesto do pacote.

USO
    python -m wildfire.geoprep.baixa_bases_mg                  # baixa da Release
    python -m wildfire.geoprep.baixa_bases_mg --arquivo X.zip  # usa cópia local
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from wildfire.paths import DATA_DIR

URL = ("https://github.com/Zoiudp/gcc118-despacho-incendios/releases/download/"
       "bases-mg-v1/bases_mg_v1.zip")
SHA256 = "afef6be0a7f37482f01a2707b7f48ce070281933b021494f9f60d7bea031be64"
MANIFESTO = "BASES_MG_MANIFESTO.json"
PERMITIDOS = ("bc250/", "vege_area/", "pop_ibge/", "altimetria/", "territorios/")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def _baixa(destino: Path) -> Path:
    tmp = destino.with_suffix(".parcial")
    print(f"baixando {URL}")
    with urllib.request.urlopen(URL) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        lido = 0
        for bloco in iter(lambda: r.read(1 << 20), b""):
            f.write(bloco)
            lido += len(bloco)
            if total:
                print(f"\r  {lido / 1e6:7.0f} de {total / 1e6:.0f} MB", end="",
                      flush=True)
    print()
    tmp.replace(destino)
    return destino


def _membros_seguros(z: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    seguros = []
    for info in z.infolist():
        if info.is_dir():
            continue
        p = PurePosixPath(info.filename)
        if p.is_absolute() or ".." in p.parts or "\\" in info.filename:
            raise SystemExit(f"membro recusado (caminho inseguro): {info.filename}")
        if info.filename != MANIFESTO and not info.filename.startswith(PERMITIDOS):
            raise SystemExit(f"membro recusado (fora da lista): {info.filename}")
        seguros.append(info)
    return seguros


def instala(arquivo: Path, data: Path = DATA_DIR) -> None:
    obtido = _sha256(arquivo)
    if obtido != SHA256:
        raise SystemExit(f"SHA-256 não confere: esperado {SHA256}, obtido {obtido}. "
                         "Download incompleto ou arquivo errado; nada foi instalado.")
    with zipfile.ZipFile(arquivo) as z:
        membros = _membros_seguros(z)
        manifesto = json.loads(z.read(MANIFESTO))["arquivos"]
        conflitos, novos = [], []
        for info in membros:
            alvo = data / info.filename
            if info.filename == MANIFESTO or not alvo.exists():
                novos.append(info)
            elif _sha256(alvo) != manifesto[info.filename]["sha256"]:
                conflitos.append(info.filename)
        if conflitos:
            raise SystemExit(
                "data/ já tem arquivos com o mesmo nome e conteúdo diferente; "
                "nada foi instalado:\n  " + "\n  ".join(conflitos))
        for info in novos:
            alvo = data / info.filename
            alvo.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as fin, open(alvo, "wb") as fout:
                shutil.copyfileobj(fin, fout, 1 << 20)
    erros = [rel for rel, m in manifesto.items()
             if _sha256(data / rel) != m["sha256"]]
    if erros:
        raise SystemExit("arquivos instalados não conferem com o manifesto:\n  "
                         + "\n  ".join(erros))
    print(f"ok: {len(manifesto)} arquivos em {data}, todos conferidos.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arquivo", type=Path,
                    help="zip já baixado (se omitido, baixa da Release)")
    a = ap.parse_args()
    if a.arquivo is None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        a.arquivo = _baixa(DATA_DIR / "bases_mg_v1.zip")
    instala(a.arquivo)
    sys.exit(0)
