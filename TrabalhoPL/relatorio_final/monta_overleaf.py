# -*- coding: utf-8 -*-
"""Empacota o relatório final para o Overleaf (lista de inclusão).

O Overleaf precisa ainda de `sbc-template.sty` e `sbc.bst`, do modelo oficial
"SBC Conferences Template". Sem eles o main.tex compila com margens
equivalentes e bibliografia `plain`.

USO
    python TrabalhoPL/relatorio_final/monta_overleaf.py
"""
import zipfile
from pathlib import Path

AQUI = Path(__file__).resolve().parent
ARQUIVOS = ["main.tex", "numeros.tex", "tab_instancias.tex", "tab_escada.tex",
            "referencias.bib", "figs/redes_mecanismo.png",
            "figs/qualidade_tempo.png", "figs/sensibilidade.png"]
SAIDA = AQUI.parent / "relatorio_final_overleaf.zip"

faltam = [a for a in ARQUIVOS if not (AQUI / a).exists()]
assert not faltam, faltam
with zipfile.ZipFile(SAIDA, "w", zipfile.ZIP_DEFLATED) as z:
    for a in ARQUIVOS:
        z.write(AQUI / a, a)
print("%d arquivos, %.1f MB -> %s" % (len(ARQUIVOS), SAIDA.stat().st_size / 1e6, SAIDA))
