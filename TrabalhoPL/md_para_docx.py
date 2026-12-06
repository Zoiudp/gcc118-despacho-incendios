#!/usr/bin/env python3
"""
md_para_docx.py — converte os relatórios do Trabalho Prático para .docx.

POR QUE EXISTE
    Os relatórios das fases são escritos em Markdown, que é o que o repositório
    versiona bem. A entrega é em .docx. Nesta máquina não há pandoc nem
    LibreOffice, então a conversão é feita com `python-docx`, que já está no
    ambiente.

O QUE ELE TRATA
    títulos (#, ##, ###)          → estilos Heading 1-3
    tabelas de canos (|...|)      → tabelas do Word, 1ª linha em negrito
    ![alt](caminho)               → imagem embutida, largura da mancha
    - item / 1. item              → listas com marcador e numeradas
    **negrito** *itálico* `código`  → formatação de caractere
    [texto](destino)              → texto (o destino vira nota entre parênteses
                                    só quando é URL; caminho local fica só no
                                    texto, porque o .docx viaja sem o repositório)
    $matemática$                  → sobrescrito e subscrito REAIS do Word

    A matemática é simples neste projeto — símbolo com índice — e por isso vale
    renderizá-la em vez de deixar `$Z_1$` cru na página que o avaliador lê.
    Não há suporte a ambiente de equação (OMML); se algum relatório futuro
    precisar de equação em display, esta é a hora de trocar por pandoc.

Uso:
    python TrabalhoPL/md_para_docx.py TrabalhoPL/Fase2_Modelagem.md
    python TrabalhoPL/md_para_docx.py entrada.md --out saida.docx
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Inches, Pt, RGBColor

# LaTeX → Unicode. Só o que estes relatórios usam; acrescentar quando faltar.
#
# A ORDEM IMPORTA. Ambientes e agrupadores vêm primeiro: se um `\text{...}`
# sobreviver até a troca genérica de `\palavra`, a chave fica órfã na página.
# A última regra é rede de segurança — qualquer macro que escapou perde a
# contrabarra, porque imprimir `\varrho` é pior que imprimir `varrho`.
SIMBOLOS = [
    (r"\\begin\{cases\}", "{ "), (r"\\end\{cases\}", " }"),
    (r"\\\\", "; "), (r"&", " "),
    (r"\\text\{([^}]*)\}", r"\1"), (r"\\texttt\{([^}]*)\}", r"\1"),
    (r"\\mathrm\{([^}]*)\}", r"\1"), (r"\\vec\{([^}]*)\}", r"\1"),
    # um nível de aninhamento: `\frac{d_{ij}}{R_{ij}}` tem chaves nas chaves
    (r"\\frac\{((?:[^{}]|\{[^{}]*\})*)\}\{((?:[^{}]|\{[^{}]*\})*)\}",
     r"(\1)/(\2)"),
    (r"\\_", "_"),
    (r"\\left", ""), (r"\\right", ""),
    (r"\\qquad", "\u2003"), (r"\\quad", "\u2002"),
    (r"\\tan", "tan"), (r"\\sin", "sen"), (r"\\cos", "cos"),
    (r"\\theta", "θ"), (r"\\phi", "φ"), (r"\\varepsilon", "ε"),
    (r"\\epsilon", "ε"), (r"\\xi", "ξ"), (r"\\eta", "η"), (r"\\tau", "τ"),
    (r"\\mu", "μ"), (r"\\lambda", "λ"), (r"\\gamma", "γ"),
    (r"\\sum", "∑"), (r"\\Delta", "Δ"), (r"\\sqrt", "√"),
    (r"\\max", "max"), (r"\\min", "min"),
    (r"\^\\circ", "°"),          # antes de tratar ^: o grau já vem elevado
    (r"\\approx", "≈"), (r"\\times", "×"), (r"\\pm", "±"),
    (r"\\to", "→"), (r"\\leq", "≤"), (r"\\geq", "≥"), (r"\\in", "∈"),
    (r"\\cdot", "·"), (r"\\ldots", "…"), (r"\\varnothing", "∅"),
    (r"\\alpha", "α"), (r"\\beta", "β"), (r"\\kappa", "κ"), (r"\\rho", "ρ"),
    (r"\\sigma", "σ"), (r"\\Lambda", "Λ"), (r"\\varrho", "ϱ"),
    (r"\{,\}", ","), (r"\{\.\}", "."),   # vírgula decimal do LaTeX
    (r"\\,", " "), (r"\\;", " "), (r"\\!", ""), (r"\\ ", " "),
    (r"\\\{", "{"), (r"\\\}", "}"),
    (r"\\([a-zA-Z]+)", r"\1"),           # rede de segurança
]

CINZA = RGBColor(0x44, 0x44, 0x44)


def _limpa_latex(t: str) -> str:
    for padrao, troca in SIMBOLOS:
        t = re.sub(padrao, troca, t)
    return t


def escreve_math(par, texto: str, negrito: bool = False) -> None:
    """Emite `texto` (conteúdo entre $...$) como runs com índices reais."""
    t = _limpa_latex(texto)
    i = 0
    while i < len(t):
        c = t[i]
        if c in "^_" and i + 1 < len(t):
            i += 1
            if t[i] == "{":                      # grupo {ru}
                fim = t.find("}", i)
                corpo = t[i + 1:fim] if fim > 0 else t[i + 1:]
                i = fim + 1 if fim > 0 else len(t)
            else:                                # caractere único
                corpo = t[i]
                i += 1
            r = par.add_run(corpo)
            r.italic, r.bold = True, negrito
            if c == "^":
                r.font.superscript = True
            else:
                r.font.subscript = True
            continue
        # texto comum da fórmula: letras em itálico, o resto reto
        j = i
        while j < len(t) and t[j] not in "^_":
            j += 1
        r = par.add_run(t[i:j])
        r.italic, r.bold = True, negrito
        i = j


# Ordem importa: código antes de tudo, senão `**` dentro de crase quebra.
#
# O fecho do negrito é `\*\*(?!\*)`: sem isso, em `**texto *itálico* ***` o
# motor casaria as duas primeiras estrelas do `***` final e deixaria uma solta
# na página. Exigindo que o `**` de fecho NÃO seja seguido de outra estrela, o
# itálico interno fecha primeiro e o negrito depois, que é o que o autor quis.
INLINE = re.compile(
    r"(?P<code>`(?P<code_in>[^`]+)`)"
    r"|(?P<math>\$(?P<math_in>[^$]+)\$)"
    r"|(?P<link>\[(?P<link_rot>[^\]]+)\]\((?P<link_dst>[^)]+)\))"
    r"|(?P<bold>\*\*(?P<bold_in>.+?)\*\*(?!\*))"
    r"|(?P<ital>(?<!\*)\*(?!\*)(?P<ital_in>.+?)(?<!\*)\*(?!\*))",
    re.DOTALL)


def escreve_inline(par, texto: str, negrito: bool = False,
                   italico: bool = False) -> None:
    """Preenche um parágrafo já criado, interpretando a formatação inline.

    É RECURSIVA de propósito: `**$t^{fr}$ minutos**` tem matemática dentro de
    negrito, e tratar o negrito como texto literal fazia o `$` ir cru para a
    página. O mesmo vale para itálico dentro de negrito.
    """
    def run(txt: str):
        r = par.add_run(txt)
        r.bold, r.italic = negrito, italico
        return r

    pos = 0
    for m in INLINE.finditer(texto):
        if m.start() > pos:
            run(texto[pos:m.start()])
        # despacho explícito: `lastgroup` é None quando o último grupo a casar
        # é um grupo interno, e o dispatch silenciosamente não fazia nada
        if m.group("code") is not None:
            r = run(m.group("code_in"))
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
        elif m.group("math") is not None:
            escreve_math(par, m.group("math_in"), negrito=negrito)
        elif m.group("bold") is not None:
            escreve_inline(par, m.group("bold_in"), True, italico)
        elif m.group("ital") is not None:
            escreve_inline(par, m.group("ital_in"), negrito, True)
        elif m.group("link") is not None:
            escreve_inline(par, m.group("link_rot"), negrito, italico)
            destino = m.group("link_dst")
            if destino.startswith(("http://", "https://")):
                r = par.add_run(f" ({destino})")
                r.font.size = Pt(9)
                r.font.color.rgb = CINZA
        pos = m.end()
    if pos < len(texto):
        run(texto[pos:])


def _e_separador(linha: str) -> bool:
    # Os `|` internos contam: `|---|---|` vira `---|---` depois do strip, e
    # sem o `|` no conjunto a linha separadora saía como linha de dados.
    corpo = linha.strip().strip("|")
    return "-" in corpo and set(corpo) <= set("-:| ")


INICIO_DE_BLOCO = re.compile(r"^(\||#|```|>|[-*+] |\d+\.\s|!\[|\$\$)")


def _continuacao(linhas: list[str], i: int) -> tuple[list[str], int]:
    """Linhas recuadas que continuam um item de lista (senão viram parágrafo
    solto abaixo do item)."""
    extra = []
    while (i < len(linhas) and linhas[i].strip()
           and linhas[i][:1] in (" ", "\t")
           and not INICIO_DE_BLOCO.match(linhas[i].strip())):
        extra.append(linhas[i].strip())
        i += 1
    return extra, i


def monta_tabela(doc, linhas: list[str]) -> None:
    celulas = [[c.strip() for c in l.strip().strip("|").split("|")]
               for l in linhas if not _e_separador(l)]
    n_col = max(len(r) for r in celulas)
    t = doc.add_table(rows=len(celulas), cols=n_col)
    t.style = "Table Grid"
    t.autofit = True
    for i, linha in enumerate(celulas):
        for j in range(n_col):
            cel = t.cell(i, j)
            cel.text = ""
            par = cel.paragraphs[0]
            par.paragraph_format.space_before = Pt(2)
            par.paragraph_format.space_after = Pt(2)
            texto = linha[j] if j < len(linha) else ""
            escreve_inline(par, texto)
            for r in par.runs:
                r.font.size = Pt(9.5)
                if i == 0:
                    r.bold = True
    doc.add_paragraph()


def converte(md: Path, out: Path) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)      # A4
    for lado in ("left_margin", "right_margin"):
        setattr(sec, lado, Cm(2.5))
    sec.top_margin = sec.bottom_margin = Cm(2.0)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(6)

    largura = sec.page_width - sec.left_margin - sec.right_margin
    linhas = md.read_text(encoding="utf-8").split("\n")
    i = 0
    while i < len(linhas):
        l = linhas[i]
        s = l.strip()

        if not s or s in ("---", "***", "___"):
            i += 1
            continue

        if s.startswith("$$"):                                 # equação em bloco
            bloco = []
            while i < len(linhas):
                bloco.append(linhas[i].strip())
                fechou = (linhas[i].strip().endswith("$$")
                          and (len(bloco) > 1 or len(linhas[i].strip()) > 2))
                i += 1
                if fechou:
                    break
            corpo = " ".join(bloco).strip()
            corpo = corpo[2:] if corpo.startswith("$$") else corpo
            corpo = corpo[:-2] if corpo.endswith("$$") else corpo
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            escreve_math(p, corpo)
            continue

        if s.startswith("|"):                                  # tabela
            bloco = []
            while i < len(linhas) and linhas[i].strip().startswith("|"):
                bloco.append(linhas[i])
                i += 1
            monta_tabela(doc, bloco)
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            nivel = len(m.group(1))
            h = doc.add_heading("", level=min(nivel, 4))
            escreve_inline(h, m.group(2))
            i += 1
            continue

        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", s)
        if m:
            caminho = (md.parent / m.group(2)).resolve()
            if caminho.exists():
                doc.add_picture(str(caminho), width=largura)
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                if m.group(1):
                    leg = doc.add_paragraph()
                    leg.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    r = leg.add_run(m.group(1))
                    r.italic = True
                    r.font.size = Pt(9)
                    r.font.color.rgb = CINZA
            else:
                doc.add_paragraph(f"[figura não encontrada: {m.group(2)}]")
            i += 1
            continue

        m = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m:
            extra, i = _continuacao(linhas, i + 1)
            p = doc.add_paragraph(style="List Number")
            escreve_inline(p, " ".join([m.group(2)] + extra))
            continue

        if s.startswith(("- ", "* ", "+ ")):
            extra, i = _continuacao(linhas, i + 1)
            p = doc.add_paragraph(style="List Bullet")
            escreve_inline(p, " ".join([s[2:]] + extra))
            continue

        # parágrafo: junta as linhas até a próxima linha em branco
        bloco = []
        while i < len(linhas) and linhas[i].strip() and \
                not linhas[i].strip().startswith(("|", "#", "- ", "* ", "!")) \
                and not re.match(r"^\d+\.\s", linhas[i].strip()) \
                and linhas[i].strip() not in ("---", "***", "___"):
            bloco.append(linhas[i].strip())
            i += 1
        if bloco:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            escreve_inline(p, " ".join(bloco))
        else:
            i += 1

    doc.save(out)
    print(f"-> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("md", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    converte(a.md, a.out or a.md.with_suffix(".docx"))


if __name__ == "__main__":
    main()
