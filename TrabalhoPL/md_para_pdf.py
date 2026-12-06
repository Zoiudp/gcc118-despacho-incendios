#!/usr/bin/env python3
"""
md_para_pdf.py — converte os relatórios do Trabalho Prático para .pdf.

POR QUE EXISTE
    Mesma razão do `md_para_docx.py`: os relatórios são escritos em Markdown,
    que o repositório versiona bem, e a entrega pede um arquivo pronto. Nesta
    máquina não há pandoc, LibreOffice nem Word; há `reportlab`, que gera PDF
    diretamente.

A FONTE É REGISTRADA DE PROPÓSITO
    As fontes padrão do reportlab usam WinAnsi, que **não tem grego nem setas**.
    O relatório usa φ, ρ, τ, β, ≈ e →, e todos sairiam como quadradinhos. Por
    isso Arial e Consolas são registradas do diretório de fontes do Windows,
    com os quatro estilos, e há uma verificação explícita de glifos ausentes ao
    final da conversão — erro silencioso de fonte é o tipo de defeito que só
    aparece na página impressa.

O QUE ELE TRATA
    títulos (#, ##, ###)        → três níveis, com espaçamento próprio
    tabelas de canos            → tabelas com largura por conteúdo, 1ª linha
                                  em negrito e fundo claro
    ```blocos de código```      → monoespaçado, fundo cinza, sem quebra de linha
    > citação                   → recuo com barra lateral
    - item / 1. item            → listas
    ![alt](caminho)             → imagem ajustada à mancha, com legenda
    **negrito** *itálico* `cód` → recursivo, inclusive dentro de negrito
    $matemática$                → sobrescrito e subscrito reais

Uso:
    python TrabalhoPL/md_para_pdf.py TrabalhoPL/Fase2_Modelagem.md
"""
from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

FONTES = Path(r"C:\Windows\Fonts")
CINZA = colors.HexColor("#444444")
CINZA_CLARO = colors.HexColor("#f2f2f2")
BORDA = colors.HexColor("#c8c8c8")
TINTA = colors.HexColor("#1a1a1a")

SIMBOLOS = [
    # Ambientes e agrupadores vêm PRIMEIRO: se um `\text{...}` sobreviver até
    # a troca genérica de `\palavra`, a chave fica órfã na página.
    (r"\\begin\{cases\}", "{ "), (r"\\end\{cases\}", " }"),
    (r"\\\\", "; "), (r"&", " "),
    (r"\\text\{([^}]*)\}", r"\1"), (r"\\texttt\{([^}]*)\}", r"\1"),
    (r"\\mathrm\{([^}]*)\}", r"\1"), (r"\\vec\{([^}]*)\}", r"\1"),
    # Um nível de aninhamento: `\frac{d_{ij}}{R_{ij}}` tem chaves dentro das
    # chaves, e um `[^{}]*` simples não casa — sobrava `frac{...}{...}` na
    # página, com a barra de fração perdida.
    (r"\\frac\{((?:[^{}]|\{[^{}]*\})*)\}\{((?:[^{}]|\{[^{}]*\})*)\}",
     r"(\1)/(\2)"),
    (r"\\_", "_"),
    (r"\\left", ""), (r"\\right", ""),
    (r"\\qquad", "\u2003"), (r"\\quad", "\u2002"),
    (r"\\tan", "tan"), (r"\\sin", "sen"), (r"\\cos", "cos"),
    (r"\\log", "log"), (r"\\exp", "exp"),
    (r"\^\\circ", "°"),
    (r"\\approx", "≈"), (r"\\times", "×"), (r"\\pm", "±"),
    (r"\\to", "→"), (r"\\le\b", "≤"), (r"\\ge\b", "≥"),
    (r"\\leq", "≤"), (r"\\geq", "≥"), (r"\\in\b", "∈"),
    (r"\\cdot", "·"), (r"\\ldots", "…"), (r"\\varnothing", "∅"),
    (r"\\sum", "∑"), (r"\\Delta", "Δ"), (r"\\sqrt", "√"),
    (r"\\alpha", "α"), (r"\\beta", "β"), (r"\\kappa", "κ"), (r"\\rho", "ρ"),
    (r"\\sigma", "σ"), (r"\\Lambda", "Λ"), (r"\\varrho", "ϱ"),
    (r"\\theta", "θ"), (r"\\phi", "φ"), (r"\\varepsilon", "ε"),
    (r"\\epsilon", "ε"), (r"\\xi", "ξ"), (r"\\eta", "η"), (r"\\tau", "τ"),
    (r"\\mu", "μ"), (r"\\lambda", "λ"), (r"\\gamma", "γ"),
    (r"\\max", "max"), (r"\\min", "min"),
    (r"\\mathcal\{([^}]*)\}", r"\1"), (r"\\emph\{([^}]*)\}", r"\1"),
    (r"\{,\}", ","), (r"\{\.\}", "."),
    (r"\\,", "\u2009"), (r"\\;", "\u2009"), (r"\\!", ""), (r"\\ ", " "),
    (r"\\\{", "{"), (r"\\\}", "}"),
    # Rede de seguran\u00e7a: qualquer `\palavra` que tenha escapado vira a palavra
    # sem a contrabarra. Melhor perder o s\u00edmbolo do que imprimir `\varrho`.
    (r"\\([a-zA-Z]+)", r"\1"),
]


def registra_fontes() -> tuple[str, str]:
    """Arial e Consolas, com os quatro estilos. Devolve (serifada, mono)."""
    pares = [("Rel", "arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"),
             ("Mono", "consola.ttf", "consolab.ttf", None, None)]
    for nome, reg, bd, it, bi in pares:
        pdfmetrics.registerFont(TTFont(nome, str(FONTES / reg)))
        pdfmetrics.registerFont(TTFont(nome + "-B", str(FONTES / bd)))
        if it:
            pdfmetrics.registerFont(TTFont(nome + "-I", str(FONTES / it)))
            pdfmetrics.registerFont(TTFont(nome + "-BI", str(FONTES / bi)))
        else:
            pdfmetrics.registerFont(TTFont(nome + "-I", str(FONTES / reg)))
            pdfmetrics.registerFont(TTFont(nome + "-BI", str(FONTES / bd)))
        pdfmetrics.registerFontFamily(nome, normal=nome, bold=nome + "-B",
                                      italic=nome + "-I",
                                      boldItalic=nome + "-BI")
    return "Rel", "Mono"


def _latex(t: str) -> str:
    for padrao, troca in SIMBOLOS:
        t = re.sub(padrao, troca, t)
    return t


def math_markup(texto: str) -> str:
    """`$...$` → marcação do reportlab, com índices reais."""
    t = _latex(texto)
    saida, i = [], 0
    while i < len(t):
        c = t[i]
        if c in "^_" and i + 1 < len(t):
            i += 1
            if t[i] == "{":
                fim = t.find("}", i)
                corpo, i = (t[i + 1:fim], fim + 1) if fim > 0 else (t[i + 1:], len(t))
            else:
                corpo, i = t[i], i + 1
            tag = "super" if c == "^" else "sub"
            saida.append(f"<{tag}><i>{html.escape(corpo)}</i></{tag}>")
            continue
        j = i
        while j < len(t) and t[j] not in "^_":
            j += 1
        saida.append(f"<i>{html.escape(t[i:j])}</i>")
        i = j
    return "".join(saida)


INLINE = re.compile(
    r"(?P<code>`(?P<code_in>[^`]+)`)"
    r"|(?P<math>\$(?P<math_in>[^$]+)\$)"
    r"|(?P<link>\[(?P<link_rot>[^\]]+)\]\((?P<link_dst>[^)]+)\))"
    r"|(?P<bold>\*\*(?P<bold_in>.+?)\*\*(?!\*))"
    r"|(?P<ital>(?<!\*)\*(?!\*)(?P<ital_in>.+?)(?<!\*)\*(?!\*))",
    re.DOTALL)


def inline(texto: str, mono: str = "Mono") -> str:
    """Markdown inline → marcação do reportlab, recursiva."""
    saida, pos = [], 0
    for m in INLINE.finditer(texto):
        if m.start() > pos:
            saida.append(html.escape(texto[pos:m.start()]))
        if m.group("code") is not None:
            saida.append(f'<font face="{mono}" size="8.5">'
                         f'{html.escape(m.group("code_in"))}</font>')
        elif m.group("math") is not None:
            saida.append(math_markup(m.group("math_in")))
        elif m.group("bold") is not None:
            saida.append(f"<b>{inline(m.group('bold_in'), mono)}</b>")
        elif m.group("ital") is not None:
            saida.append(f"<i>{inline(m.group('ital_in'), mono)}</i>")
        elif m.group("link") is not None:
            rot = inline(m.group("link_rot"), mono)
            dst = m.group("link_dst")
            saida.append(f'<link href="{html.escape(dst)}" color="#0645ad">'
                         f'{rot}</link>' if dst.startswith("http") else rot)
        pos = m.end()
    if pos < len(texto):
        saida.append(html.escape(texto[pos:]))
    return "".join(saida)


def _e_sep(l: str) -> bool:
    # Os `|` internos contam: `|---|---|` vira `---|---` depois do strip, e
    # sem o `|` no conjunto a linha separadora saía como linha de dados.
    corpo = l.strip().strip("|")
    return "-" in corpo and set(corpo) <= set("-:| ")


INICIO_DE_BLOCO = re.compile(r"^(\||#|```|>|[-*+] |\d+\.\s|!\[|\$\$)")


def _continuacao(linhas: list[str], i: int) -> tuple[list[str], int]:
    """Linhas recuadas que continuam um item de lista.

    Sem isto, só a primeira linha do item entrava no marcador, e o resto do
    item saía como parágrafo solto logo abaixo."""
    extra = []
    while (i < len(linhas) and linhas[i].strip()
           and linhas[i][:1] in (" ", "\t")
           and not INICIO_DE_BLOCO.match(linhas[i].strip())):
        extra.append(linhas[i].strip())
        i += 1
    return extra, i


def monta_tabela(linhas, estilos, larg_total, mono):
    cels = [[c.strip() for c in l.strip().strip("|").split("|")]
            for l in linhas if not _e_sep(l)]
    n_col = max(len(r) for r in cels)
    # largura por conteúdo: colunas de texto longo ficam largas, as de número
    # estreitas. Sem isto, sete colunas iguais espremem a primeira e sobra
    # espaço nas últimas.
    pesos = []
    for j in range(n_col):
        m = max((len(r[j]) for r in cels if j < len(r)), default=1)
        pesos.append(max(m, 3) ** 0.75)
    soma = sum(pesos)
    larg = [larg_total * p / soma for p in pesos]
    corpo = [[Paragraph(inline(r[j] if j < len(r) else "", mono),
                        estilos["cab_tab" if i == 0 else "cel"])
              for j in range(n_col)] for i, r in enumerate(cels)]
    t = Table(corpo, colWidths=larg, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, BORDA),
        ("BACKGROUND", (0, 0), (-1, 0), CINZA_CLARO),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def converte(md: Path, out: Path) -> None:
    rel, mono = registra_fontes()
    doc = SimpleDocTemplate(
        str(out), pagesize=A4, leftMargin=2.3 * cm, rightMargin=2.3 * cm,
        topMargin=2.0 * cm, bottomMargin=2.0 * cm,
        title=md.stem, author="Rodrigo Marques Duarte")
    larg = doc.width

    base = getSampleStyleSheet()["BodyText"]
    E = {
        "corpo": ParagraphStyle("corpo", base, fontName=rel, fontSize=9.5,
                                leading=13.5, alignment=TA_JUSTIFY,
                                spaceAfter=5, textColor=TINTA),
        "h1": ParagraphStyle("h1", base, fontName=rel + "-B", fontSize=16,
                             leading=20, spaceBefore=4, spaceAfter=8,
                             textColor=TINTA),
        "h2": ParagraphStyle("h2", base, fontName=rel + "-B", fontSize=12.5,
                             leading=16, spaceBefore=14, spaceAfter=6,
                             textColor=TINTA),
        "h3": ParagraphStyle("h3", base, fontName=rel + "-B", fontSize=10.5,
                             leading=14, spaceBefore=10, spaceAfter=4,
                             textColor=TINTA),
        "h4": ParagraphStyle("h4", base, fontName=rel + "-BI", fontSize=10,
                             leading=13, spaceBefore=8, spaceAfter=3,
                             textColor=TINTA),
        "cel": ParagraphStyle("cel", base, fontName=rel, fontSize=8,
                              leading=10.5, spaceAfter=0, textColor=TINTA),
        "cab_tab": ParagraphStyle("cab_tab", base, fontName=rel + "-B",
                                  fontSize=8, leading=10.5, spaceAfter=0,
                                  textColor=TINTA),
        "codigo": ParagraphStyle("codigo", base, fontName=mono, fontSize=7.8,
                                 leading=10, spaceAfter=0, textColor=TINTA),
        "cit": ParagraphStyle("cit", base, fontName=rel + "-I", fontSize=9,
                              leading=12.5, leftIndent=14, spaceAfter=5,
                              textColor=CINZA, alignment=TA_JUSTIFY),
        "leg": ParagraphStyle("leg", base, fontName=rel + "-I", fontSize=8,
                              leading=11, alignment=TA_CENTER,
                              textColor=CINZA, spaceAfter=8),
        "eq": ParagraphStyle("eq", base, fontName=rel, fontSize=10,
                             leading=15, alignment=TA_CENTER, spaceBefore=6,
                             spaceAfter=8, textColor=TINTA),
        "li": ParagraphStyle("li", base, fontName=rel, fontSize=9.5,
                             leading=13, leftIndent=14, bulletIndent=4,
                             spaceAfter=3, alignment=TA_JUSTIFY,
                             textColor=TINTA),
    }

    fluxo, linhas, i = [], md.read_text(encoding="utf-8").split("\n"), 0
    while i < len(linhas):
        l, s = linhas[i], linhas[i].strip()

        if not s or s in ("---", "***", "___"):
            i += 1
            continue

        if s.startswith("$$"):                               # equação em bloco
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
            fluxo.append(Paragraph(math_markup(corpo), E["eq"]))
            continue

        if s.startswith("```"):                              # código
            i += 1
            bloco = []
            while i < len(linhas) and not linhas[i].strip().startswith("```"):
                bloco.append(linhas[i])
                i += 1
            i += 1
            celula = [[Paragraph(
                "<br/>".join(html.escape(x).replace(" ", "&nbsp;")
                             for x in bloco) or "&nbsp;", E["codigo"])]]
            t = Table(celula, colWidths=[larg], hAlign="LEFT")
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), CINZA_CLARO),
                ("BOX", (0, 0), (-1, -1), 0.4, BORDA),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
            fluxo += [t, Spacer(1, 7)]
            continue

        if s.startswith("|"):                                # tabela
            bloco = []
            while i < len(linhas) and linhas[i].strip().startswith("|"):
                bloco.append(linhas[i])
                i += 1
            fluxo += [monta_tabela(bloco, E, larg, mono), Spacer(1, 8)]
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            n = min(len(m.group(1)), 4)
            fluxo.append(Paragraph(inline(m.group(2), mono), E[f"h{n}"]))
            i += 1
            continue

        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", s)
        if m:
            cam = (md.parent / m.group(2)).resolve()
            if cam.exists():
                from reportlab.lib.utils import ImageReader
                iw, ih = ImageReader(str(cam)).getSize()
                w = min(larg, iw * 0.75)
                img = Image(str(cam), width=w, height=ih * w / iw)
                img.hAlign = "CENTER"
                peca = [img]
                if m.group(1):
                    peca.append(Paragraph(inline(m.group(1), mono), E["leg"]))
                fluxo.append(KeepTogether(peca))
            else:
                fluxo.append(Paragraph(f"[figura ausente: {m.group(2)}]",
                                       E["corpo"]))
            i += 1
            continue

        if s.startswith(">"):                                # citação
            bloco = []
            while i < len(linhas) and linhas[i].strip().startswith(">"):
                bloco.append(linhas[i].strip().lstrip(">").strip())
                i += 1
            fluxo.append(Paragraph(inline(" ".join(bloco), mono), E["cit"]))
            continue

        m = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m:
            extra, i = _continuacao(linhas, i + 1)
            fluxo.append(Paragraph(inline(" ".join([m.group(2)] + extra), mono),
                                   E["li"], bulletText=m.group(1) + "."))
            continue

        if s.startswith(("- ", "* ", "+ ")):
            extra, i = _continuacao(linhas, i + 1)
            fluxo.append(Paragraph(inline(" ".join([s[2:]] + extra), mono),
                                   E["li"], bulletText="\u2022"))
            continue

        bloco = []
        while i < len(linhas) and linhas[i].strip() and \
                not re.match(r"^(\||#|```|>|[-*+] |\d+\.\s|!\[)",
                             linhas[i].strip()) and \
                linhas[i].strip() not in ("---", "***", "___"):
            bloco.append(linhas[i].strip())
            i += 1
        if bloco:
            fluxo.append(Paragraph(inline(" ".join(bloco), mono), E["corpo"]))
        else:
            i += 1

    doc.build(fluxo)
    print(f"-> {out}")
    _confere_glifos(md, rel)


def _confere_glifos(md: Path, fonte: str) -> None:
    """Algum caractere do texto não existe na fonte? Sai quadradinho."""
    from reportlab.pdfbase.pdfmetrics import getFont
    f = getFont(fonte)
    texto = md.read_text(encoding="utf-8")
    # Confere tambem o texto DEPOIS da troca de LaTeX: `\in` vira `∈` so na
    # conversao, e passava sem ser visto (22/11/2026: "α □ [0, 1]" no PDF).
    texto += _latex(texto)
    # Pelo mapa de caracteres da fonte, nao pela largura: o glifo ausente
    # desenha o quadrado de substituicao, que tem largura positiva.
    mapa = getattr(getattr(f, "face", None), "charToGlyph", None)
    faltam = set()
    for ch in set(texto):
        if ch in "\n\r\t" or ch.isspace():
            continue
        try:
            if mapa is not None:
                if ord(ch) not in mapa:
                    faltam.add(ch)
            elif f.stringWidth(ch, 10) <= 0:
                faltam.add(ch)
        except Exception:
            faltam.add(ch)
    print("  glifos ausentes na fonte: "
          + (", ".join(repr(c) for c in sorted(faltam)) if faltam else "nenhum"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("md", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    converte(a.md, a.out or a.md.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
