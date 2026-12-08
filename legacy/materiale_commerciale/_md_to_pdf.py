#!/usr/bin/env python3
"""
Convertitore Markdown -> PDF formale (reportlab, pure-Python).

Gestisce: titoli (#, ##, ###), grassetto **...**, corsivo *...*, codice
`...`, elenchi puntati (- / *), elenchi numerati, citazioni (>), righe
orizzontali (---), tabelle Markdown e blocchi di codice ```.

Uso:
    python _md_to_pdf.py input.md "/percorso/output.pdf" "Titolo documento"
"""
import re
import sys
import html

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, HRFlowable, ListFlowable, ListItem,
                                Preformatted)

NAVY = colors.HexColor("#0b2545")
ACCENT = colors.HexColor("#13678a")
GREY = colors.HexColor("#5b6b7b")
LIGHT = colors.HexColor("#eef3f7")
LINE = colors.HexColor("#c7d3dd")


def styles():
    ss = getSampleStyleSheet()
    out = {}
    out["title"] = ParagraphStyle("title", parent=ss["Title"], fontName="Helvetica-Bold",
                                  fontSize=20, textColor=NAVY, spaceAfter=4, leading=24)
    out["h1"] = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15,
                               textColor=NAVY, spaceBefore=14, spaceAfter=6, leading=19)
    out["h2"] = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12.5,
                               textColor=ACCENT, spaceBefore=12, spaceAfter=5, leading=16)
    out["h3"] = ParagraphStyle("h3", fontName="Helvetica-Bold", fontSize=11,
                               textColor=GREY, spaceBefore=9, spaceAfter=4, leading=14)
    out["body"] = ParagraphStyle("body", fontName="Helvetica", fontSize=10,
                                 textColor=colors.HexColor("#1c2733"), leading=15,
                                 spaceAfter=6, alignment=TA_JUSTIFY)
    out["bullet"] = ParagraphStyle("bullet", parent=out["body"], alignment=TA_LEFT,
                                   spaceAfter=2)
    out["quote"] = ParagraphStyle("quote", parent=out["body"], leftIndent=10,
                                  textColor=GREY, fontName="Helvetica-Oblique",
                                  borderColor=LINE, alignment=TA_LEFT, spaceAfter=6)
    out["cell"] = ParagraphStyle("cell", fontName="Helvetica", fontSize=9,
                                 textColor=colors.HexColor("#1c2733"), leading=12)
    out["cellh"] = ParagraphStyle("cellh", fontName="Helvetica-Bold", fontSize=9,
                                  textColor=colors.white, leading=12)
    out["code"] = ParagraphStyle("code", fontName="Courier", fontSize=8.5,
                                 textColor=colors.HexColor("#1c2733"), leading=11.5,
                                 backColor=LIGHT, borderPadding=6, spaceAfter=6)
    return out


def inline(text: str) -> str:
    """Markdown inline -> reportlab mini-HTML."""
    text = html.escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r'<font face="Courier">\1</font>', text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1", text)  # drop link urls
    return text


def parse(md: str, S):
    lines = md.split("\n")
    flow = []
    i = 0
    n = len(lines)

    def flush_para(buf):
        if buf:
            flow.append(Paragraph(inline(" ".join(buf)), S["body"]))
            buf.clear()

    para = []
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # code block
        if stripped.startswith("```"):
            flush_para(para)
            i += 1
            code = []
            while i < n and not lines[i].strip().startswith("```"):
                code.append(lines[i])
                i += 1
            i += 1
            flow.append(Preformatted("\n".join(code) or " ", S["code"]))
            continue

        # table (line with | and next line of dashes)
        if "|" in line and i + 1 < n and re.match(r"^\s*\|?[\s:|-]+\|?\s*$", lines[i + 1]) and "-" in lines[i + 1]:
            flush_para(para)
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < n and "|" in lines[i] and lines[i].strip():
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            data = [[Paragraph(inline(c), S["cellh"]) for c in header]]
            for r in rows:
                while len(r) < len(header):
                    r.append("")
                data.append([Paragraph(inline(c), S["cell"]) for c in r[:len(header)]])
            t = Table(data, hAlign="LEFT", repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                ("GRID", (0, 0), (-1, -1), 0.5, LINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            flow.append(Spacer(1, 4))
            flow.append(t)
            flow.append(Spacer(1, 6))
            continue

        # horizontal rule
        if re.match(r"^\s*(---|\*\*\*|___)\s*$", line):
            flush_para(para)
            flow.append(Spacer(1, 4))
            flow.append(HRFlowable(width="100%", thickness=0.7, color=LINE))
            flow.append(Spacer(1, 4))
            i += 1
            continue

        # headings
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            flush_para(para)
            level = len(m.group(1))
            key = {1: "h1", 2: "h2", 3: "h3"}.get(level, "h3")
            flow.append(Paragraph(inline(m.group(2)), S[key]))
            i += 1
            continue

        # blockquote
        if stripped.startswith(">"):
            flush_para(para)
            quote = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(quote)), S["quote"]))
            continue

        # bullet / numbered list
        if re.match(r"^\s*([-*])\s+", line) or re.match(r"^\s*\d+\.\s+", line):
            flush_para(para)
            items = []
            ordered = bool(re.match(r"^\s*\d+\.\s+", line))
            while i < n and (re.match(r"^\s*([-*])\s+", lines[i]) or re.match(r"^\s*\d+\.\s+", lines[i])):
                txt = re.sub(r"^\s*([-*]|\d+\.)\s+", "", lines[i])
                # checkbox rendering
                txt = txt.replace("[ ]", "☐").replace("[x]", "☑")
                items.append(ListItem(Paragraph(inline(txt), S["bullet"]),
                                      leftIndent=12))
                i += 1
            flow.append(ListFlowable(
                items, bulletType="1" if ordered else "bullet",
                start="1" if ordered else None,
                bulletColor=ACCENT, leftIndent=14, bulletFontSize=8))
            flow.append(Spacer(1, 4))
            continue

        # blank line -> paragraph break
        if not stripped:
            flush_para(para)
            i += 1
            continue

        para.append(stripped)
        i += 1

    flush_para(para)
    return flow


def header_footer(canvas, doc, title):
    canvas.saveState()
    w, h = A4
    # header band
    canvas.setFillColor(NAVY)
    canvas.rect(0, h - 16 * mm, w, 16 * mm, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(18 * mm, h - 10.5 * mm, "SPECTRUM Live")
    canvas.setFont("Helvetica", 8)
    canvas.drawRightString(w - 18 * mm, h - 10.5 * mm, title)
    # footer
    canvas.setStrokeColor(LINE)
    canvas.line(18 * mm, 14 * mm, w - 18 * mm, 14 * mm)
    canvas.setFillColor(GREY)
    canvas.setFont("Helvetica", 7.5)
    canvas.drawString(18 * mm, 9 * mm, "Documento riservato — uso commerciale")
    canvas.drawRightString(w - 18 * mm, 9 * mm, f"Pag. {doc.page}")
    canvas.restoreState()


def convert(md_path, pdf_path, title):
    with open(md_path, encoding="utf-8") as f:
        md = f.read()
    S = styles()
    doc = SimpleDocTemplate(pdf_path, pagesize=A4,
                            leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=22 * mm, bottomMargin=18 * mm,
                            title=title, author="SPECTRUM Live")
    flow = parse(md, S)
    doc.build(flow,
              onFirstPage=lambda c, d: header_footer(c, d, title),
              onLaterPages=lambda c, d: header_footer(c, d, title))
    print("OK ->", pdf_path)


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2], sys.argv[3])
