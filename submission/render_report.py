"""Render the project's Markdown report as a paginated printable PDF."""
import argparse
from io import BytesIO
from pathlib import Path
import re
from xml.sax.saxutils import escape, quoteattr

from PIL import Image as Raster
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
INK = "#172e38"
TEAL = "#126765"


def rich(text):
    text = escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`([^`]+)`", r'<font name="VeraItalic" size="9.3">\1</font>', text)
    def link(match):
        destination = match[2]
        if not destination.startswith(("https://", "http://")):
            destination = "../" + destination
        return f'<link href={quoteattr(destination)} color="{TEAL}">{match[1]}</link>'
    return re.sub(r"\[([^]]+)\]\(([^)]+)\)", link, text)


def display_math(tex, width):
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import math_to_image
    stream = BytesIO()
    dpi = 300
    math_to_image(f"${tex}$", stream, prop=FontProperties(size=12), dpi=dpi, format="png", color=INK)
    stream.seek(0)
    figure = Image(stream)
    scale = min(72 / dpi, width / figure.imageWidth)
    figure.drawWidth, figure.drawHeight = figure.imageWidth * scale, figure.imageHeight * scale
    figure.hAlign = "LEFT"
    return figure


def main(out=ROOT / "outputs/moe-sdf-report.pdf"):
    out.parent.mkdir(parents=True, exist_ok=True)
    fonts = Path(reportlab.__file__).parent / "fonts"
    for family, file in [("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf"), ("VeraItalic", "VeraIt.ttf")]:
        pdfmetrics.registerFont(TTFont(family, fonts / file))
    pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="VeraBold", italic="VeraItalic")
    doc = SimpleDocTemplate(str(out), pagesize=letter, leftMargin=46, rightMargin=46,
                            topMargin=55, bottomMargin=45, title="Mixture-of-Experts Signed Distance Fields",
                            author="MoE SDF project")
    body = ParagraphStyle("body", fontName="Vera", fontSize=9.7, leading=13.4, textColor=INK, spaceAfter=8)
    title = ParagraphStyle("title", parent=body, fontName="VeraBold", fontSize=21, leading=24, spaceAfter=14)
    heading = ParagraphStyle("section", parent=title, fontSize=17, leading=20, spaceAfter=10)
    caption = ParagraphStyle("caption", parent=body, fontSize=9, leading=12, textColor="#40585b")
    table_head = ParagraphStyle("table heading", parent=body, fontName="VeraBold", fontSize=8.2,
                                leading=10.2, textColor=colors.white, spaceAfter=0)
    table_cell = ParagraphStyle("cell", parent=body, fontSize=9.4, leading=12, spaceAfter=0)
    story, table_rows = [], []
    content_width = doc.width - 12

    def flush_table():
        if not table_rows:
            return
        first = table_rows[0][0]
        fractions = ([.31,.18,.17,.19,.15] if first in {"Model", "Thingi10K model"} else
                     [.35,.22,.23,.20] if first.startswith("Gate") else
                     [.25,.2,.18,.18,.19] if first == "Thingi10K file" else
                     [.22,.19,.19,.20,.20] if first in {"ShapeNet object", "Replication object", "Third cohort"} else
                     [.29,.17,.17,.20,.17] if first == "Deployed field" else [.16,.26,.28,.30])
        data = [[Paragraph(rich(cell), table_head if i == 0 else table_cell) for cell in row]
                for i, row in enumerate(table_rows)]
        table = Table(data, colWidths=[content_width * f for f in fractions], hAlign="LEFT", repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(TEAL)),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#f1f5f4"),colors.white]),
            ("LINEBELOW",(0,-1),(-1,-1),.6,colors.HexColor("#95aaa9")),
            ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("TOPPADDING",(0,0),(-1,-1),4),
            ("BOTTOMPADDING",(0,0),(-1,-1),4)]))
        story.extend([table, Spacer(1,11)])
        table_rows.clear()

    sections = 0
    for line in (ROOT / "SUBMISSION_REPORT.md").read_text().splitlines():
        if line.startswith("|"):
            row = [v.strip() for v in line.strip("|").split("|")]
            if not all(re.fullmatch(r"[-:]+", value) for value in row):
                table_rows.append(row)
            continue
        flush_table()
        if not line:
            continue
        if line.startswith("# "):
            story.append(Paragraph(rich(line[2:]), title))
        elif line.startswith("## "):
            if sections:
                story.append(PageBreak())
            story.append(Paragraph(rich(line[3:]), heading))
            sections += 1
        elif line.startswith("!["):
            path = ROOT / re.search(r"\]\(([^)]+)\)", line)[1]
            with Raster.open(path) as figure:
                height_limit = 206 if sections == 2 else 236
                scale = min(content_width/figure.width, height_limit/figure.height)
                width, height = figure.width*scale, figure.height*scale
            story.extend([Image(str(path), width=width, height=height), Spacer(1,5)])
        elif line.startswith("$$") and line.endswith("$$"):
            story.extend([display_math(line[2:-2].strip(), content_width), Spacer(1,8)])
        else:
            story.append(Paragraph(rich(line), caption if line.startswith("**Figure") else body))
    flush_table()

    def page(canvas, document):
        canvas.setStrokeColor(colors.HexColor("#a8bcb9"))
        canvas.line(46, 751, 566, 751)
        canvas.setFillColor(colors.HexColor(TEAL))
        canvas.setFont("VeraBold", 8.5)
        canvas.drawString(46, 761, "DATA MINING  /  PROJECT 2")
        canvas.setFont("Vera", 8.2)
        canvas.drawRightString(566, 761, "Mixture-of-experts signed distance fields")
        canvas.drawRightString(566, 27, str(document.page))
    doc.build(story, onFirstPage=page, onLaterPages=page)
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/moe-sdf-report.pdf")
    main(parser.parse_args().out)
