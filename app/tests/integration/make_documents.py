"""Writes the sample documents the Docling integration tests convert (tests/fixtures/documents).

    pip install reportlab python-docx python-pptx openpyxl pillow
    python tests/integration/make_documents.py

The files are committed, so the tests need none of these libraries; run this only to change them.
Every document carries a distinctive word the tests look for in Docling's Markdown.
"""

from __future__ import annotations

import io
from pathlib import Path

from docx import Document
from openpyxl import Workbook
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

OUT = Path(__file__).resolve().parent.parent / "fixtures" / "documents"


def text_picture(lines: list[str], size: tuple[int, int], font_size: int) -> Image.Image:
    """Black text on white: what a scanner would see."""
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=font_size)
    y = font_size
    for line in lines:
        draw.text((font_size, y), line, fill="black", font=font)
        y += int(font_size * 1.7)
    return image


def chart_picture() -> Image.Image:
    image = Image.new("RGB", (480, 270), "white")
    draw = ImageDraw.Draw(image)
    for i, height in enumerate((80, 150, 110, 210)):
        x = 40 + i * 105
        draw.rectangle([x, 250 - height, x + 70, 250], fill=(52, 101, 164))
    draw.line([20, 250, 460, 250], fill="black", width=3)
    return image


def png_bytes(image: Image.Image) -> io.BytesIO:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def text_pdf(path: Path) -> None:
    styles = getSampleStyleSheet()
    story: list[object] = []
    for number, (title, body) in enumerate(
        [
            ("Quarterly Operations Report", "The pelican cluster stayed healthy all quarter."),
            ("Capacity Planning", "Worker nodes will need more memory before the summer."),
            ("Next Steps", "Review the backup schedule and rotate the access keys."),
        ],
        start=1,
    ):
        story.append(Paragraph(title, styles["Heading1"]))
        story.append(Paragraph(body, styles["BodyText"]))
        story.append(Spacer(1, 12))
        story.append(
            Paragraph(
                f"Section {number} continues with ordinary prose so that the layout model sees a "
                "real paragraph rather than a single line of text on an empty page.",
                styles["BodyText"],
            )
        )
        if number < 3:
            story.append(PageBreak())
    SimpleDocTemplate(str(path), pagesize=A4, invariant=1).build(story)


def scanned_pdf(path: Path) -> None:
    """One page that is only a picture of text: no text layer, so only OCR can read it."""
    page = text_picture(
        [
            "SCANNED INVOICE",
            "Supplier: Walrus Trading Company",
            "Amount due: 4200 EUR",
            "Please pay within thirty days.",
        ],
        (1240, 900),
        48,
    )
    width, height = A4
    pdf = canvas.Canvas(str(path), pagesize=A4, invariant=1)
    pdf.drawImage(
        ImageReader(png_bytes(page)), 0, height - width * 900 / 1240, width, width * 900 / 1240
    )
    pdf.showPage()
    pdf.save()


def tables_pdf(path: Path) -> None:
    """Merged header cells, a row label spanning two rows, and a second table."""
    styles = getSampleStyleSheet()
    grid = TableStyle(
        [
            ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
            ("BACKGROUND", (0, 0), (-1, 1), colors.lightgrey),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]
    )
    revenue = Table(
        [
            ["Region", "Product", "Revenue", ""],
            ["", "", "2025", "2026"],
            ["Europe", "Narwhal", "120", "150"],
            ["", "Otter", "90", "95"],
            ["Asia", "Narwhal", "200", "260"],
            ["", "Otter", "60", "80"],
        ],
        colWidths=[110, 110, 80, 80],
    )
    revenue.setStyle(grid)
    revenue.setStyle(
        TableStyle(
            [
                ("SPAN", (2, 0), (3, 0)),
                ("SPAN", (0, 0), (0, 1)),
                ("SPAN", (1, 0), (1, 1)),
                ("SPAN", (0, 2), (0, 3)),
                ("SPAN", (0, 4), (0, 5)),
            ]
        )
    )
    headcount = Table(
        [["Team", "Engineers", "On call"], ["Platform", "6", "2"], ["Search", "4", "1"]],
        colWidths=[150, 90, 90],
    )
    headcount.setStyle(grid)
    SimpleDocTemplate(str(path), pagesize=A4, invariant=1).build(
        [
            Paragraph("Revenue by region", styles["Heading1"]),
            Spacer(1, 8),
            revenue,
            Spacer(1, 30),
            Paragraph("Headcount", styles["Heading1"]),
            Spacer(1, 8),
            headcount,
        ]
    )


def docx_report(path: Path) -> None:
    document = Document()
    document.add_heading("Platform Handbook", level=0)
    document.add_heading("Deployments", level=1)
    document.add_paragraph("Every deployment goes through the flamingo pipeline.")
    document.add_heading("Environments", level=2)
    table = document.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    for cell, value in zip(table.rows[0].cells, ("Environment", "Cluster", "Owner"), strict=True):
        cell.text = value
    for row in (("Staging", "mk3", "QA"), ("Production", "mk4", "Platform")):
        for cell, value in zip(table.add_row().cells, row, strict=True):
            cell.text = value
    document.add_heading("Usage", level=1)
    document.add_paragraph("Requests per quarter:")
    document.add_picture(png_bytes(chart_picture()), width=Inches(4))
    document.save(str(path))


def pptx_slides(path: Path) -> None:
    deck = Presentation()
    title = deck.slides.add_slide(deck.slide_layouts[0])
    title.shapes.title.text = "Roadmap Review"
    title.placeholders[1].text = "Prepared by the ibis team"

    bullets = deck.slides.add_slide(deck.slide_layouts[1])
    bullets.shapes.title.text = "Goals"
    body = bullets.placeholders[1].text_frame
    body.text = "Ship the extraction playground"
    for line in ("Measure conversion quality", "Index only what was reviewed"):
        body.add_paragraph().text = line

    numbers = deck.slides.add_slide(deck.slide_layouts[5])
    numbers.shapes.title.text = "Numbers"
    table = numbers.shapes.add_table(3, 2, Inches(1), Inches(2), Inches(8), Inches(2)).table
    for r, row in enumerate((("Metric", "Value"), ("Documents", "419"), ("Chunks", "2800"))):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    # python-pptx's template names its own author here.
    deck.core_properties.author = deck.core_properties.last_modified_by = "moks-rag tests"
    deck.save(str(path))


def xlsx_sheets(path: Path) -> None:
    book = Workbook()
    servers = book.active
    servers.title = "Servers"
    for row in (("Name", "CPU", "Memory GiB"), ("manatee-1", 4, 8), ("manatee-2", 4, 16)):
        servers.append(row)
    costs = book.create_sheet("Costs")
    for row in (("Month", "EUR"), ("January", 81), ("February", 84)):
        costs.append(row)
    book.save(str(path))


HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Runbook</title></head>
<body>
<h1>Restart Runbook</h1>
<p>Use the capybara checklist before restarting anything.</p>
<h2>Steps</h2>
<ol><li>Drain the node.</li><li>Restart the service.</li></ol>
<table><tr><th>Service</th><th>Port</th></tr><tr><td>rag-api</td><td>8000</td></tr></table>
</body></html>
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    text_pdf(OUT / "text.pdf")
    scanned_pdf(OUT / "scanned.pdf")
    tables_pdf(OUT / "complex-tables.pdf")
    docx_report(OUT / "headings-and-tables.docx")
    pptx_slides(OUT / "slides.pptx")
    xlsx_sheets(OUT / "spreadsheet.xlsx")
    (OUT / "page.html").write_text(HTML, encoding="utf-8")
    sign = text_picture(["PANGOLIN SIGN", "Server room 12"], (900, 300), 64)
    sign.save(OUT / "sign.png", format="PNG")
    sign.save(OUT / "sign.jpg", format="JPEG", quality=90)
    for path in sorted(OUT.iterdir()):
        print(f"{path.name}: {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
