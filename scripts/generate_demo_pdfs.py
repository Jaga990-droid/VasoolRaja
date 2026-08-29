"""Regenerate the binary PDF fixtures used by the ten-case product demo."""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image, ImageDraw
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "demo_data" / "source" / "RecoverOS_Dataset" / "cases"


def selectable_pdf(source: Path, target: Path) -> None:
    text = source.read_text(encoding="utf-8").replace("₹", "INR ")
    canvas = Canvas(str(target), pagesize=A4, invariant=1)
    cursor = canvas.beginText(45, A4[1] - 50)
    cursor.setFont("Helvetica", 10)
    cursor.setLeading(13)
    for line in text.splitlines():
        cursor.textLine(line)
    canvas.drawText(cursor)
    canvas.save()


def scanned_pdf(source: Path, target: Path) -> None:
    text = source.read_text(encoding="utf-8").replace("₹", "INR ")
    image = Image.new("RGB", (1654, 2339), (239, 239, 235))
    draw = ImageDraw.Draw(image)
    draw.multiline_text((110, 130), text, fill=(92, 92, 88), spacing=12)
    image = image.rotate(2.5, expand=False, fillcolor=(239, 239, 235))
    buffer = io.BytesIO()
    image.save(buffer, format="PDF", resolution=180.0)
    target.write_bytes(buffer.getvalue())


def main() -> None:
    selectable_pdf(CASES / "REC-2002" / "invoice.pdf.txt", CASES / "REC-2002" / "invoice.pdf")
    selectable_pdf(CASES / "REC-2005" / "invoice.pdf.txt", CASES / "REC-2005" / "invoice.pdf")
    scanned_pdf(CASES / "REC-2009" / "delivery_proof.pdf.txt", CASES / "REC-2009" / "supporting_scan.pdf")


if __name__ == "__main__":
    main()
