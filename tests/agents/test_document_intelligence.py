from pathlib import Path
from shutil import which

import pytest
from PIL import Image, ImageDraw, ImageFont
from evaluation.image_helpers import load_test_font
from document_processing.parser import parse_document

from agents.document_intelligence import DocumentIntelligenceAgent
from schemas.document_intelligence import DocumentKind


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RECOVEROS_TEXT = PROJECT_ROOT / "demo_data" / "source" / "RecoverOS_Dataset" / "cases"
RECOVEROS_PDF = PROJECT_ROOT / "demo_data" / "source" / "RecoverOS_Structured_Case_Dataset" / "cases"
RAW_DATA = PROJECT_ROOT / "demo_data" / "source" / "data"


def fields_by_name(finding):
    return {field.name: field.value for field in finding.fields}


def test_extracts_text_invoice_with_verbatim_page_citations():
    source = RECOVEROS_TEXT / "REC-2001" / "invoice.pdf.txt"
    finding = DocumentIntelligenceAgent().analyze("REC-2001", source, "invoice-2001")
    fields = fields_by_name(finding)

    assert finding.document_type == DocumentKind.INVOICE
    assert fields["invoice_number"] == "INV-20011"
    assert fields["seller"] == "ABC Components Pvt Ltd"
    assert fields["total_amount"] == "₹11,80,000"
    assert not finding.missing_fields
    raw = source.read_text(encoding="utf-8")
    assert all(citation.page == 1 and citation.extracted_text in raw for citation in finding.evidence)


@pytest.mark.skipif(not (RECOVEROS_PDF / "REC-1001" / "invoice.pdf").is_file(), reason="Optional structured corpus is not installed")
def test_extracts_selectable_pdf_via_the_fallback_when_pymupdf_is_unavailable():
    source = RECOVEROS_PDF / "REC-1001" / "invoice.pdf"
    finding = DocumentIntelligenceAgent().analyze("REC-1001", source, "invoice-1001")
    fields = fields_by_name(finding)

    assert finding.extraction_status == "completed"
    assert finding.document_type == DocumentKind.INVOICE
    assert finding.extraction_method.value == "pdf_text"
    assert fields["invoice_number"] == "INV-2026-7300"
    assert fields["total_amount"] == "INR 92,630"
    assert "invoice_date" in finding.missing_fields


@pytest.mark.skipif(not (RAW_DATA / "case_001" / "invoice.json").is_file(), reason="Optional data corpus is not installed")
def test_extracts_invoice_json_without_inventing_missing_fields():
    source = RAW_DATA / "case_001" / "invoice.json"
    finding = DocumentIntelligenceAgent().analyze("case_001", source, "invoice-json")
    fields = fields_by_name(finding)

    assert finding.document_type == DocumentKind.INVOICE
    assert fields["invoice_number"] == "INV-2026-001"
    assert fields["buyer"] == "Apex Technologies Pvt Ltd"
    assert fields["total_amount"] == "150000.0"
    assert "po_number" not in fields


def test_official_rotated_scan_pdf_exercises_the_ocr_path():
    source = RECOVEROS_TEXT / "REC-2009" / "supporting_scan.pdf"
    parsed = parse_document(source)

    assert source.read_bytes().startswith(b"%PDF-")
    assert parsed.method == "ocr"
    assert parsed.ocr_attempted is True


def test_classifies_and_extracts_email_headers():
    source = RECOVEROS_TEXT / "REC-2001" / "communications" / "email_01.txt"
    finding = DocumentIntelligenceAgent().analyze("REC-2001", source, "email-2001")
    fields = fields_by_name(finding)

    assert finding.document_type == DocumentKind.COMMUNICATION
    assert fields["sender"] == "accounts@xyzmanufacturing.com"
    assert fields["recipient"] == "receivables@abccomponents.com"
    assert fields["subject"] == "RE: Invoice INV-20011"


@pytest.mark.skipif(
    not (which("tesseract") or Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").is_file()),
    reason="Tesseract is not installed",
)
def test_extracts_text_from_a_scanned_image_with_ocr(tmp_path: Path):
    source = tmp_path / "invoice-scan.png"
    image = Image.new("RGB", (1200, 320), "white")
    font = load_test_font(42)
    ImageDraw.Draw(image).text(
        (30, 30),
        "Invoice Number: OCR-123\nSeller: OCR Seller\nBuyer: OCR Buyer\nTotal Amount: INR 500",
        fill="black",
        font=font,
        spacing=14,
    )
    image.save(source)

    finding = DocumentIntelligenceAgent().analyze("ocr-case", source, "ocr-invoice")
    fields = fields_by_name(finding)

    assert finding.extraction_status == "completed"
    assert finding.extraction_method.value == "ocr"
    assert fields["invoice_number"] == "OCR-123"
    assert fields["total_amount"] == "INR 500"


@pytest.mark.skipif(
    not (which("tesseract") or Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").is_file()),
    reason="Tesseract is not installed",
)
def test_extracts_text_from_an_image_only_pdf_with_ocr(tmp_path: Path):
    source = tmp_path / "invoice-scan.pdf"
    image = Image.new("RGB", (1200, 320), "white")
    font = load_test_font(42)
    ImageDraw.Draw(image).text(
        (30, 30),
        "Invoice Number: PDF-OCR-7\nSeller: Scan Seller\nBuyer: Scan Buyer\nTotal Amount: INR 700",
        fill="black",
        font=font,
        spacing=14,
    )
    image.save(source, "PDF", resolution=200.0)

    finding = DocumentIntelligenceAgent().analyze("ocr-pdf-case", source, "ocr-pdf")
    fields = fields_by_name(finding)

    assert finding.extraction_status == "completed"
    assert finding.extraction_method.value == "ocr"
    assert fields["invoice_number"] == "PDF-OCR-7"
    assert fields["total_amount"] == "INR 700"


@pytest.mark.skipif(
    not (which("tesseract") or Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").is_file()),
    reason="Tesseract is not installed",
)
def test_ocr_tries_rotated_orientations_without_inventing_values(tmp_path: Path):
    source = tmp_path / "rotated-invoice.png"
    image = Image.new("RGB", (1200, 320), "white")
    font = load_test_font(42)
    ImageDraw.Draw(image).text(
        (30, 30),
        "Invoice Number: ROT-9\nSeller: Rotate Seller\nBuyer: Rotate Buyer\nTotal Amount: INR 900",
        fill="black",
        font=font,
        spacing=14,
    )
    image.rotate(90, expand=True).save(source)

    finding = DocumentIntelligenceAgent().analyze("rotated-case", source, "rotated")
    fields = fields_by_name(finding)

    assert finding.extraction_status == "completed"
    assert fields["invoice_number"] == "ROT-9"
    assert fields["total_amount"] == "INR 900"


@pytest.mark.skipif(
    not (which("tesseract") or Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe").is_file()),
    reason="Tesseract is not installed",
)
def test_ocr_reads_a_low_contrast_rotated_image_pdf(tmp_path: Path):
    source = tmp_path / "rotated-low-contrast.pdf"
    image = Image.new("RGB", (1200, 420), (238, 238, 234))
    font = load_test_font(42)
    ImageDraw.Draw(image).text(
        (45, 55),
        "Invoice Number: PDF-ROT-11\nSeller: Rotate Seller\nBuyer: Rotate Buyer\nTotal Amount: INR 1100",
        fill=(88, 88, 84),
        font=font,
        spacing=14,
    )
    image.rotate(2.5, expand=False, fillcolor=(238, 238, 234)).save(source, "PDF", resolution=200.0)

    finding = DocumentIntelligenceAgent().analyze("rotated-pdf-case", source, "rotated-pdf")
    fields = fields_by_name(finding)

    assert finding.extraction_method.value == "ocr"
    assert fields["invoice_number"] == "PDF-ROT-11"
    assert fields["total_amount"] == "INR 1100"


def test_retains_a_contradictory_customer_statement_as_verbatim_evidence():
    source = RECOVEROS_TEXT / "REC-2002" / "communications" / "email_01.txt"
    finding = DocumentIntelligenceAgent().analyze("REC-2002", source, "email-2002")

    claims = [field.value for field in finding.fields if field.name == "customer_claim"]
    assert claims
    assert any("price revision" in claim.casefold() for claim in claims)
    assert all(citation.extracted_text in source.read_text(encoding="utf-8") for citation in finding.evidence)
