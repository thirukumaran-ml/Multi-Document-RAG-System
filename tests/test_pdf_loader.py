"""Tests for ingestion.pdf_loader on generated, empty, and corrupt PDFs."""

import pytest
from pypdf import PdfWriter

from core.exceptions import PDFExtractionError
from ingestion.pdf_loader import extract_pages_from_pdf


def _build_minimal_pdf_with_text(text: str) -> bytes:
    """Create a minimal single-page PDF containing the given ASCII text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
        + stream
        + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(pdf)


def test_extract_pages_from_generated_pdf(tmp_path):
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(_build_minimal_pdf_with_text("Hello pytest PDF"))

    pages = extract_pages_from_pdf(str(pdf_file), filename="sample.pdf")
    assert len(pages) == 1
    assert pages[0]["filename"] == "sample.pdf"
    assert pages[0]["page"] == 1
    assert len(str(pages[0]["document_id"])) == 8
    assert "Hello pytest PDF" in str(pages[0]["text"])


def test_extract_pages_from_empty_pdf(tmp_path):
    empty_pdf = tmp_path / "empty.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with open(empty_pdf, "wb") as f:
        writer.write(f)

    pages = extract_pages_from_pdf(str(empty_pdf))
    assert pages == []


def test_extract_pages_from_corrupt_pdf_raises(tmp_path):
    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf")

    with pytest.raises(PDFExtractionError):
        extract_pages_from_pdf(str(corrupt_pdf))
