"""PDF loading with per-page text, document_id (SHA-256 prefix), and error handling."""

import hashlib
from pathlib import Path
from pypdf import PdfReader

from core.exceptions import PDFExtractionError
from core.logging import get_logger

logger = get_logger(__name__)


def compute_document_id(pdf_path: str) -> str:
    """Return the first 8 hex characters of the file's SHA-256 hash."""
    sha256 = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            sha256.update(block)
    return sha256.hexdigest()[:8]


def extract_pages_from_pdf(
    pdf_path: str,
    filename: str | None = None,
) -> list[dict[str, object]]:
    """Extract non-empty pages from a PDF file with document_id, filename, and 1-based page number.

    Raises:
        PDFExtractionError: If the file cannot be read, is corrupt, or is encrypted.
    """
    resolved_name = filename or Path(pdf_path).name
    pages: list[dict[str, object]] = []

    try:
        document_id = compute_document_id(pdf_path)
        reader = PdfReader(pdf_path)

        if reader.is_encrypted:
            decrypt_result = reader.decrypt("")
            if decrypt_result == 0:
                raise PDFExtractionError(
                    f"PDF '{resolved_name}' is password-protected and cannot be read."
                )

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            stripped = raw_text.strip()
            if not stripped:
                logger.warning(
                    "Skipping empty or whitespace-only page %d in '%s' (%s).",
                    page_num,
                    resolved_name,
                    document_id,
                )
                continue
            pages.append(
                {
                    "document_id": document_id,
                    "filename": resolved_name,
                    "page": page_num,
                    "text": stripped,
                }
            )
    except PDFExtractionError:
        raise
    except Exception as exc:
        logger.error("Failed to extract text from '%s': %s", resolved_name, exc)
        raise PDFExtractionError(
            f"Could not read PDF '{resolved_name}'. The file may be corrupted or invalid."
        ) from exc

    logger.info(
        "Extracted %d non-empty page(s) from '%s' (doc_id=%s).",
        len(pages),
        resolved_name,
        document_id,
    )
    return pages


def extract_text_from_pdf(pdf_path: str) -> str | None:
    """Legacy helper returning concatenated text from all non-empty pages."""
    try:
        pages = extract_pages_from_pdf(pdf_path)
        return "\n".join(str(p["text"]) for p in pages)
    except PDFExtractionError as exc:
        logger.error("Error reading PDF '%s': %s", pdf_path, exc)
        return None
