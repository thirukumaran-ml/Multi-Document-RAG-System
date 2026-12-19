"""PDF loading with per-page text and metadata extraction."""

import logging
from pathlib import Path
from pypdf import PdfReader

logger = logging.getLogger(__name__)


def extract_pages_from_pdf(
    pdf_path: str,
    filename: str | None = None,
) -> list[dict[str, object]]:
    """Extract non-empty pages from a PDF file with filename and 1-based page number.

    Args:
        pdf_path: Filesystem path to the PDF file.
        filename: Optional original filename to record instead of the path's basename.

    Returns:
        List of dicts with keys ``filename``, ``page`` (int >= 1), and ``text``.
    """
    resolved_name = filename or Path(pdf_path).name
    pages: list[dict[str, object]] = []

    reader = PdfReader(pdf_path)
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        stripped = raw_text.strip()
        if not stripped:
            logger.warning(
                "Skipping empty or whitespace-only page %d in '%s'.",
                page_num,
                resolved_name,
            )
            continue
        pages.append(
            {
                "filename": resolved_name,
                "page": page_num,
                "text": stripped,
            }
        )

    return pages


def extract_text_from_pdf(pdf_path: str) -> str | None:
    """Legacy helper returning concatenated text from all non-empty pages."""
    try:
        pages = extract_pages_from_pdf(pdf_path)
        return "\n".join(str(p["text"]) for p in pages)
    except Exception as exc:
        logger.error("Error reading PDF '%s': %s", pdf_path, exc)
        return None
