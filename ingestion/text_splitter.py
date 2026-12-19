"""Metadata-aware text splitting into validated Chunk objects."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.config import get_settings
from core.schemas import Chunk


def split_pages(
    pages: list[dict[str, object]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Split extracted PDF pages into Chunk objects preserving document_id, filename, page, and stable IDs."""
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size if chunk_size is not None else settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
        length_function=len,
    )

    chunks: list[Chunk] = []
    for page_entry in pages:
        document_id = str(page_entry.get("document_id", ""))
        filename = str(page_entry["filename"])
        page_num = int(page_entry["page"])
        text = str(page_entry["text"])

        raw_splits = splitter.split_text(text)
        chunk_idx = 0
        for piece in raw_splits:
            cleaned = piece.strip()
            if not cleaned:
                continue
            chunk_id = Chunk.make_id(
                filename=filename,
                page=page_num,
                index=chunk_idx,
                document_id=document_id,
            )
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    filename=filename,
                    page=page_num,
                    text=cleaned,
                )
            )
            chunk_idx += 1

    return chunks


def split_text(
    text: str,
    filename: str = "document.pdf",
    page: int = 1,
    document_id: str = "",
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    """Split a raw text string into Chunk objects."""
    if not text or not text.strip():
        return []
    return split_pages(
        [{"document_id": document_id, "filename": filename, "page": page, "text": text}],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
