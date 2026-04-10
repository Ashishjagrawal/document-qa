"""
document_processor.py

Responsible for ingesting PDF files: extracting text page-by-page and
splitting it into overlapping fixed-size chunks suitable for embedding.

Design note: a simple character-level splitter is used intentionally.
It is predictable, has no tokeniser dependency, and is more than adequate
for retrieval at this scale.
"""

from dataclasses import dataclass
from typing import IO

import pypdf


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_CHUNK_SIZE = 500    # characters per chunk
_CHUNK_OVERLAP = 100  # characters shared between adjacent chunks


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Chunk:
    """A single piece of document text with full provenance metadata."""

    text: str
    source: str       # original filename (e.g. "annual_report.pdf")
    page: int         # 1-based page number within the source document
    chunk_index: int  # sequential index within the source document


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def process_pdfs(uploaded_files: list[IO[bytes]]) -> list[Chunk]:
    """
    Parse one or more PDF file-like objects and return a flat list of
    text chunks with source/page metadata.

    Args:
        uploaded_files: Streamlit UploadedFile objects (or any file-like
                        objects with a `.name` attribute and bytes content).

    Returns:
        A flat list of Chunk objects ready for embedding and indexing.
    """
    all_chunks: list[Chunk] = []

    for uploaded_file in uploaded_files:
        reader = pypdf.PdfReader(uploaded_file)
        chunk_index = 0

        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            page_text = raw_text.strip()

            # Skip blank pages or image-only pages with no extractable text.
            if not page_text:
                continue

            for chunk_text in _split_text(page_text):
                all_chunks.append(
                    Chunk(
                        text=chunk_text,
                        source=uploaded_file.name,
                        page=page_num,
                        chunk_index=chunk_index,
                    )
                )
                chunk_index += 1

    return all_chunks


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _split_text(text: str) -> list[str]:
    """
    Split *text* into overlapping chunks of _CHUNK_SIZE characters,
    advancing by (_CHUNK_SIZE - _CHUNK_OVERLAP) characters each step.

    Returns only non-empty chunks; trailing whitespace is stripped.
    """
    chunks: list[str] = []
    start = 0
    step = _CHUNK_SIZE - _CHUNK_OVERLAP

    while start < len(text):
        chunk = text[start : start + _CHUNK_SIZE].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks
