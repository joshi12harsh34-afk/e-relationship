"""Document chunking using Semantica's recursive splitter."""
from __future__ import annotations

import re

from semantica.split import split_recursive

MARKDOWN_SEPARATORS = ["\n## ", "\n### ", "\n#### ", "\n\n", "\n", " "]

_PAGE_MARKER_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.IGNORECASE)
_HEADER_TABLE_RE = re.compile(
    r"<!--\s*page\s+(?!1\b)\d+\s*-->\s*<table>(?:(?!</table).)*?Page\s*</td>\s*<td>\s*\d+\s*</td>\s*<td>\s*of\s*</td>\s*<td>\s*\d+\s*</td>(?:(?!</table).)*?</table>",
    re.IGNORECASE | re.DOTALL,
)


def strip_repeated_page_headers(text: str) -> str:
    """Remove repeated PDF title-block tables on pages 2+ while preserving page 1 metadata."""
    if not text:
        return ""
    cleaned = _HEADER_TABLE_RE.sub("", text)
    cleaned = _PAGE_MARKER_RE.sub("", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def chunk_document(
    text: str,
    *,
    chunk_size: int = 12000,
    chunk_overlap: int = 400,
) -> list[str]:
    """Split a Markdown document into chunks using Semantica's split_recursive."""
    cleaned = strip_repeated_page_headers(text or "")
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks = split_recursive(
        cleaned,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=MARKDOWN_SEPARATORS,
    )
    return [getattr(c, "text", str(c)) for c in chunks if getattr(c, "text", str(c)).strip()]
