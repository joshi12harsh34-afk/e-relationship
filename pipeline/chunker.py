"""Document chunking using Semantica's recursive splitter."""
from __future__ import annotations

import re

from semantica.split import split_recursive

MARKDOWN_SEPARATORS = ["\n## ", "\n### ", "\n#### ", "\n</table>\n", "\n\n", "\n", " "]

_PAGE_MARKER_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.IGNORECASE)
_HEADER_TABLE_RE = re.compile(
    r"<!--\s*page\s+(?!1\b)\d+\s*-->\s*<table>(?:(?!</table).)*?Page\s*</td>\s*<td>\s*\d+\s*</td>\s*<td>\s*of\s*</td>\s*<td>\s*\d+\s*</td>(?:(?!</table).)*?</table>",
    re.IGNORECASE | re.DOTALL,
)
_TOC_LINE_RE = re.compile(r"^\s*\d+(?:\.\d+)*\s+.+?\.{3,}\s*\d+\s*$", re.MULTILINE)


def strip_repeated_page_headers(text: str) -> str:
    """Remove repeated PDF title-block tables on pages 2+ while preserving page 1 metadata."""
    if not text:
        return ""
    cleaned = _HEADER_TABLE_RE.sub("", text)
    cleaned = _PAGE_MARKER_RE.sub("", cleaned)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def strip_toc_entries(text: str) -> str:
    """Remove generic dot-leader Table of Contents lines (e.g., '1 General....3')."""
    if not text:
        return ""
    cleaned = _TOC_LINE_RE.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def chunk_document(
    text: str,
    *,
    chunk_size: int = 12000,
    chunk_overlap: int = 400,
) -> list[str]:
    """Split a Markdown document into chunks using Semantica's split_recursive."""
    cleaned = strip_toc_entries(strip_repeated_page_headers(text or ""))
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
