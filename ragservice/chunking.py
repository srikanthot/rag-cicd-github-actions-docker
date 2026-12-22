"""Split page text into overlapping chunks on paragraph or sentence boundaries."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class PageText:
    source_file: str
    page: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    source_file: str
    page: int
    content: str


def chunk_id(source_file: str, page: int, index: int) -> str:
    return hashlib.sha1(f"{source_file}|{page}|{index}".encode()).hexdigest()[:16]


def split(text: str, size: int = 1000, overlap: int = 150, min_size: int = 40) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text] if len(text) >= min_size else []
    out: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            window = text[start:end]
            for sep in ("\n\n", "\n", ". ", " "):
                cut = window.rfind(sep)
                if cut > size // 2:
                    end = start + cut + len(sep)
                    break
        piece = text[start:end].strip()
        if len(piece) >= min_size:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def chunk_pages(pages: list[PageText], size: int = 1000, overlap: int = 150) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for page in pages:
        for i, piece in enumerate(split(page.text, size, overlap)):
            chunks.append(TextChunk(chunk_id(page.source_file, page.page, i), page.source_file, page.page, piece))
    return chunks
