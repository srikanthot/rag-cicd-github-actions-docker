"""Interfaces the RAG service depends on. Both providers implement them."""

from __future__ import annotations

from typing import Protocol

from ragservice.schemas import Chunk, Turn


class Retriever(Protocol):
    def search(self, query: str, top_k: int) -> list[Chunk]: ...

    def ready(self) -> tuple[bool, str]: ...


class Generator(Protocol):
    name: str

    def rewrite(self, question: str, history: list[Turn]) -> str: ...

    def answer(self, question: str, chunks: list[Chunk], history: list[Turn]) -> str: ...


class Linker(Protocol):
    def url(self, chunk: Chunk) -> str | None: ...


class NoLinks:
    def url(self, chunk: Chunk) -> str | None:
        return None
