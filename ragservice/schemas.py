"""Request and response models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    source_file: str
    page: int | None = None
    section: str = ""
    content: str
    score: float = Field(default=0.0, description="Relevance in 0-1, comparable across providers")


class Citation(BaseModel):
    ref: int
    source_file: str
    page: int | None = None
    section: str = ""
    url: str | None = None
    snippet: str


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)
    history: list[Turn] = Field(default_factory=list, max_length=20)


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    grounded: bool
    reason: str = ""
    top_score: float | None = None
    retrieved: int = 0
    provider: str
    latency_ms: int = 0


class Health(BaseModel):
    status: str
    version: str
    git_sha: str
    config: dict
