"""The question-answering pipeline: rewrite -> retrieve -> gate -> generate -> cite."""

from __future__ import annotations

import logging
import re
import time

from ragservice import gating
from ragservice.config import Settings
from ragservice.providers.base import Generator, Linker, NoLinks, Retriever
from ragservice.schemas import ChatRequest, ChatResponse, Chunk, Citation
from ragservice.text import truncate

log = logging.getLogger(__name__)
_REF = re.compile(r"\[(\d+)\]")


def cited_refs(answer: str, n_chunks: int) -> list[int]:
    refs = sorted({int(m) for m in _REF.findall(answer) if 1 <= int(m) <= n_chunks})
    return refs or ([1] if n_chunks else [])


class RAGService:
    def __init__(self, settings: Settings, retriever: Retriever, generator: Generator, linker: Linker | None = None):
        self.settings = settings
        self.retriever = retriever
        self.generator = generator
        self.linker = linker or NoLinks()

    def _citations(self, answer: str, chunks: list[Chunk]) -> list[Citation]:
        out = []
        for ref in cited_refs(answer, len(chunks)):
            c = chunks[ref - 1]
            try:
                url = self.linker.url(c)
            except Exception:
                log.warning("could not build a link", extra={"fields": {"source": c.source_file}})
                url = None
            out.append(
                Citation(
                    ref=ref,
                    source_file=c.source_file,
                    page=c.page,
                    section=c.section,
                    url=url,
                    snippet=truncate(c.content),
                )
            )
        return out

    def answer(self, req: ChatRequest) -> ChatResponse:
        started = time.perf_counter()
        provider = self.settings.rag_provider
        top_k = req.top_k or self.settings.top_k

        def done(**kw) -> ChatResponse:
            kw.setdefault("provider", provider)
            kw["latency_ms"] = int((time.perf_counter() - started) * 1000)
            return ChatResponse(**kw)

        query = self.generator.rewrite(req.question, req.history) if req.history else req.question
        chunks = self.retriever.search(query, top_k)
        gate = gating.check(query, chunks, self.settings.score_threshold, self.settings.strict_grounding)
        log.info(
            "retrieval",
            extra={"fields": {"retrieved": len(chunks), "top_score": gate.top_score, "gate": gate.reason}},
        )
        if not gate.passed:
            return done(
                answer=gating.REFUSAL,
                grounded=False,
                reason=gate.reason,
                top_score=gate.top_score,
                retrieved=len(chunks),
            )

        text = self.generator.answer(query, chunks, req.history)
        if not text.strip():
            return done(
                answer=gating.REFUSAL,
                grounded=False,
                reason="generator found no answer in the evidence",
                top_score=gate.top_score,
                retrieved=len(chunks),
            )
        return done(
            answer=text,
            citations=self._citations(text, chunks),
            grounded=True,
            reason=gate.reason,
            top_score=gate.top_score,
            retrieved=len(chunks),
        )


def build(settings: Settings) -> RAGService:
    """Wire the providers named by the settings."""
    if settings.rag_provider == "local":
        from ragservice.providers.local import ExtractiveGenerator, LocalIndex

        index = LocalIndex.from_jsonl(settings.corpus_path)
        return RAGService(settings, index, ExtractiveGenerator(index))

    from ragservice.providers.azure import AzureOpenAIClient, AzureOpenAIGenerator, AzureSearchRetriever, BlobLinker

    llm = AzureOpenAIClient(settings)
    return RAGService(settings, AzureSearchRetriever(settings, llm), AzureOpenAIGenerator(llm), BlobLinker(settings))
