"""Azure provider: Azure AI Search (hybrid keyword + vector, optional semantic
ranker) for retrieval and Azure OpenAI for answers. SDKs are imported lazily so
the local provider runs without them."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Any

from ragservice.config import Settings
from ragservice.schemas import Chunk, Turn

# Reciprocal Rank Fusion gives at most 1/(60+1) per ranked list; a hybrid query
# fuses two lists (keyword and vector).
RRF_MAX = 2 / 61
SELECT = ["chunk_id", "content", "source_file", "page", "section"]

SYSTEM_PROMPT = """You answer questions about equipment manuals using ONLY the numbered sources below.
Rules:
- Cite every fact with its source number in square brackets, e.g. [2].
- Copy ratings, sizes, torques and limits exactly as written. Never convert or estimate them.
- Keep any WARNING or CAUTION that applies to a step you describe.
- If the sources do not answer the question, reply exactly: NOT_IN_SOURCES
- Do not tell the user whether they are allowed to do something; say what the manual specifies.

Sources:
{sources}"""

REWRITE_PROMPT = """Rewrite the last question so it can be understood without the conversation.
Replace words like "it" or "that one" with what they refer to. Output only the question.

Conversation:
{history}

Last question: {question}"""


def normalise(result: dict[str, Any]) -> float:
    """Map a search score to 0-1 so one threshold works with or without the semantic ranker."""
    reranker = result.get("@search.reranker_score")
    if reranker is not None:
        return max(0.0, min(1.0, float(reranker) / 4.0))
    return max(0.0, min(1.0, float(result.get("@search.score", 0.0)) / RRF_MAX))


def to_chunk(result: dict[str, Any]) -> Chunk:
    return Chunk(
        chunk_id=str(result["chunk_id"]),
        source_file=result["source_file"],
        page=result.get("page"),
        section=result.get("section") or "",
        content=result["content"],
        score=round(normalise(result), 4),
    )


def format_sources(chunks: list[Chunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        where = f"{c.source_file}, page {c.page}" if c.page else c.source_file
        blocks.append(f"[{i}] {where} - {c.section}\n{c.content}")
    return "\n\n".join(blocks)


class AzureOpenAIClient:
    def __init__(self, settings: Settings) -> None:
        from openai import AzureOpenAI

        self.client = AzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
            timeout=60,
            max_retries=2,
        )
        self.chat_model = settings.azure_openai_chat_deployment
        self.embed_model = settings.azure_openai_embedding_deployment

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.client.embeddings.create(model=self.embed_model, input=texts)
        return [d.embedding for d in resp.data]

    def chat(self, messages: list[dict[str, str]], max_tokens: int = 700) -> str:
        resp = self.client.chat.completions.create(
            model=self.chat_model, messages=messages, temperature=0, max_tokens=max_tokens
        )
        return (resp.choices[0].message.content or "").strip()


class AzureSearchRetriever:
    def __init__(self, settings: Settings, llm: AzureOpenAIClient, search_client: Any = None) -> None:
        if search_client is None:
            from azure.core.credentials import AzureKeyCredential
            from azure.search.documents import SearchClient

            search_client = SearchClient(
                endpoint=settings.azure_search_endpoint,
                index_name=settings.azure_search_index_name,
                credential=AzureKeyCredential(settings.azure_search_api_key),
            )
        self.client = search_client
        self.llm = llm
        self.semantic_config = settings.azure_search_semantic_config

    def search(self, query: str, top_k: int) -> list[Chunk]:
        from azure.search.documents.models import VectorizedQuery

        vector = VectorizedQuery(vector=self.llm.embed([query])[0], k_nearest_neighbors=50, fields="content_vector")
        kwargs: dict[str, Any] = {"search_text": query, "vector_queries": [vector], "top": top_k, "select": SELECT}
        if self.semantic_config:
            kwargs.update(query_type="semantic", semantic_configuration_name=self.semantic_config)
        return [to_chunk(r) for r in self.client.search(**kwargs)]

    def ready(self) -> tuple[bool, str]:
        try:
            count = self.client.get_document_count()
        except Exception as exc:  # readiness must report, not raise
            return False, f"search unreachable: {type(exc).__name__}"
        return (count > 0), f"{count} documents in index"


class AzureOpenAIGenerator:
    name = "azure-openai"

    def __init__(self, llm: AzureOpenAIClient) -> None:
        self.llm = llm

    def rewrite(self, question: str, history: list[Turn]) -> str:
        if not history:
            return question
        convo = "\n".join(f"{t.role}: {t.content}" for t in history[-6:])
        try:
            rewritten = self.llm.chat(
                [{"role": "user", "content": REWRITE_PROMPT.format(history=convo, question=question)}], 120
            )
        except Exception:
            return question
        return rewritten or question

    def answer(self, question: str, chunks: list[Chunk], history: list[Turn]) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT.format(sources=format_sources(chunks))}]
        messages += [{"role": t.role, "content": t.content} for t in history[-6:]]
        messages.append({"role": "user", "content": question})
        text = self.llm.chat(messages)
        return "" if re.fullmatch(r"\W*NOT_IN_SOURCES\W*", text) else text


class BlobLinker:
    """Short-lived read-only link to the cited PDF, opened at the cited page."""

    def __init__(self, settings: Settings) -> None:
        parts = dict(p.split("=", 1) for p in (settings.azure_storage_connection_string or "").split(";") if "=" in p)
        self.account = parts.get("AccountName")
        self.key = parts.get("AccountKey")
        self.container = settings.azure_storage_container_name
        self.minutes = settings.sas_expiry_minutes

    def url(self, chunk: Chunk) -> str | None:
        if not (self.account and self.key):
            return None
        from azure.storage.blob import BlobSasPermissions, generate_blob_sas

        token = generate_blob_sas(
            account_name=self.account,
            container_name=self.container,
            blob_name=chunk.source_file,
            account_key=self.key,
            permission=BlobSasPermissions(read=True),
            expiry=datetime.now(UTC) + timedelta(minutes=self.minutes),
            content_disposition="inline",
            content_type="application/pdf",
        )
        page = f"#page={chunk.page}" if chunk.page else ""
        return f"https://{self.account}.blob.core.windows.net/{self.container}/{chunk.source_file}?{token}{page}"
