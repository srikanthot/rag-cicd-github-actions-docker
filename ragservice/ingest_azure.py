"""Build the Azure AI Search index from a folder of PDFs.

    python -m ragservice.ingest_azure --pdf-dir ./manuals [--recreate]

Reads text page by page with PyMuPDF, chunks it, embeds the chunks with Azure
OpenAI and uploads them in batches. Chunk ids are deterministic, so re-running
updates documents in place instead of duplicating them.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ragservice.chunking import PageText, TextChunk, chunk_pages
from ragservice.config import Settings, get_settings

EMBED_DIMENSIONS = 1536
BATCH = 64


def read_pdf(path: Path) -> list[PageText]:
    import pymupdf

    with pymupdf.open(path) as doc:
        return [PageText(path.name, i + 1, page.get_text()) for i, page in enumerate(doc)]


def index_definition(name: str, semantic_config: str | None) -> Any:
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        SearchableField,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SemanticConfiguration,
        SemanticField,
        SemanticPrioritizedFields,
        SemanticSearch,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    fields = [
        SimpleField(name="chunk_id", type=SearchFieldDataType.String, key=True),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SimpleField(name="source_file", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SimpleField(name="page", type=SearchFieldDataType.Int32, filterable=True),
        SearchableField(name="section", type=SearchFieldDataType.String),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBED_DIMENSIONS,
            vector_search_profile_name="hnsw-profile",
        ),
    ]
    vector = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw")],
        profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw")],
    )
    semantic = None
    if semantic_config:
        semantic = SemanticSearch(
            configurations=[
                SemanticConfiguration(
                    name=semantic_config,
                    prioritized_fields=SemanticPrioritizedFields(
                        title_field=SemanticField(field_name="section"),
                        content_fields=[SemanticField(field_name="content")],
                    ),
                )
            ]
        )
    return SearchIndex(name=name, fields=fields, vector_search=vector, semantic_search=semantic)


def to_documents(chunks: list[TextChunk], vectors: list[list[float]]) -> list[dict]:
    if len(chunks) != len(vectors):
        raise ValueError("one vector per chunk is required")
    return [
        {
            "chunk_id": c.chunk_id,
            "content": c.content,
            "source_file": c.source_file,
            "page": c.page,
            "section": "",
            "content_vector": v,
        }
        for c, v in zip(chunks, vectors, strict=True)
    ]


def run(settings: Settings, pdf_dir: Path, recreate: bool) -> int:
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient

    from ragservice.providers.azure import AzureOpenAIClient

    cred = AzureKeyCredential(settings.azure_search_api_key)
    admin = SearchIndexClient(settings.azure_search_endpoint, cred)
    if recreate:
        admin.delete_index(settings.azure_search_index_name)
    admin.create_or_update_index(
        index_definition(settings.azure_search_index_name, settings.azure_search_semantic_config)
    )
    search = SearchClient(settings.azure_search_endpoint, settings.azure_search_index_name, cred)
    llm = AzureOpenAIClient(settings)

    pages = [p for pdf in sorted(pdf_dir.glob("*.pdf")) for p in read_pdf(pdf)]
    chunks = chunk_pages(pages)
    uploaded = 0
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i : i + BATCH]
        docs = to_documents(batch, llm.embed([c.content for c in batch]))
        results = search.merge_or_upload_documents(docs)
        uploaded += sum(1 for r in results if r.succeeded)
    print(f"{len(pages)} pages, {len(chunks)} chunks, {uploaded} uploaded")
    return 0 if uploaded == len(chunks) else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--recreate", action="store_true", help="drop and rebuild the index")
    args = parser.parse_args()
    settings = get_settings()
    if settings.rag_provider != "azure":
        parser.error("set RAG_PROVIDER=azure and the Azure settings first")
    return run(settings, args.pdf_dir, args.recreate)


if __name__ == "__main__":
    raise SystemExit(main())
