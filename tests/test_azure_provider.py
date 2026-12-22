"""Azure provider logic, tested with stand-in clients (no network)."""

import pytest

pytest.importorskip("azure.search.documents")

from ragservice.providers import azure  # noqa: E402
from ragservice.schemas import Chunk, Turn  # noqa: E402
from tests.test_config import azure_settings  # noqa: E402


def test_normalise_prefers_reranker_score():
    assert azure.normalise({"@search.reranker_score": 3.0, "@search.score": 0.01}) == 0.75
    assert azure.normalise({"@search.reranker_score": 9.0}) == 1.0


def test_normalise_rrf_scale():
    assert azure.normalise({"@search.score": azure.RRF_MAX}) == pytest.approx(1.0)
    assert azure.normalise({"@search.score": azure.RRF_MAX / 2}) == pytest.approx(0.5)
    assert azure.normalise({}) == 0.0


def test_to_chunk_and_sources():
    c = azure.to_chunk(
        {
            "chunk_id": 7,
            "content": "65 A link",
            "source_file": "m.pdf",
            "page": 5,
            "section": None,
            "@search.score": azure.RRF_MAX,
        }
    )
    assert c.chunk_id == "7" and c.section == "" and c.score == 1.0
    text = azure.format_sources([c])
    assert text.startswith("[1] m.pdf, page 5") and "65 A link" in text


class FakeLLM:
    def __init__(self, reply="The link is 65 A [1]."):
        self.reply = reply
        self.calls = []

    def embed(self, texts):
        return [[0.1, 0.2] for _ in texts]

    def chat(self, messages, max_tokens=700):
        self.calls.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class FakeSearch:
    def __init__(self, results=None, count=3, fail=False):
        self.results = results or []
        self.count = count
        self.fail = fail
        self.kwargs = None

    def search(self, **kwargs):
        self.kwargs = kwargs
        return self.results

    def get_document_count(self):
        if self.fail:
            raise ConnectionError("down")
        return self.count


def test_retriever_builds_hybrid_semantic_query():
    row = {"chunk_id": "1", "content": "x", "source_file": "m.pdf", "page": 1, "@search.reranker_score": 2.0}
    search = FakeSearch([row])
    r = azure.AzureSearchRetriever(azure_settings(azure_search_semantic_config="sem"), FakeLLM(), search)
    [chunk] = r.search("fuse", 4)
    assert chunk.score == 0.5
    assert search.kwargs["query_type"] == "semantic" and search.kwargs["top"] == 4
    assert search.kwargs["vector_queries"][0].fields == "content_vector"


def test_retriever_without_semantic_ranker():
    search = FakeSearch()
    azure.AzureSearchRetriever(azure_settings(), FakeLLM(), search).search("fuse", 2)
    assert "query_type" not in search.kwargs


def test_retriever_readiness():
    s = azure_settings()
    assert azure.AzureSearchRetriever(s, FakeLLM(), FakeSearch(count=3)).ready()[0]
    assert not azure.AzureSearchRetriever(s, FakeLLM(), FakeSearch(count=0)).ready()[0]
    ok, detail = azure.AzureSearchRetriever(s, FakeLLM(), FakeSearch(fail=True)).ready()
    assert not ok and "ConnectionError" in detail


def test_generator_answer_and_not_in_sources():
    chunks = [Chunk(chunk_id="1", source_file="m.pdf", content="65 A", score=0.9)]
    llm = FakeLLM()
    gen = azure.AzureOpenAIGenerator(llm)
    history = [Turn(role="user", content="hi"), Turn(role="assistant", content="hello")]
    assert gen.answer("fuse?", chunks, history) == "The link is 65 A [1]."
    assert [m["role"] for m in llm.calls[0]] == ["system", "user", "assistant", "user"]
    assert "[1] m.pdf" in llm.calls[0][0]["content"]
    assert azure.AzureOpenAIGenerator(FakeLLM("NOT_IN_SOURCES.")).answer("q", chunks, []) == ""


def test_generator_rewrite():
    history = [Turn(role="user", content="13.8 kV fuse?")]
    assert azure.AzureOpenAIGenerator(FakeLLM("26.4 kV fuse?")).rewrite("and 26.4?", history) == "26.4 kV fuse?"
    assert azure.AzureOpenAIGenerator(FakeLLM(RuntimeError("x"))).rewrite("and 26.4?", history) == "and 26.4?"
    assert azure.AzureOpenAIGenerator(FakeLLM("")).rewrite("q", []) == "q"


def test_blob_links():
    chunk = Chunk(chunk_id="1", source_file="m.pdf", page=5, content="x")
    assert azure.BlobLinker(azure_settings()).url(chunk) is None
    conn = "DefaultEndpointsProtocol=https;AccountName=acct;AccountKey=a2V5;EndpointSuffix=core.windows.net"
    url = azure.BlobLinker(azure_settings(azure_storage_connection_string=conn)).url(chunk)
    assert url.startswith("https://acct.blob.core.windows.net/manuals/m.pdf?") and url.endswith("#page=5")
    assert "sig=" in url
