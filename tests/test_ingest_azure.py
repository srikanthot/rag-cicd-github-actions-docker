import pytest

pytest.importorskip("azure.search.documents")

from ragservice.chunking import TextChunk  # noqa: E402
from ragservice.ingest_azure import EMBED_DIMENSIONS, index_definition, read_pdf, to_documents  # noqa: E402


def test_index_definition_matches_retriever_fields():
    index = index_definition("manuals", "sem")
    names = {f.name for f in index.fields}
    assert {"chunk_id", "content", "source_file", "page", "section", "content_vector"} <= names
    vector = next(f for f in index.fields if f.name == "content_vector")
    assert vector.vector_search_dimensions == EMBED_DIMENSIONS
    assert index.semantic_search.configurations[0].name == "sem"
    assert index_definition("manuals", None).semantic_search is None


def test_to_documents():
    chunks = [TextChunk("id1", "m.pdf", 2, "text")]
    [doc] = to_documents(chunks, [[0.0] * 3])
    assert doc["chunk_id"] == "id1" and doc["page"] == 2 and doc["content_vector"] == [0.0] * 3
    with pytest.raises(ValueError):
        to_documents(chunks, [])


def test_read_pdf(tmp_path):
    pymupdf = pytest.importorskip("pymupdf")
    path = tmp_path / "manual.pdf"
    doc = pymupdf.open()
    for text in ("Page one fuse table", "Page two torque values"):
        doc.new_page().insert_text((72, 72), text)
    doc.save(path)
    pages = read_pdf(path)
    assert [p.page for p in pages] == [1, 2] and "torque" in pages[1].text
