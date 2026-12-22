import pytest

from ragservice.chunking import PageText, chunk_id, chunk_pages, split
from ragservice.text import sentences, stem, tokens, truncate


def test_stem_unifies_word_forms():
    assert stem("energize") == stem("energizing") == stem("energization")
    assert stem("breakers") == stem("breaker")
    assert stem("13.8") == "13.8"


def test_tokens_keep_decimal_ratings_and_drop_stopwords():
    assert tokens("What is the rating at 13.8 kV?") == ["rat", "13.8", "kv"]


def test_sentences_split_on_boundaries():
    assert sentences("Step 1: Open it. Step 2: Lock it. WARNING: Test first.") == [
        "Step 1: Open it.",
        "Step 2: Lock it.",
        "WARNING: Test first.",
    ]


def test_truncate():
    assert truncate("short") == "short"
    out = truncate("word " * 100, 30)
    assert out.endswith("...") and len(out) <= 33


def test_split_respects_size_and_overlap():
    text = ". ".join(f"Sentence number {i} about transformer fuses" for i in range(80))
    pieces = split(text, size=300, overlap=50)
    assert len(pieces) > 5
    assert all(len(p) <= 300 for p in pieces)
    assert pieces[0][-20:] in text and pieces[1][:10] in pieces[0]  # overlap carried over


def test_split_edge_cases():
    assert split("") == []
    assert split("tiny") == []
    assert split("a short paragraph that fits in one chunk") == ["a short paragraph that fits in one chunk"]
    with pytest.raises(ValueError):
        split("x" * 100, size=50, overlap=50)


def test_chunk_ids_are_deterministic_and_unique():
    pages = [PageText("a.pdf", 1, "alpha " * 400), PageText("a.pdf", 2, "beta " * 400)]
    first, second = chunk_pages(pages), chunk_pages(pages)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)
    assert chunk_id("a.pdf", 1, 0) != chunk_id("a.pdf", 1, 1)
