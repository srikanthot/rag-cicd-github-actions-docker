import pytest

from ragservice.providers.local import ExtractiveGenerator, LocalIndex, doc_title
from ragservice.schemas import Chunk, Turn


def test_doc_title():
    assert doc_title("CE-GN-002_Standby_Generator.pdf") == "CE GN 002 Standby Generator"


def test_empty_corpus_rejected():
    with pytest.raises(ValueError):
        LocalIndex([])


def test_scores_are_between_zero_and_one(index):
    for c in index.search("transformer fuse size 13.8 kV", 5):
        assert 0.0 <= c.score <= 1.0


def test_rating_in_question_ranks_matching_chunk_first(index):
    top = index.search("backup current-limiting fuse rating on 13.8 kV units", 3)[0]
    assert "13.8" in top.content and "125 A" in top.content


def test_section_heading_beats_passing_mention(index):
    assert index.search("How do I energize the transformer?", 3)[0].section.endswith("Energization procedure")


def test_synonyms_count_toward_coverage():
    chunks = [Chunk(chunk_id="1", source_file="a.pdf", content="Ground resistance must not exceed 5 ohms.")]
    plain = LocalIndex(chunks).search("maximum ground resistance", 1)[0].score
    with_syn = LocalIndex(chunks, {"maximum": ["exceed"]}).search("maximum ground resistance", 1)[0].score
    assert with_syn > plain and with_syn == 1.0


def test_unknown_words_return_nothing(index):
    assert index.search("capital of France", 4) == []
    assert index.search("the and of", 4) == []


def test_ready(index):
    ok, detail = index.ready()
    assert ok and "chunks" in detail


def test_extractive_answer_cites_and_keeps_warning(index):
    gen = ExtractiveGenerator(index)
    chunks = index.search("How do I rack a breaker out?", 4)
    text = gen.answer("How do I rack a breaker out?", chunks, [])
    assert text.startswith("WARNING") and "[1]" in text


def test_extractive_answer_empty_when_nothing_matches(index):
    gen = ExtractiveGenerator(index)
    assert gen.answer("zebra", index.search("fuse", 2), []) == ""
    assert gen.answer("fuse", [], []) == ""


def test_follow_up_rewrite_uses_previous_question(index):
    gen = ExtractiveGenerator(index)
    history = [
        Turn(role="user", content="What backup fuse rating is used on 13.8 kV units?"),
        Turn(role="assistant", content="125 A [1]"),
    ]
    assert gen.rewrite("what about 26.4 kV?", history).startswith("What backup fuse")
    assert gen.rewrite("What is the generator kW rating?", history) == "What is the generator kW rating?"
    assert gen.rewrite("and that one?", []) == "and that one?"
