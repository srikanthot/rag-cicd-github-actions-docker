from ragservice import gating
from ragservice.schemas import Chunk


def chunk(content: str, score: float) -> Chunk:
    return Chunk(chunk_id="c", source_file="m.pdf", content=content, score=score)


def test_no_chunks_refuses():
    result = gating.check("anything", [], 0.5)
    assert not result.passed and result.top_score is None


def test_threshold_uses_top_ranked_chunk():
    chunks = [chunk("fuse 40 A", 0.45), chunk("fuse 40 A", 0.9)]
    assert not gating.check("fuse size", chunks, 0.5).passed
    assert gating.check("fuse size", list(reversed(chunks)), 0.5).passed


def test_numbers_must_be_in_the_top_chunk():
    chunks = [chunk("PPE category 2 requires 8 cal/cm2", 0.9), chunk("Step 3: open the breaker", 0.8)]
    result = gating.check("What PPE for category 3?", chunks, 0.5)
    assert not result.passed and "3" in result.reason
    assert gating.check("What PPE for category 2?", chunks, 0.5).passed


def test_strict_off_skips_checks():
    assert gating.check("rating 999", [chunk("nothing", 0.1)], 0.5, strict=False).passed
