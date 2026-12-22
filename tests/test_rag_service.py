from ragservice.gating import REFUSAL
from ragservice.rag import RAGService, cited_refs
from ragservice.schemas import ChatRequest, Chunk, Turn


def test_cited_refs():
    assert cited_refs("a [2] b [1] c [2] d [9]", 3) == [1, 2]
    assert cited_refs("no markers", 3) == [1]
    assert cited_refs("no markers", 0) == []


def test_answers_with_value_and_citation(service):
    r = service.answer(ChatRequest(question="What Bay-O-Net fuse link is used for a 750 kVA transformer at 13.8 kV?"))
    assert r.grounded and "65 A" in r.answer
    assert r.citations and r.citations[0].source_file.startswith("CE-DT-100")
    assert r.citations[0].page == 5 and r.provider == "local"


def test_refuses_unknown_rating(service):
    r = service.answer(ChatRequest(question="What Bay-O-Net fuse link is used for a 2500 kVA transformer?"))
    assert not r.grounded and r.answer == REFUSAL and r.citations == []


def test_follow_up_uses_history(service):
    history = [
        Turn(role="user", content="What backup current-limiting fuse rating is used on 13.8 kV units?"),
        Turn(role="assistant", content="125 A [1]"),
    ]
    r = service.answer(ChatRequest(question="what about 26.4 kV units?", history=history))
    assert r.grounded and "80 A" in r.answer


class _Retriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, top_k):
        return self.chunks[:top_k]

    def ready(self):
        return True, "stub"


class _Generator:
    name = "stub"

    def __init__(self, text):
        self.text = text

    def rewrite(self, question, history):
        return question

    def answer(self, question, chunks, history):
        return self.text


class _BrokenLinker:
    def url(self, chunk):
        raise RuntimeError("no storage")


def _chunks():
    return [
        Chunk(chunk_id=str(i), source_file=f"m{i}.pdf", page=i, content=f"fuse value {i}", score=0.9)
        for i in range(1, 4)
    ]


def test_only_cited_sources_are_returned(settings):
    svc = RAGService(settings, _Retriever(_chunks()), _Generator("It is value 3 [3]."))
    r = svc.answer(ChatRequest(question="fuse value"))
    assert [c.ref for c in r.citations] == [3] and r.citations[0].source_file == "m3.pdf"


def test_empty_generation_becomes_refusal(settings):
    svc = RAGService(settings, _Retriever(_chunks()), _Generator("   "))
    r = svc.answer(ChatRequest(question="fuse value"))
    assert not r.grounded and "no answer" in r.reason


def test_link_failure_does_not_break_answer(settings):
    svc = RAGService(settings, _Retriever(_chunks()), _Generator("value [1]"), _BrokenLinker())
    r = svc.answer(ChatRequest(question="fuse value"))
    assert r.grounded and r.citations[0].url is None
