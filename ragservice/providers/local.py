"""Offline provider: BM25 retrieval over a JSONL corpus and an extractive answerer.

It needs no network access, so the same container image can be smoke-tested and
evaluated in CI before any cloud deployment.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from ragservice.gating import numbers_in
from ragservice.schemas import Chunk, Turn
from ragservice.text import sentences, stem, tokens

_DIGIT = re.compile(r"\d")
_LEAD_IN = re.compile(r"\s*(what|how)\s+about\b|\s*and\b", re.I)
_RATING = re.compile(r"\d+(?:\.\d+)?\s*(?:kva|kv|kw|a|v|hz)?\b", re.I)
_FOLLOW_UP = re.compile(r"\b(it|its|that|this|those|these|they|them|one|same)\b", re.I)


def doc_title(source_file: str) -> str:
    """'CE-GN-002_Standby_Generator.pdf' -> 'CE GN 002 Standby Generator' (indexed with each chunk)."""
    return re.sub(r"[_\-]+", " ", Path(source_file).stem)


class LocalIndex:
    """BM25 ranking. The score returned with each chunk is the IDF-weighted share of
    query terms the chunk contains (0-1), which the grounding gate can threshold."""

    def __init__(
        self, chunks: list[Chunk], synonyms: dict[str, list[str]] | None = None, k1: float = 1.4, b: float = 0.75
    ) -> None:
        if not chunks:
            raise ValueError("corpus is empty")
        self.chunks = chunks
        self.k1, self.b = k1, b
        # section titles are counted twice: a heading match is a strong signal
        self._docs = [
            Counter(tokens(f"{doc_title(c.source_file)} {c.section} {c.section} {c.content}")) for c in chunks
        ]
        self._numbers = [numbers_in(c.content) for c in chunks]
        self.synonyms = {
            stem(k): {t for v in vs for t in tokens(v)} for k, vs in (synonyms or {}).items() if not k.startswith("_")
        }
        self._lens = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lens) / len(self._lens)
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._unknown_idf = math.log(1 + (n + 0.5) / 0.5)

    @classmethod
    def from_jsonl(cls, path: Path, synonyms_path: Path | None = None) -> LocalIndex:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        synonyms_path = synonyms_path or Path(path).with_name("synonyms.json")
        synonyms = json.loads(synonyms_path.read_text(encoding="utf-8")) if synonyms_path.exists() else {}
        return cls([Chunk(**row) for row in rows], synonyms)

    def _present(self, term: str, i: int) -> bool:
        doc = self._docs[i]
        return term in doc or any(s in doc for s in self.synonyms.get(term, ()))

    def _bm25(self, q: list[str], i: int) -> float:
        doc, length = self._docs[i], self._lens[i]
        score = 0.0
        for t in q:
            f = doc.get(t, 0) or max((doc.get(s, 0) for s in self.synonyms.get(t, ())), default=0)
            if f:
                denom = f + self.k1 * (1 - self.b + self.b * length / self._avg)
                idf = self.idf.get(t) or max((self.idf.get(s, 0.0) for s in self.synonyms.get(t, ())), default=0.0)
                score += idf * f * (self.k1 + 1) / denom
        return score

    def coverage(self, q: list[str], i: int) -> float:
        weights = {t: self.idf.get(t, self._unknown_idf) for t in set(q)}
        total = sum(weights.values())
        if not total:
            return 0.0
        return sum(w for t, w in weights.items() if self._present(t, i)) / total

    def search(self, query: str, top_k: int) -> list[Chunk]:
        q = tokens(query)
        if not q:
            return []
        wanted = numbers_in(query)

        def number_match(i: int) -> float:
            # a chunk that lacks the rating or size the question names ranks lower
            return len(wanted & self._numbers[i]) / len(wanted) if wanted else 1.0

        scored = [(self._bm25(q, i) * (0.5 + 0.5 * number_match(i)), i) for i in range(len(self.chunks))]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [self.chunks[i].model_copy(update={"score": round(self.coverage(q, i), 4)}) for _, i in scored[:top_k]]

    def ready(self) -> tuple[bool, str]:
        return True, f"{len(self.chunks)} chunks loaded"


class ExtractiveGenerator:
    """Answers with the sentences from the evidence that best match the question,
    each followed by its source number. Deterministic, so evaluation runs are repeatable."""

    name = "extractive"

    def __init__(self, index: LocalIndex, max_sentences: int = 4) -> None:
        self.index = index
        self.max_sentences = max_sentences

    def rewrite(self, question: str, history: list[Turn]) -> str:
        """Prefix a follow-up ("what about 26.4 kV?") with the previous question. When the
        follow-up names its own ratings, the previous question's ratings are dropped."""
        previous = [t.content for t in history if t.role == "user"]
        follow_up = _FOLLOW_UP.search(question) or _LEAD_IN.match(question) or len(tokens(question)) <= 2
        if not previous or not follow_up:
            return question
        context = previous[-1]
        if numbers_in(question):
            context = _RATING.sub("", context)
        return " ".join(f"{context} {question}".split())

    def _weight(self, term: str) -> float:
        return self.index.idf.get(term, 0.0)

    def _score(self, q: set[str], sentence: str) -> float:
        score = sum(self._weight(t) for t in q & set(tokens(sentence)))
        if score and sentence.upper().startswith(("WARNING", "CAUTION", "DANGER")):
            score += 0.5  # keep safety callouts with the step they belong to
        return score

    def answer(self, question: str, chunks: list[Chunk], history: list[Turn]) -> str:
        """Sentences from the best chunk that match the question (plus a following sentence
        that carries the number a matched sentence leads into), then any sentence from the
        next two chunks that matches at least as well as the best one."""
        if not chunks:
            return ""
        q = set(tokens(question))
        first = sentences(chunks[0].content)
        scores = [self._score(q, s) for s in first]
        best = max(scores, default=0.0)
        if best <= 0:
            return ""
        picked: list[tuple[int, str]] = []
        for i, (sentence, score) in enumerate(zip(first, scores, strict=True)):
            follows_match = i > 0 and scores[i - 1] > 0 and not _DIGIT.search(first[i - 1])
            if score >= 0.3 * best or (follows_match and _DIGIT.search(sentence)):
                picked.append((1, sentence))
        for ref, chunk in enumerate(chunks[1:3], start=2):
            picked += [(ref, s) for s in sentences(chunk.content) if self._score(q, s) >= best]
        return " ".join(f"{s} [{ref}]" for ref, s in picked[: self.max_sentences])
