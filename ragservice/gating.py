"""Decide whether the retrieved evidence is good enough to answer from."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ragservice.schemas import Chunk

REFUSAL = (
    "I couldn't find this in the manuals I have, so I won't guess. "
    "Try rephrasing with the equipment model or rating, or check the source manual."
)

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


@dataclass(frozen=True)
class GateResult:
    passed: bool
    reason: str
    top_score: float | None


def numbers_in(text: str) -> set[str]:
    return set(_NUMBER.findall(text))


def check(question: str, chunks: list[Chunk], threshold: float, strict: bool = True) -> GateResult:
    """Pass only when the top-ranked chunk (the one the answer is built from) clears the
    threshold and, in strict mode, contains every number in the question (a rating,
    a model number).

    The numbers are checked against one chunk, not the evidence joined together:
    "PPE category 3" must not pass because some other chunk mentions "Step 3"."""
    if not chunks:
        return GateResult(False, "no documents retrieved", None)
    top = chunks[0].score
    if not strict:
        return GateResult(True, "strict grounding off", top)
    if top < threshold:
        return GateResult(False, f"top relevance {top:.2f} below threshold {threshold:.2f}", top)
    missing = numbers_in(question) - numbers_in(chunks[0].content)
    if missing:
        return GateResult(False, f"numbers not in evidence: {', '.join(sorted(missing))}", top)
    return GateResult(True, "evidence passed", top)
