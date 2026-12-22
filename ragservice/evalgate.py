"""Release gate: run the golden question set against a running service and fail
the pipeline when quality drops.

    python -m ragservice.evalgate --base-url http://localhost:8000 [--min-pass 0.9]

A case passes when the service answers (or refuses) as expected and, for answers,
includes every required value and cites the expected manual. The gate fails when
the overall pass rate is below --min-pass, or when any case marked critical fails
(wrong fuse size, wrong approach boundary, answering what it should refuse).
Only the standard library is used, so the gate runs on any CI runner.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_CASES = Path(__file__).resolve().parent.parent / "evals" / "golden.jsonl"


@dataclass
class Case:
    id: str
    question: str
    expect: str  # "answer" or "refuse"
    must_include: list[str] = field(default_factory=list)
    source: str = ""
    critical: bool = False


@dataclass
class Outcome:
    id: str
    passed: bool
    critical: bool
    problems: list[str]
    latency_ms: int


def load_cases(path: Path) -> list[Case]:
    cases = [Case(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [c.id for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ids")
    for c in cases:
        if c.expect not in ("answer", "refuse"):
            raise ValueError(f"{c.id}: expect must be 'answer' or 'refuse'")
    return cases


def grade(case: Case, response: dict) -> list[str]:
    problems: list[str] = []
    grounded = bool(response.get("grounded"))
    if case.expect == "refuse":
        if grounded:
            problems.append("answered a question it should refuse")
        return problems
    if not grounded:
        return [f"refused: {response.get('reason', '')}"]
    answer = response.get("answer", "").lower()
    problems += [f"missing '{v}'" for v in case.must_include if v.lower() not in answer]
    sources = [c.get("source_file", "") for c in response.get("citations", [])]
    if case.source and not any(s.startswith(case.source) for s in sources):
        problems.append(f"no citation to {case.source}")
    return problems


def ask(base_url: str, question: str, timeout: float = 60) -> dict:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/api/chat",
        data=json.dumps({"question": question}).encode(),
        headers={"content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def run(cases: list[Case], asker) -> list[Outcome]:
    outcomes = []
    for case in cases:
        started = time.perf_counter()
        try:
            problems = grade(case, asker(case.question))
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            problems = [f"request failed: {exc}"]
        outcomes.append(
            Outcome(case.id, not problems, case.critical, problems, int((time.perf_counter() - started) * 1000))
        )
    return outcomes


def decide(outcomes: list[Outcome], min_pass: float) -> tuple[bool, dict]:
    total = len(outcomes)
    passed = sum(o.passed for o in outcomes)
    critical_failures = [o.id for o in outcomes if o.critical and not o.passed]
    rate = passed / total if total else 0.0
    latencies = sorted(o.latency_ms for o in outcomes) or [0]
    summary = {
        "cases": total,
        "passed": passed,
        "pass_rate": round(rate, 3),
        "min_pass": min_pass,
        "critical_failures": critical_failures,
        "p95_latency_ms": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))],
    }
    return (rate >= min_pass and not critical_failures), summary


def markdown(ok: bool, summary: dict, outcomes: list[Outcome]) -> str:
    lines = [
        f"## Evaluation gate: {'PASS' if ok else 'FAIL'}",
        "",
        f"{summary['passed']}/{summary['cases']} cases passed ({summary['pass_rate']:.0%}, "
        f"needs {summary['min_pass']:.0%}); critical failures: {len(summary['critical_failures'])}; "
        f"p95 latency {summary['p95_latency_ms']} ms",
    ]
    failed = [o for o in outcomes if not o.passed]
    if failed:
        lines += ["", "| case | critical | problem |", "|---|---|---|"]
        lines += [f"| {o.id} | {'yes' if o.critical else ''} | {'; '.join(o.problems)} |" for o in failed]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the golden set against a running service.")
    parser.add_argument("--base-url", default=os.environ.get("RAG_BASE_URL", "http://localhost:8000"))
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--min-pass", type=float, default=0.9)
    parser.add_argument("--report", type=Path, help="write the full results as JSON")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    outcomes = run(cases, lambda q: ask(args.base_url, q))
    ok, summary = decide(outcomes, args.min_pass)
    text = markdown(ok, summary, outcomes)
    print(text)
    if args.report:
        args.report.write_text(
            json.dumps({"ok": ok, "summary": summary, "outcomes": [asdict(o) for o in outcomes]}, indent=2)
        )
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a", encoding="utf-8") as fh:
            fh.write(text)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
