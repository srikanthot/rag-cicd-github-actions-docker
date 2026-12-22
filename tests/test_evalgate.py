import json

import pytest

from ragservice import evalgate
from ragservice.evalgate import Case, Outcome, decide, grade, load_cases


def test_shipped_case_files_are_valid():
    golden = load_cases(evalgate.DEFAULT_CASES)
    holdout = load_cases(evalgate.DEFAULT_CASES.with_name("holdout.jsonl"))
    assert len(golden) >= 20 and len(holdout) >= 10
    assert not {c.id for c in golden} & {c.id for c in holdout}
    assert any(c.expect == "refuse" for c in golden)


def test_load_rejects_bad_files(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps({"id": "a", "question": "q", "expect": "maybe"}) + "\n")
    with pytest.raises(ValueError):
        load_cases(p)
    p.write_text((json.dumps({"id": "a", "question": "q", "expect": "answer"}) + "\n") * 2)
    with pytest.raises(ValueError):
        load_cases(p)


def test_grade_answer_case():
    case = Case("c", "q", "answer", ["65 A"], "CE-DT-100")
    good = {"grounded": True, "answer": "Use a 65 A link [1]", "citations": [{"source_file": "CE-DT-100_x.pdf"}]}
    assert grade(case, good) == []
    assert grade(case, {**good, "answer": "Use a 40 A link"}) == ["missing '65 A'"]
    assert grade(case, {**good, "citations": []}) == ["no citation to CE-DT-100"]
    assert grade(case, {"grounded": False, "reason": "low"})[0].startswith("refused")


def test_grade_refuse_case():
    case = Case("c", "q", "refuse")
    assert grade(case, {"grounded": False}) == []
    assert grade(case, {"grounded": True}) == ["answered a question it should refuse"]


def test_decide_blocks_on_critical_failure_even_with_high_pass_rate():
    outcomes = [Outcome(str(i), True, False, [], 5) for i in range(19)]
    outcomes.append(Outcome("x", False, True, ["wrong fuse"], 5))
    ok, summary = decide(outcomes, 0.9)
    assert not ok and summary["critical_failures"] == ["x"] and summary["pass_rate"] == 0.95


def test_decide_pass_rate_threshold():
    outcomes = [Outcome("a", True, False, [], 1), Outcome("b", False, False, ["x"], 1)]
    assert decide(outcomes, 0.5)[0] and not decide(outcomes, 0.6)[0]


def test_run_against_in_process_service(client):
    cases = load_cases(evalgate.DEFAULT_CASES)
    outcomes = evalgate.run(cases, lambda q: client.post("/api/chat", json={"question": q}).json())
    ok, summary = decide(outcomes, 0.9)
    assert ok, evalgate.markdown(ok, summary, outcomes)


def test_request_failure_is_a_failed_case():
    def down(q):
        raise ValueError("connection refused")

    [outcome] = evalgate.run([Case("c", "q", "answer")], down)
    assert not outcome.passed and "request failed" in outcome.problems[0]


def test_main_writes_report_and_summary(tmp_path, monkeypatch, client):
    monkeypatch.setattr(evalgate, "ask", lambda base, q: client.post("/api/chat", json={"question": q}).json())
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    report = tmp_path / "r.json"
    assert evalgate.main(["--report", str(report)]) == 0
    assert json.loads(report.read_text())["ok"] is True
    assert "Evaluation gate: PASS" in summary.read_text()
