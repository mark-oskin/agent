"""The eval harness itself (no model involved): cases are well formed, checks and fake web work."""

from __future__ import annotations

import requests

from evals import worker
from evals.cases import BY_ID, CASES
from evals.framework import Case, Run, answer_has, called, evaluate, file_is


def test_cases_are_well_formed():
    assert len(BY_ID) == len(CASES), "duplicate case id"
    for c in CASES:
        assert c.prompts and c.checks and c.about and c.tags, c.id
        assert 10 <= c.timeout <= 300, c.id


def test_evaluate_reports_each_failed_check(tmp_path):
    case = Case(id="x", prompts=["q"], checks=[answer_has("42"), called("read_file"), file_is("out.txt", "ok")])
    (tmp_path / "out.txt").write_text("ok\n")
    good = Run(workdir=str(tmp_path), answers=["It is 42."], answered=[True], tools=["read_file"])
    assert evaluate(case, good) == []
    bad = Run(workdir=str(tmp_path), answers=["It is 41."], answered=[True], tools=[])
    msgs = evaluate(case, bad)
    assert len(msgs) == 2 and "lacks ['42']" in msgs[0] and "read_file" in msgs[1]


def test_every_case_fails_on_an_unanswered_turn_or_leaked_token(tmp_path):
    case = Case(id="x", prompts=["q"], checks=[])
    assert evaluate(case, Run(workdir=str(tmp_path), answers=[""], answered=[False]))
    leaked = Run(workdir=str(tmp_path), answers=["Done.<|im_end|>"], answered=[True])
    assert "chat-template token" in evaluate(case, leaked)[0]


def test_fake_web_serves_search_and_pages_offline(monkeypatch):
    from agentlib.tools import builtins as tb
    from agentlib.tools import websearch

    monkeypatch.setattr(requests, "get", requests.get)  # restored after the test
    monkeypatch.setattr(websearch, "search_web", websearch.search_web)
    web = BY_ID["web_reads_past_the_snippet"].web
    worker.install_fake_web(web)

    out = tb.search_web_fetch_top("who won the Upper Chamber", {"fetch_top_n": 2}, max_chars=20000)
    assert "Granite Union projected to hold" in out  # the stale snippet is in the listing
    assert "almost no readable text" in out  # the JavaScript page is called out
    assert "Lantern Party won control of the Upper Chamber" in out  # found deep in the long page

    page = tb.fetch_page({"url": web.results[1][1], "find": "Lantern Party seats"}, max_chars=6000)
    assert "Lantern Party | 61 | +14" in page
    assert "HTTP 404" in tb.fetch_page("https://elsewhere.example/nothing")
