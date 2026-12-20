"""Fetched pages: structure is kept, long pages are cut to what matters, and gaps are stated."""

from __future__ import annotations

from agentlib.tools import turn_support
from agentlib.tools.pagetext import html_to_text, page_report, select_passages


def _reference_page() -> str:
    """A long reference page: summary table first, the answer far down, lots between."""
    filler = "".join(
        f"<h2>Background {i}</h2><p>{'Procedural history and commentary. ' * 40}</p>" for i in range(30)
    )
    return f"""<html><head><title>2026 elections - Encyclopedia</title>
    <script>var x = "not text";</script><style>p {{ color: red }}</style></head>
    <body><nav><a href="/">Home</a><a href="/random">Random</a></nav>
    <main>
      <h1>2026 elections</h1>
      <table><tr><th>Chamber</th><th>Overall control</th></tr>
             <tr><td>Senate</td><td>Democratic gain</td></tr>
             <tr><td>House</td><td>Democratic gain</td></tr></table>
      <p>The elections were held on November 3.</p>
      {filler}
      <h2>Senate elections</h2>
      <p>Democrats won control of the Senate, picking up nine seats.</p>
      <ul><li>Texas flipped</li><li>Ohio flipped</li></ul>
      {filler}
    </main><footer>Privacy policy</footer></body></html>"""


def test_structure_is_kept_and_page_furniture_dropped():
    title, text = html_to_text(_reference_page())
    assert title == "2026 elections - Encyclopedia"
    lines = text.split("\n")
    assert "# 2026 elections" in lines
    assert "Senate | Democratic gain" in lines  # one table row per line
    assert "## Senate elections" in lines
    assert "- Texas flipped" in lines
    for junk in ("not text", "color: red", "Random", "Privacy policy"):
        assert junk not in text


def test_whole_content_area_is_read_not_one_section():
    """The summary at the top and the section far down are both present."""
    _title, text = html_to_text(_reference_page())
    assert text.index("Senate | Democratic gain") < text.index("Democrats won control of the Senate")
    assert len(text) > 50000


def test_long_page_is_cut_to_the_opening_plus_matching_parts():
    _title, body = page_report(_reference_page(), find="who won the Senate", max_chars=4000)
    assert len(body) < 4600
    assert "Senate | Democratic gain" in body  # the opening
    assert "## Senate elections" in body  # the heading of the matching part
    assert "Democrats won control of the Senate, picking up nine seats." in body
    assert "[...]" in body
    assert "[Page cut: showing" in body and "call fetch_page again with find" in body


def test_long_page_without_a_match_is_cut_to_the_opening_and_says_so():
    _title, body = page_report(_reference_page(), find="zebra migration", max_chars=3000)
    assert body.startswith("# 2026 elections")
    assert "(the opening only)" in body
    assert "These words appear NOWHERE on the full page: zebra, migration." in body
    assert "call fetch_page again" not in body  # nothing to look for a second time


def test_cut_page_names_the_words_it_does_not_contain():
    _title, body = page_report(_reference_page(), find="Senate seats for the Meadow Alliance", max_chars=4000)
    assert "parts matching: senate seats" in body
    assert "appear NOWHERE on the full page: meadow, alliance." in body


def test_short_page_is_returned_whole_without_notes():
    title, body = page_report("<html><title>T</title><body><p>Hello there.</p></body></html>", find="x")
    assert (title, body) == ("T", "Hello there.")


def test_page_drawn_by_javascript_says_the_data_is_not_there():
    html = "<html><body><div id='root'></div><p>Credits: A. Person</p><script>" + "x=1;" * 8000 + "</script></body></html>"
    _title, body = page_report(html, find="results")
    assert "Credits: A. Person" in body
    assert "almost no readable text" in body and "Use a different source" in body


def test_select_passages_keeps_page_order():
    text = "\n\n".join(["intro " * 30, "alpha fact one", "pad " * 400, "beta fact two", "pad " * 400])
    out, cut = select_passages(text, "beta alpha", 900)
    assert cut and out.index("alpha fact one") < out.index("beta fact two")


def test_fetch_page_defaults_find_to_the_users_question():
    p = turn_support.ensure_tool_defaults("fetch_page", {"url": "https://u.test"}, "who won the Senate?")
    assert p["find"] == "who won the Senate?"
    p = turn_support.ensure_tool_defaults("fetch_page", {"url": "https://u.test", "find": "x"}, "q")
    assert p["find"] == "x"


def test_web_results_carry_a_note_about_sticking_to_the_pages():
    hint = turn_support.web_tool_result_followup_hint
    assert "State only what these pages say" in hint("fetch_page", "Fetched URL: https://u.test\n\nbody")
    assert "State only what these pages say" in hint("search_web", "[Web results]\n- t\n\n[Fetched excerpts]\n1. t")
    assert "titles and snippets only" in hint("search_web", "[Web results]\n- t\n  https://u.test")
    assert "did not return usable content" in hint("fetch_page", "Fetch error: HTTP 404")


def test_fetch_page_shares_the_budget_and_passes_find(monkeypatch):
    from agentlib.tools import builtins as tb

    class _Resp:
        status_code = 200
        url = "https://u.test/final"
        headers = {"Content-Type": "text/html"}
        text = _reference_page()
        content = b"<html>"

    monkeypatch.setattr(tb.requests, "get", lambda *a, **k: _Resp())
    out = tb.fetch_page(
        {"urls": ["https://u.test/a", "https://u.test/b"], "find": "Senate control"}, max_chars=9000
    )
    assert out.count("=== Page") == 2
    assert out.count("Democrats won control of the Senate, picking up nine seats.") == 2
    assert len(out) < 10500


def test_search_that_finds_nothing_new_says_so():
    from types import SimpleNamespace

    from agentlib.runtime.turn import _run_search_web

    listing = "[Web results]\n- A\n  https://a.example/x\n  snippet\n- B\n  https://b.example/y\n  snippet"
    deps = SimpleNamespace(search_web=lambda q, params=None: listing)
    seen: set = set()
    first = _run_search_web(deps, {"query": "one"}, seen)
    assert "no pages you have not already been given" not in first
    second = _run_search_web(deps, {"query": "one reworded"}, seen)
    assert "no pages you have not already been given" in second
    deps.search_web = lambda q, params=None: listing + "\n- C\n  https://c.example/z\n  snippet"
    assert "no pages you have not" not in _run_search_web(deps, {"query": "other"}, seen)


def test_a_cut_page_can_be_read_in_order_part_by_part():
    from agentlib.tools.pagetext import split_parts

    _title, text = html_to_text(_reference_page())
    parts = split_parts(text, 4000)
    assert all(len(p) <= 4000 for p in parts) and len(parts) > 5
    assert "\n\n".join(parts).split() == text.split()  # nothing lost, nothing repeated
    _t, cut = page_report(_reference_page(), find="who won the Senate", max_chars=4000)
    assert f"part=1, then part=2 and so on (it has {len(parts)} parts)" in cut
    _t, first = page_report(_reference_page(), max_chars=4000, part=1)
    assert first.startswith(parts[0]) and f"[Part 1 of {len(parts)} of this page ({len(text)} characters in all)." in first
    assert "same url and part=2" in first
    _t, last = page_report(_reference_page(), max_chars=4000, part=len(parts))
    assert last.startswith(parts[-1]) and "This is the last part.]" in last
    _t, beyond = page_report(_reference_page(), max_chars=4000, part=len(parts) + 1)
    assert beyond == f"[This page has {len(parts)} parts; there is no part {len(parts) + 1}.]"
    _t, whole = page_report("<html><body><p>A short page of text.</p></body></html>", max_chars=4000, part=2)
    assert "A short page of text." in whole and "no other parts" in whole


def test_a_page_is_downloaded_once_while_it_is_read_in_parts(monkeypatch):
    from agentlib.tools import builtins as B

    B.forget_fetched_pages()
    calls = []

    class _Resp:
        status_code = 200
        url = "https://example.org/final"
        headers = {"content-type": "text/html"}
        content = b""
        text = _reference_page()

    monkeypatch.setattr(B.requests, "get", lambda url, **kw: calls.append(url) or _Resp())
    a = B.fetch_page({"url": "https://example.org/e", "find": "Senate"}, max_chars=4000)
    b = B.fetch_page({"url": "https://example.org/e", "part": 2}, max_chars=4000)
    c = B.fetch_page({"url": "https://example.org/e", "find": "governors"}, max_chars=4000)
    assert calls == ["https://example.org/e"]
    assert "[Page cut: showing" in a and "[Part 2 of" in b and "Final URL: https://example.org/final" in c
    assert "single url" in B.fetch_page({"urls": ["https://example.org/e", "https://example.org/f"], "part": 1})
    assert "part is a number" in B.fetch_page({"url": "https://example.org/e", "part": "two"})
    # A copy older than a few minutes is fetched again.
    monkeypatch.setattr(B, "_PAGE_CACHE_SECONDS", -1)
    B.fetch_page({"url": "https://example.org/e"}, max_chars=4000)
    assert len(calls) == 2
    B.forget_fetched_pages()


def test_web_tools_are_sized_for_the_model_of_the_session_using_them(monkeypatch):
    from agentlib.session_context import session_scope
    from tests.harness import build_test_session

    app, sess = build_test_session(monkeypatch, verbose=0)
    seen = []
    monkeypatch.setattr(app, "tool_output_budget", lambda profile=None: seen.append(profile) or 50000)
    with session_scope(sess):
        assert app._profile_in_use() is sess.primary_profile
    assert app._profile_in_use() is None
