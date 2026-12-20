"""``extensions/creative.py``: rounds of brainstorming sorted by originality, then an ordinary answer."""

from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

from tests.harness import build_test_session

_EXT = Path(__file__).resolve().parent.parent / "extensions" / "creative.py"
_spec = importlib.util.spec_from_file_location("creative_ext_under_test", _EXT)
creative = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = creative  # dataclasses look their module up while it is being run
_spec.loader.exec_module(creative)


def _parse(line):
    return creative.parse_command(line, passes=3, temperature=1.3, min_p=0.0)


def test_the_command_line_takes_options_before_the_prompt():
    spec, _ = _parse("name a boat")
    assert (spec.prompt, spec.passes, spec.temperature, spec.min_p) == ("name a boat", 3, 1.3, 0.0)
    spec, _ = _parse("5 t=1.8 p=0.05 3 names for a boat")
    assert (spec.prompt, spec.passes, spec.temperature, spec.min_p) == ("names for a boat", 3, 1.8, 0.05)
    spec, _ = _parse("p=0.1 2 t=2 write t=3 on the wall")
    assert (spec.prompt, spec.passes, spec.temperature, spec.min_p) == ("write t=3 on the wall", 2, 2.0, 0.1)
    spec, _ = _parse("r=3 k=2 name a boat")
    assert (spec.rounds, spec.keep, spec.prompt) == (3, 2, "name a boat") and _parse("x")[0].rounds == 1
    assert "rounds" in _parse("r=9 x")[1] and "kept" in _parse("k=0 x")[1]
    assert _parse("")[1].startswith("Usage:") and _parse("4 t=2")[1].startswith("Usage:")
    assert "1 to 12" in _parse("40 x")[1] and "temperature" in _parse("t=9 x")[1]
    assert _parse("t=0 x")[0].temperature == 0


def test_rounds_start_from_what_the_sorting_kept():
    hot_asked, cool_asked, said, shown = [], [], [], []

    def hot(messages):
        hot_asked.append(messages[1]["content"])
        if len(hot_asked) == 2:
            raise RuntimeError("server went away")
        return f"thinking {len(hot_asked)}", f"ideas {len(hot_asked)}"

    def cool(messages):
        cool_asked.append(messages)
        r = len(cool_asked)
        return "", f"GOAL: a boat name, one only.\nIDEA 1: Petri{r}. Cells divide.\nIDEA 2: Score{r}. Coins are notes.\nIDEA 3: Tree{r}. x\nIDEA 4: extra"

    spec = creative.CreativeSpec("name a boat", passes=3, temperature=1.5, min_p=0.05, rounds=2, keep=3)
    kept, goal = creative.evolve(spec, hot, cool, progress=said.append, show=shown.append, rng=random.Random(1))
    assert goal == "a boat name, one only."
    assert kept == ["Petri2. Cells divide.", "Score2. Coins are notes.", "Tree2. x"]
    # Round 1: three different angles on the bare request; the failed pass is left out of the notes.
    first = hot_asked[:3]
    assert len({t.split("Angle for this pass: ")[1] for t in first}) == 3 and all("kept from the last round" not in t for t in first)
    assert any("pass 2 failed: server went away" in t for t in said)
    notes1 = cool_asked[0][1]["content"]
    assert "ideas 1" in notes1 and "thinking 3" in notes1 and "ideas 2" not in notes1
    assert "3 ideas in all" in cool_asked[0][0]["content"] and "discarded however" in cool_asked[0][0]["content"]
    # Round 2: each pass starts from a different kept idea, and the kept ideas compete in the sorting.
    second = hot_asked[3:]
    assert all("1. Petri1. Cells divide." in t for t in second)
    assert ["Start from idea %d:" % n in t for n, t in zip((1, 2, 3), second)] == [True, True, True]
    assert "- Score1. Coins are notes." in cool_asked[1][1]["content"]
    assert any("kept after round 2 of 2" in t for t in shown)
    text = creative.develop_request(spec, kept, goal)
    assert text.startswith("name a boat\n") and text.endswith("Petri2. Cells divide.") and "after 2 rounds" in text
    assert "As the sorting put it: a boat name, one only." in text
    assert "Score2" not in text  # only the idea ranked first is handed on


def test_ideas_are_found_whatever_form_the_sorting_reply_takes():
    asked = "Sure.\n**IDEA 1:** Petri. Cells divide.\nmore.\n\nIDEA 2: Score - notes\n- IDEA 3) Tree. x"
    assert creative.parse_ideas(asked) == ["Petri. Cells divide. more.", "Score - notes", "Tree. x"]
    bold = "**Migratory Anchor**\n\nAn anchor square walks the board.\n\n**Coin-Flip Engine**\n\nFlip to choose the turn."
    assert creative.parse_ideas(bold) == ["Migratory Anchor An anchor square walks the board.", "Coin-Flip Engine Flip to choose the turn."]
    assert creative.parse_ideas("IDEA 1 \u2014 Route. Number the walk.\nIDEA 2 \u2014 Stamps. Collect them.") == ["Route. Number the walk.", "Stamps. Collect them."]
    numbered = "Here you go:\n1. Kelp: a boat of seaweed that grows.\n2. Brine: salt holds it up, somehow."
    assert creative.parse_ideas(numbered) == ["Kelp: a boat of seaweed that grows.", "Brine: salt holds it up, somehow."]
    assert creative.parse_ideas("I like the kelp one best, it is the strangest.") == []
    reply = "**GOAL:** one measure, under 100 words.\n\n**Kelp**\n\nA boat of seaweed that grows.\n\n**Brine**\n\nSalt holds it up, somehow."
    assert creative.parse_goal(reply) == "one measure, under 100 words." and len(creative.parse_ideas(reply)) == 2


def test_a_run_ends_with_what_it_has_when_a_round_fails():
    def cool(messages):
        return "", "IDEA 1: Kelp. A boat."

    spec = creative.CreativeSpec("x", passes=1, temperature=2, min_p=0, rounds=3, keep=2)
    calls = []

    def hot(messages):
        calls.append(1)
        return ("", "") if len(calls) > 1 else ("t", "i")

    assert creative.evolve(spec, hot, cool) == (["Kelp. A boat."], "")  # round 2 produced nothing
    assert creative.evolve(spec, lambda m: ("", ""), cool) == ([], "")
    # A sorting reply not in the form asked for is kept whole rather than lost.
    assert creative.evolve(spec, lambda m: ("t", "i"), lambda m: ("", "I like the kelp one."))[0] == ["I like the kelp one."]


def test_hot_and_sorting_requests(monkeypatch):
    from agentlib.llm.profile import LlmProfile

    sent = []

    class R:
        status_code = 200

        def __init__(self, data):
            self._d = data

        def raise_for_status(self):
            pass

        def json(self):
            return self._d

    def post(url, json=None, headers=None, timeout=None):
        sent.append((url, json))
        if url.endswith("/chat/completions"):
            return R({"choices": [{"message": {"reasoning_content": "hm", "content": "idea"}}]})
        return R({"message": {"thinking": "hm2", "content": "idea2"}})

    monkeypatch.setattr(creative.requests, "post", post)
    hosted = LlmProfile(backend="hosted", base_url="http://localhost:8000/v1", model="big")
    msgs = [{"role": "user", "content": "x"}]
    out = creative.chat_once(hosted, msgs, temperature=1.7, min_p=0.05, hot=True, ollama_host="", ollama_model="")
    assert out == ("hm", "idea")
    body = sent[0][1]
    assert (body["temperature"], body["min_p"], body["chat_template_kwargs"]) == (1.7, 0.05, {"enable_thinking": True})
    assert (body["top_p"], body["top_k"]) == (1.0, 0)  # the server's own filters would undo the temperature
    creative.chat_once(hosted, msgs, temperature=0.3, min_p=0.05, hot=False, ollama_host="", ollama_model="")
    body = sent[1][1]
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and not {"top_p", "top_k", "min_p"} & set(body)
    # Temperature 0: the same pass with sampling left entirely to the server.
    creative.chat_once(hosted, msgs, temperature=0, min_p=0.05, hot=True, ollama_host="", ollama_model="")
    body = sent.pop()[1]
    assert body["chat_template_kwargs"] == {"enable_thinking": True} and not {"temperature", "top_p", "top_k", "min_p"} & set(body)
    out = creative.chat_once(LlmProfile(backend="ollama"), [], temperature=1.7, hot=True, ollama_host="http://h:1", ollama_model="m")
    assert out == ("hm2", "idea2") and sent[2][0] == "http://h:1/api/chat"
    assert sent[2][1]["think"] is True and sent[2][1]["options"] == {"temperature": 1.7, "num_predict": creative.PASS_MAX_TOKENS, "top_p": 1.0, "top_k": 0}


def test_the_command_develops_the_idea_ranked_first(monkeypatch):
    app, sess = build_test_session(monkeypatch, verbose=0)
    events = []
    sess.execute_line(f"/load {_EXT}", emit=events.append)
    import hashlib

    ext = sys.modules["repl_ext_" + hashlib.sha256(str(_EXT.resolve()).encode("utf-8")).hexdigest()[:12]]
    calls = []

    def chat(prof, msgs, **kw):
        calls.append(kw)
        return ("wild thought", "a boat named Kelp") if kw["hot"] else ("", "GOAL: one name.\nIDEA 1: Kelp. A boat of seaweed.\nIDEA 2: Brine. Salt.")

    monkeypatch.setattr(ext, "chat_once", chat)
    asked = []
    monkeypatch.setattr(sess, "_execute_user_request", lambda text: asked.append(text) or (True, "Kelp it is."))
    res = sess.execute_line("/creative 2 r=2 t=1.9 name a boat", emit=events.append)
    assert res["type"] == "command" and res["output"] == "Kelp it is."  # not streamed, so handed back
    assert sess.repl_last_assistant_answer == "Kelp it is."
    assert [c["hot"] for c in calls] == [True, True, False, True, True, False]
    assert calls[0]["temperature"] == 1.9 and calls[2]["temperature"] == 0.3
    assert asked[0].startswith("name a boat\n") and asked[0].endswith("Kelp. A boat of seaweed.") and "Brine" not in asked[0]
    assert "As the sorting put it: one name." in asked[0]
    shown = "".join(e.get("text") or "" for e in events if e.get("type") == "thinking")
    assert "wild thought" in shown and "1. Kelp. A boat of seaweed." in shown
    assert any(e.get("type") == "thinking_done" for e in events)
    # The ideas that were kept can be listed afterwards, without another model call.
    listed = sess.execute_line("/creative ideas")["output"]
    assert "'name a boat'" in listed and "1. Kelp. A boat of seaweed." in listed and "2. Brine. Salt." in listed
    assert len(calls) == 6
    # The extension's settings give the defaults: two rounds of three passes, no heat.
    del calls[:]
    sess.execute_line("/creative name a boat", emit=events.append)
    assert [c["hot"] for c in calls] == [True, True, True, False] * 2 and calls[0]["temperature"] == 0
    assert "rounds = 2" in str(sess.execute_line("/show creative.rounds").get("output"))
    sess.execute_line("/set creative.rounds 1")
    del calls[:]
    sess.execute_line("/creative name a boat", emit=events.append)
    assert len(calls) == 4
    # Nothing is asked when the command is malformed or the brainstorming gives nothing.
    assert str(sess.execute_line("/creative", emit=events.append)["output"]).startswith("Usage:")
    monkeypatch.setattr(ext, "chat_once", lambda *a, **k: ("", ""))
    assert "nothing was asked" in sess.execute_line("/creative name a boat", emit=events.append)["output"]
    assert len(asked) == 3
    from agentlib.repl.command_registry import format_repl_help

    assert "/creative [N]" in format_repl_help(sess)


def test_ideas_not_developed_are_added_to_the_conversation_after_the_answer():
    log = [["Raft. Logs.", "Kelp. Seaweed."], ["Kelp. Seaweed.", "Brine. Salt."]]
    every = creative.considered(log)
    assert every == ["Kelp. Seaweed.", "Brine. Salt.", "Raft. Logs."]  # developed first, then the rest
    msgs = [
        {"role": "user", "content": "earlier"},
        {"role": "user", "content": "REQUEST"},
        {"role": "assistant", "content": "Kelp it is."},
    ]
    assert creative.remember_in_conversation(msgs, "REQUEST", every)
    stored = msgs[1]["content"]
    assert stored.startswith("REQUEST\n\n(For later questions only")
    assert stored.endswith("1. Brine. Salt.\n2. Raft. Logs.") and "Kelp" not in stored
    assert msgs[0]["content"] == "earlier" and msgs[2]["content"] == "Kelp it is."
    # Nothing to add when only one idea was kept, or when the request is not in the history.
    assert not creative.remember_in_conversation(msgs, "REQUEST", ["only one"])
    assert not creative.remember_in_conversation(msgs, "something else", every)
    long = creative.remember_in_conversation([{"role": "user", "content": "R"}], "R", ["a", "x" * 5000])
    assert long


def test_the_comparison_reads_ratings_and_measures_variety():
    from evals.creative_compare import read_ratings, variety

    text = "### game-A\n\nsome answer\nworks (1-5): not this line\n\noriginality (1-5): 4\nworks (1-5): 2.5\n\n### game-B\n\nx\n\noriginality (1-5):\nworks (1-5): 5\n"
    assert read_ratings(text) == {"game-A": {"originality": 4.0, "works": 2.5}, "game-B": {"works": 5.0}}
    assert variety(["a b c", "a b c"]) == 0 and variety(["a b", "c d"]) == 1 and variety(["one"]) != variety(["one"])


def test_domain_chooses_the_angles_and_favor_what_the_sorting_ranks_by():
    spec, _ = _parse("domain=engineering favor=practical 2 r=2 a cache for slow lookups")
    assert (spec.domain, spec.favor, spec.passes, spec.prompt) == ("engineering", "practical", 2, "a cache for slow lookups")
    assert (_parse("x")[0].domain, _parse("x")[0].favor) == ("general", "novelty")
    assert "domain" in _parse("domain=cooking x")[1] and "favor" in _parse("favor=luck x")[1]
    assert "engineering" in _parse("domain= x")[1]

    asked = {"hot": [], "cool": []}

    def hot(msgs):
        asked["hot"].append(msgs[-1]["content"])
        return "", "an idea"

    def cool(msgs):
        asked["cool"].append(msgs[0]["content"])
        return "", "GOAL: a cache.\nIDEA 1: one. It works.\nIDEA 2: two. It works."

    kept, _goal = creative.evolve(spec, hot, cool)
    angles = [a.split("Angle for this pass: ")[1] for a in asked["hot"]]
    assert all(a in creative.ANGLES["engineering"] for a in angles) and len(set(angles[:2])) == 2
    assert "most likely to work well in practice" in asked["cool"][0] and "most original" not in asked["cool"][0]
    assert "most workable first" in asked["hot"][-1]  # the second round is pushed the same way
    note = creative.develop_request(spec, kept)
    assert "ranked the most workable" in note and "more conventional" not in note
    # Every domain has enough angles for a round, and every favor fills each prompt.
    assert all(len(v) >= 8 for v in creative.ANGLES.values())
    for favor in creative.FAVORS:
        assert "{" not in creative.sort_messages("q", [], [], 3, favor)[0]["content"]
        assert "{" not in creative.pass_messages("q", "a", ["i"], 0, favor)[1]["content"]
