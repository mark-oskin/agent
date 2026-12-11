"""OpenAI-compatible servers as the main backend: omlx, LM Studio, llama.cpp, hosted APIs."""

import json

import pytest

from agentlib.llm import openai_compat as oc
from agentlib.llm.profile import LlmProfile
from tests.harness import build_test_session


@pytest.fixture
def omlx(tmp_path, monkeypatch):
    """An omlx settings file as the server writes it, and a model list as it serves it."""
    path = tmp_path / "omlx-settings.json"
    path.write_text(json.dumps({"server": {"host": "127.0.0.1", "port": 8123}, "auth": {"api_key": "local-key"}}))
    monkeypatch.setattr(oc, "OMLX_SETTINGS_PATH", str(path))
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    oc._MODELS_CACHE.clear()
    oc._UNREACHABLE_UNTIL.clear()
    rows = [{"id": "big", "max_model_len": 262144}, {"id": "small", "meta": {"n_ctx_train": 8192}}, {"id": "plain"}]
    monkeypatch.setattr(oc, "list_models", lambda *a, **k: rows)
    monkeypatch.setattr(oc, "omlx_default_model", lambda *a, **k: "big")
    return path


def test_the_local_omlx_server_and_its_key_are_found_in_omlx_settings(omlx, monkeypatch):
    assert oc.omlx_local() == {"base_url": "http://localhost:8123/v1", "api_key": "local-key"}
    assert oc.is_local_omlx("http://127.0.0.1:8123/v1") and not oc.is_local_omlx("http://localhost:9999/v1")
    assert oc.headers("http://localhost:8123/v1")["Authorization"] == "Bearer local-key"
    assert oc.headers("http://localhost:8123/v1", "given")["Authorization"] == "Bearer given"  # an explicit key wins
    monkeypatch.setenv("OMLX_API_KEY", "from-env")
    assert oc.api_key_for("http://localhost:8123/v1") == "from-env"
    # The local key is never sent to any other server, and a server without a key gets no header.
    assert oc.api_key_for("https://api.example.com/v1") == ""
    assert "Authorization" not in oc.headers("http://localhost:1234/v1")
    assert oc.server_label("http://localhost:8123/v1") == "omlx" and oc.server_label("http://box:1234/v1") == "box:1234"


def test_context_window_comes_from_what_the_server_reports(omlx):
    assert oc.model_context("http://localhost:8123/v1", "", "big") == 262144
    assert oc.model_context("http://localhost:8123/v1", "", "small") == 8192
    assert oc.model_context("http://localhost:8123/v1", "", "plain") == 0
    assert oc.model_context("http://localhost:8123/v1", "", "missing") == 0


def test_an_unreachable_server_is_not_asked_again_at_once(omlx, monkeypatch):
    asked = []

    def down(*a, **k):
        asked.append(1)
        raise OSError("refused")

    monkeypatch.setattr(oc, "list_models", down)
    assert oc.model_context("http://localhost:8123/v1", "", "big") == 0
    assert oc.model_context("http://localhost:8123/v1", "", "big") == 0
    assert len(asked) == 1


def test_the_conversation_is_sent_in_openai_shape():
    msgs = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "read it"},
        {"role": "assistant", "content": "", "thinking": "hm", "tool_calls": [
            {"function": {"name": "read_file", "arguments": {"path": "a.txt"}}},
            {"id": "call_x", "function": {"name": "grep", "arguments": {"pattern": "p"}}},
        ]},
        {"role": "tool", "tool_name": "read_file", "content": "AAA"},
        {"role": "tool", "tool_name": "grep", "tool_call_id": "call_x", "content": "BBB"},
        {"role": "tool", "tool_name": "orphan", "content": "its call was summarised away"},
        {"role": "assistant", "content": "done"},
    ]  # fmt: skip
    out = oc.to_openai_messages(msgs)
    call_a, call_b = out[2]["tool_calls"]
    assert call_a["type"] == "function" and json.loads(call_a["function"]["arguments"]) == {"path": "a.txt"}
    assert call_a["id"] and call_b["id"] == "call_x" and "thinking" not in out[2]
    assert out[3] == {"role": "tool", "tool_call_id": call_a["id"], "content": "AAA"}
    assert out[4] == {"role": "tool", "tool_call_id": "call_x", "content": "BBB"}
    assert out[5]["role"] == "user" and "[Result of orphan]" in out[5]["content"]
    assert out[6] == {"role": "assistant", "content": "done"}
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == {"path": "a.txt"}  # the original is untouched


def test_a_reply_is_stored_in_the_agents_shape_and_a_cut_off_call_is_an_error():
    msg, err = oc.normalise_reply(
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}}]}
    )  # fmt: skip
    assert err == "" and msg["tool_calls"] == [{"function": {"name": "read_file", "arguments": {"path": "a.txt"}}, "id": "c1"}]
    _msg, err = oc.normalise_reply({"tool_calls": [{"function": {"name": "edit_file", "arguments": '{"path": "a.txt", "old'}}]})
    assert "invalid tool call arguments" in err
    from agentlib.runtime.turn import _reply_was_cut_off

    assert _reply_was_cut_off(err)  # so the turn summarises and asks again


def test_usage_and_thinking_are_translated():
    u = oc.usage_in_agent_shape(
        {"prompt_tokens": 185, "completion_tokens": 43, "generation_duration": 2.5, "prompt_tokens_details": {"cached_tokens": 100}}
    )
    assert u == {"prompt_eval_count": 185, "eval_count": 43, "eval_duration": 2500000000, "cached_tokens": 100}
    assert oc.usage_in_agent_shape({"input_tokens": 7, "output_tokens": 2}) == {"prompt_eval_count": 7, "eval_count": 2}
    assert oc.usage_in_agent_shape(None) is None and oc.usage_in_agent_shape({}) is None

    body = {}
    oc.apply_thinking(body, "http://localhost:8000/v1", False)
    assert body == {"chat_template_kwargs": {"enable_thinking": False}}
    body = {}
    oc.apply_thinking(body, "http://192.168.1.20:8000/v1", "high")
    assert body == {"chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high"}
    body = {}
    oc.apply_thinking(body, "https://api.openai.com/v1", False)  # a public API rejects unknown fields
    assert body == {}
    body = {"reasoning_effort": "low"}  # the user's own generation option wins
    oc.apply_thinking(body, "http://localhost:8000/v1", False)
    assert body == {"reasoning_effort": "low"}


def _sse(*objs):
    return iter(list(objs) + [{"_sse_done": True}])


def test_a_streamed_reply_keeps_its_tool_call_and_the_usage_that_follows_it():
    from agentlib.llm.streaming import merge_hosted_stream_chunks

    msg, usage, _ = merge_hosted_stream_chunks(
        _sse(
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"reasoning_content": "let me look"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c9", "type": "function", "function": {"name": "read_file", "arguments": '{"path": '}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"notes.txt"}'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 185, "completion_tokens": 43}},
        ),
        show_thinking_enabled=lambda: False,
    )  # fmt: skip
    assert usage == {"prompt_eval_count": 185, "eval_count": 43}
    assert msg["thinking"] == "let me look" and msg["finish_reason"] == "tool_calls"
    fixed, err = oc.normalise_reply(msg)
    assert err == "" and fixed["tool_calls"][0]["function"] == {"name": "read_file", "arguments": {"path": "notes.txt"}}


class _Resp:
    def __init__(self, lines):
        self._lines, self.status_code, self.ok, self.text = lines, 200, True, ""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_lines(self, **kw):
        return iter(self._lines)

    def iter_content(self, **kw):
        return iter([("\n".join(x.decode() if isinstance(x, bytes) else x for x in self._lines) + "\n").encode()])


def test_an_agent_turn_on_omlx_sends_tools_and_the_key_and_records_usage(omlx, monkeypatch):
    app, sess = build_test_session(monkeypatch, verbose=0)
    out = sess.execute_line("/set model omlx").get("output")
    assert out.startswith("model = omlx ('big')")
    prof = sess.primary_profile
    assert (prof.backend, prof.base_url, prof.model, prof.api_key) == ("hosted", "http://localhost:8123/v1", "big", "")
    assert app.context_window(prof) == (262144, None)

    sent = []

    def post(url, json=None, headers=None, stream=False, timeout=None):
        sent.append({"url": url, "body": json, "headers": headers})
        chunks = [
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "notes.txt"}'}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 20}},
        ]  # fmt: skip
        return _Resp([b"data: " + __import__("json").dumps(c).encode() for c in chunks] + [b"data: [DONE]"])

    monkeypatch.setattr("agentlib.llm.calls.requests.post", post)
    from agentlib.llm.calls import consume_last_ollama_raw_message
    from agentlib.session_context import session_scope

    with session_scope(sess):
        text = app.call_ollama_chat(
            [{"role": "user", "content": "read notes.txt"}], prof, frozenset({"read_file"}), verbose=0
        )
    assert json.loads(text) == {"action": "tool_call", "tool": "read_file", "parameters": {"path": "notes.txt"}}
    req = sent[0]
    assert req["url"] == "http://localhost:8123/v1/chat/completions"
    assert req["headers"]["Authorization"] == "Bearer local-key"  # read from omlx, not stored by the agent
    assert [t["function"]["name"] for t in req["body"]["tools"]] == ["read_file"]
    assert req["body"]["stream_options"] == {"include_usage": True}
    assert req["body"]["chat_template_kwargs"] == {"enable_thinking": False}  # thinking is off by default
    raw = consume_last_ollama_raw_message()
    assert raw["tool_calls"][0]["id"] == "c1" and raw["tool_calls"][0]["function"]["arguments"] == {"path": "notes.txt"}
    assert sess.context_usage()[0] == 920


def test_set_model_moves_between_models_and_servers(omlx, monkeypatch):
    app, sess = build_test_session(monkeypatch, verbose=0)

    def run(line):
        return str(sess.execute_line(line).get("output") or "")

    assert "omlx ('small')" in run("/set model omlx small")
    assert app.context_window(sess.primary_profile)[0] == 8192
    assert "omlx ('big')" in run("/set model big")  # a bare name stays on the same server
    assert "does not list a model named 'nope'" not in run("/set model big")
    out = run("/show models")
    assert "big   (context 262144)" in out and "plain" in out
    assert '"max_model_len": 262144' in run("/show model big info")
    assert "http://otherbox:9000/v1" in run("/set model omlx big http://otherbox:9000")
    assert sess.primary_profile.base_url == "http://otherbox:9000/v1"
    run("/set model ollama llama3.2:latest")
    assert sess.primary_profile.backend == "ollama" and app.ollama_model() == "llama3.2:latest"
    assert "Usage: /set model NAME" in run("/set model a b c")
    # A context size the user sets is held to what the model has.
    run("/set model omlx small")
    run("/set hosted_context_tokens 100000")
    assert app.context_window(sess.primary_profile)[0] == 8192
    run("/set hosted_context_tokens 4000")
    assert app.context_window(sess.primary_profile)[0] == 4000

    monkeypatch.setattr(oc, "omlx_default_model", lambda *a, **k: "")
    assert "No answer from an omlx server" in run("/set model omlx")


def test_the_saved_choice_holds_no_key(omlx, monkeypatch):
    from agentlib.llm.profile import llm_profile_from_pref, llm_profile_to_pref

    _app, sess = build_test_session(monkeypatch, verbose=0)
    sess.execute_line("/set model omlx")
    pref = llm_profile_to_pref(sess.primary_profile)
    assert pref == {"backend": "hosted", "base_url": "http://localhost:8123/v1", "model": "big"}
    back = llm_profile_from_pref(pref)
    assert isinstance(back, LlmProfile) and oc.headers(back.base_url, back.api_key)["Authorization"] == "Bearer local-key"
