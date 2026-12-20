"""``/load NAME``: which file a name means."""

from __future__ import annotations

from pathlib import Path

from tests.harness import build_test_session

_SHIPPED = Path(__file__).resolve().parent.parent / "extensions"
_EXT = 'def register_repl(session, registry):\n    registry.register_command("{cmd}", lambda s, rest: None)\n'


def test_a_bare_name_is_the_local_file_first_and_then_a_shipped_extension(monkeypatch, tmp_path):
    app, sess = build_test_session(monkeypatch, verbose=0)
    sess.execute_line(f"/cd {tmp_path}")
    # Nothing local: the extension that comes with the agent, with or without .py.
    assert sess._resolve_extension_path("explain") == _SHIPPED / "explain.py"
    assert sess._resolve_extension_path("explain.py") == _SHIPPED / "explain.py"
    assert sess._resolve_extension_path("extensions/explain.py") == _SHIPPED / "explain.py"
    sess.execute_line("/load explain")
    assert "/explain" in sess._repl_extension_commands
    # A file of that name in the working directory wins.
    (tmp_path / "explain.py").write_text(_EXT.format(cmd="mine"))
    assert sess._resolve_extension_path("explain") == (tmp_path / "explain.py").resolve()
    sess.execute_line("/load explain")
    assert "/mine" in sess._repl_extension_commands


def test_a_path_that_says_where_it_is_looks_nowhere_else(monkeypatch, tmp_path):
    app, sess = build_test_session(monkeypatch, verbose=0)
    sub = tmp_path / "sub"
    sub.mkdir()
    sess.execute_line(f"/cd {sub}")
    (tmp_path / "here.py").write_text(_EXT.format(cmd="up"))
    (sub / "here.py").write_text(_EXT.format(cmd="down"))
    assert sess._resolve_extension_path("../here.py") == (tmp_path / "here.py").resolve()
    assert sess._resolve_extension_path("./here") == (sub / "here.py").resolve()
    assert sess._resolve_extension_path(str(tmp_path / "here")) == (tmp_path / "here.py").resolve()
    # ./explain is not in this directory, and the shipped one is not offered in its place.
    assert not sess._resolve_extension_path("./explain").is_file()
    out = []
    sess.execute_line("/load ./explain", emit=lambda e: out.append(str(e.get("text"))))
    assert any("not a file" in t for t in out) and "/explain" not in sess._repl_extension_commands
    del out[:]
    sess.execute_line("/load nosuchthing", emit=lambda e: out.append(str(e.get("text"))))
    assert any("no extension named 'nosuchthing'" in t and "extensions" in t for t in out)
    sess.execute_line("/load ../here.py")
    assert "/up" in sess._repl_extension_commands
