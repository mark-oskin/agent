"""Shells that stay open between commands (``agentlib/shells.py``, ``/shell``, ``run_command``)."""

from __future__ import annotations

import os
import stat
import sys
import threading
import time

import pytest

from agentlib import shells as S
from agentlib.embedding import build_embedded_session

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")

FAKE_SSH = """#!/bin/bash
# Stand-in for ssh: runs the "remote" command here, in $FAKE_SSH_HOME. "badhost" refuses.
for last; do :; done
for a in "$@"; do
  [ "$a" = badhost ] && { echo "ssh: connect to host badhost port 22: Connection refused" >&2; exit 255; }
done
# "pwhost" wants the password "secret", asked for the way ssh asks: through $SSH_ASKPASS.
for a in "$@"; do
  if [ "$a" = pwhost ]; then
    got=""
    [ -n "$SSH_ASKPASS" ] && [ "$SSH_ASKPASS_REQUIRE" = force ] && got=$("$SSH_ASKPASS" "password:")
    [ "$got" = secret ] || { echo "me@pwhost: Permission denied (publickey,password)." >&2; exit 255; }
  fi
done
echo "$@" > "$FAKE_SSH_HOME/.ssh_args"
cd "$FAKE_SSH_HOME" && exec /bin/sh -c "$last"
"""


@pytest.fixture
def box():
    """A shell set with a plain dict standing in for the session's directory."""
    state = {}

    def make(start):
        state["dir"] = os.path.realpath(str(start))
        return S.ShellSet(lambda: state["dir"], lambda p: state.__setitem__("dir", p)), state

    made = []

    def factory(start):
        ss, st = make(start)
        made.append(ss)
        return ss, st

    yield factory
    for ss in made:
        ss.close_all()


@pytest.fixture
def fake_ssh(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "ssh"
    exe.write_text(FAKE_SSH)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    home = tmp_path / "remote_home"
    home.mkdir()
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SSH_HOME", str(home))
    return home


def _run(ss, command, **kw):
    res, sh, notes = ss.run(command, **kw)
    return res, S.format_result(res, sh, notes)


# --- The engine ----------------------------------------------------------------------------


def test_directory_and_variables_last_between_commands(tmp_path, box):
    (tmp_path / "sub").mkdir()
    ss, state = box(tmp_path)
    res, text = _run(ss, "cd sub && export COLOUR=teal")
    assert res.exit_code == 0 and f"Now in {state['dir']}" in text
    assert state["dir"].endswith("/sub")  # the session's directory followed the shell
    res, text = _run(ss, "pwd; echo $COLOUR; printf 'no newline'")
    assert res.stdout == f"{state['dir']}\nteal\nno newline"
    assert text.endswith("Exit code: 0 (success)") and "Now in" not in text


def test_output_streams_and_exit_code_are_reported_like_before(tmp_path, box):
    ss, _ = box(tmp_path)
    res, text = _run(ss, "echo out; echo oops >&2; exit_with() { return $1; }; exit_with 3")
    assert (res.stdout, res.stderr, res.exit_code) == ("out\n", "oops\n", 3)
    assert text == "STDOUT:\nout\n\nSTDERR:\noops\n\nExit code: 3 (failed)"


def test_a_broken_command_cannot_hang_the_shell(tmp_path, box):
    ss, _ = box(tmp_path)
    for bad in ("echo 'unclosed", "if then fi", 'echo "also unclosed'):
        res, _text = _run(ss, bad)
        assert res.exit_code not in (0, None) and "syntax error" in res.stderr or "EOF" in res.stderr
    # A program that reads input gets none and returns; one started in the background does not block.
    assert _run(ss, "cat")[0].exit_code == 0
    started = time.monotonic()
    assert _run(ss, "sleep 30 & echo started")[0].stdout == "started\n"
    assert time.monotonic() - started < 5
    assert _run(ss, "echo fine")[0].stdout == "fine\n"


def test_a_timeout_stops_the_command_and_keeps_the_shell(tmp_path, box):
    ss, _ = box(tmp_path)
    _run(ss, "export KEPT=yes")
    res, text = _run(ss, "sleep 20", timeout=1)
    assert res.exit_code is None and not res.ended
    assert text.startswith("Command error: timed out after 1 seconds and was stopped.")
    assert _run(ss, "echo $KEPT")[0].stdout == "yes\n"


def test_a_command_that_ignores_the_interrupt_costs_the_shell_and_says_so(tmp_path, box, monkeypatch):
    monkeypatch.setattr(S, "INTERRUPT_GRACE_S", 0.5)
    ss, _ = box(tmp_path)
    _run(ss, "export KEPT=yes")
    res, text = _run(ss, "while true; do :; done", timeout=1)
    assert res.ended and "That shell has ended" in text
    assert _run(ss, "echo ${KEPT:-gone}; pwd")[0].stdout == f"gone\n{os.path.realpath(tmp_path)}\n"


def test_exit_ends_the_shell_and_the_next_command_starts_a_new_one(tmp_path, box):
    ss, _ = box(tmp_path)
    res, text = _run(ss, "exit 4")
    assert res.exit_code == 4 and "The next command starts a new one" in text
    assert _run(ss, "echo back")[0].stdout == "back\n"


def test_named_shells_are_separate_and_do_not_move_the_session(tmp_path, box):
    (tmp_path / "a").mkdir()
    ss, state = box(tmp_path)
    assert ss.open_local("side") == "" and ss.use("local") == ""
    _run(ss, "cd a", shell="side")
    assert state["dir"] == os.path.realpath(tmp_path)  # only the current shell moves the session
    assert _run(ss, "pwd")[0].stdout.strip() == os.path.realpath(tmp_path)
    assert _run(ss, "pwd", shell="side")[0].stdout.strip().endswith("/a")
    assert ss.use("nope").startswith("No shell is named")
    assert ss.use("side") == "" and state["dir"].endswith("/a")


def test_a_guessed_shell_name_never_opens_a_shell(tmp_path, box, fake_ssh):
    """Models fill the name in; a guess must not move the command to another computer."""
    ss, _ = box(tmp_path)
    for junk in ("bash", "default", "", "zsh", "server", "ssh-barb"):
        _run(ss, "true", shell=junk)
    assert sorted(ss.shells) == ["local"]
    ss.connect(["barb.example.edu"])
    for guess in ("barb", "ssh-barb", "bash", "BARB.example.edu", "whatever"):
        assert "remote_home" in _run(ss, "pwd", shell=guess)[0].stdout
    assert sorted(ss.shells) == ["barb.example.edu", "local"]


def test_the_number_of_shells_is_limited(tmp_path, box, monkeypatch):
    monkeypatch.setattr(S, "MAX_SHELLS", 2)
    ss, _ = box(tmp_path)
    _run(ss, "true")
    assert ss.open_local("two") == ""
    assert "2 shells are open already" in ss.open_local("three")


def test_a_cd_by_the_user_reaches_a_running_shell(tmp_path, box):
    (tmp_path / "elsewhere").mkdir()
    ss, state = box(tmp_path)
    _run(ss, "true")
    state["dir"] = os.path.realpath(tmp_path / "elsewhere")  # what /cd does
    assert _run(ss, "pwd")[0].stdout.strip() == state["dir"]


def test_ssh_logins_are_told_apart_from_ssh_commands():
    assert S.parse_ssh_login("ssh host") == ["host"]
    assert S.parse_ssh_login("ssh -p 2222 me@host") == ["-p", "2222", "me@host"]
    assert S.parse_ssh_login("ssh -tt -i ~/.ssh/k -p22 me@h") == ["-i", "~/.ssh/k", "-p22", "me@h"]
    assert S.parse_ssh_login("/usr/bin/ssh -vN h") == ["h"]
    # Asking for a shell on the host is a login, and ssh takes options after the host too.
    assert S.parse_ssh_login("ssh barb.example.edu -t bash") == ["barb.example.edu"]
    assert S.parse_ssh_login("ssh me@h -p 2222 /bin/bash -l") == ["me@h", "-p", "2222"]
    assert S.parse_ssh_login("ssh h bash -c ls") is None
    for not_a_login in ("ssh host uptime", "ssh host | cat", "ssh h; ls", "echo ssh host", "ssh -p", "ssh", "sshd h"):
        assert S.parse_ssh_login(not_a_login) is None
    assert S.ssh_host_of(["-p", "2222", "me@host"]) == "me@host"
    assert S.clean_name("me@build box!") == "me@build-box" and S.clean_name("Bash") == ""


def test_a_remote_shell_keeps_state_and_says_where_it_ran(tmp_path, box, fake_ssh):
    (fake_ssh / "srv").mkdir()
    ss, state = box(tmp_path)
    sh, err = ss.connect(["-p", "2222", "me@buildbox"])
    assert err == "" and sh.remote and ss.current == "me@buildbox" and ss.remote_host() == "me@buildbox"
    args = (fake_ssh / ".ssh_args").read_text()
    # The account's shell on the host may be tcsh or fish: it is only asked to start sh.
    assert "exec sh -c '" in args
    assert "BatchMode=yes" in args and "-T" in args and "-p 2222 me@buildbox" in args

    res, text = _run(ss, "cd srv && pwd")
    assert res.stdout.strip().endswith("/remote_home/srv") and "Ran on me@buildbox." in text
    assert "file tools work on this computer" in text
    assert state["dir"] == os.path.realpath(tmp_path)  # a remote directory is not the session's
    assert _run(ss, "pwd")[0].stdout.strip().endswith("/srv")
    assert ss.cd("..").cwd.endswith("/remote_home")

    res, text = _run(ss, "exit")
    assert "The connection to me@buildbox is closed" in text and ss.current == "local"
    assert _run(ss, "pwd")[0].stdout.strip() == os.path.realpath(tmp_path)


def test_a_timeout_on_a_remote_shell_closes_the_connection(tmp_path, box, fake_ssh):
    ss, _ = box(tmp_path)
    ss.connect(["me@buildbox"])
    res, text = _run(ss, "sleep 20", timeout=1)
    assert res.ended and text.startswith("Command error: timed out after 1 seconds")
    assert "The connection to me@buildbox is closed. The command may still be running there." in text
    assert ss.current == "local" and _run(ss, "pwd")[0].stdout.strip() == os.path.realpath(tmp_path)


def test_a_failed_connection_reports_what_ssh_said(tmp_path, box, fake_ssh):
    ss, _ = box(tmp_path)
    sh, err = ss.connect(["badhost"])
    assert sh is None and "Connection refused" in err
    assert ss.current == "local" and "badhost" not in ss.shells


# --- Through a session ---------------------------------------------------------------------


@pytest.fixture
def session(tmp_path, monkeypatch):
    (tmp_path / "proj" / "src").mkdir(parents=True)
    (tmp_path / "proj" / "src" / "note.txt").write_text("alpha\n")
    monkeypatch.chdir(tmp_path)
    _app, sess = build_embedded_session(verbose=0)
    yield sess
    sess.shells.close_all()


def _line(sess, line):
    seen = []
    res = sess.execute_line(line, emit=lambda ev: seen.append(str(ev.get("text") or "")))
    return "\n".join(x for x in seen if x.strip()) or str(res.get("output") or "")


def test_the_model_and_the_user_share_one_shell_and_file_tools_follow_it(session, tmp_path):
    tool = session._conversation_turn_deps.run_command
    assert "Now in" in tool("cd proj")
    assert session.session_cwd == os.path.realpath(tmp_path / "proj")
    # The user's ! lands in the same shell, and a relative path in a file tool resolves there.
    assert "src" in _line(session, "! ls")
    assert "alpha" in session._conversation_turn_deps.read_file("src/note.txt")
    # During a turn the tool layer asks for the directory as it is now, not as it was.
    from agentlib.tools import turn_support as ts

    tool("cd src")
    fixed = ts.apply_session_cwd_tool_params("read_file", {"path": "note.txt"}, session._conversation_turn_deps)
    assert fixed["path"] == os.path.realpath(tmp_path / "proj" / "src" / "note.txt")
    # /cd moves the shell as well.
    _line(session, "/cd ..")
    assert tool("pwd").split("\n")[1] == os.path.realpath(tmp_path / "proj")


def test_run_command_can_repeat_within_a_turn(monkeypatch):
    """``pwd`` after a ``cd``, or the tests after an edit, is not a duplicate call."""
    from tests.test_transcripts import j, run_main

    ran = []
    out = run_main(
        monkeypatch,
        ["Run the tests, fix, run them again"],
        [
            j(action="tool_call", tool="run_command", parameters={"command": "make test"}),
            j(action="tool_call", tool="run_command", parameters={"command": "make test"}),
            j(action="answer", answer="done"),
        ],
        route_web=None,
        route_after_answer=None,
        stub_run_command=lambda cmd: ran.append(cmd) or "STDOUT:\nok\nSTDERR:\n",
    )
    assert out == "done" and ran == ["make test", "make test"]


def test_ssh_typed_by_the_model_opens_a_remote_shell(session, fake_ssh):
    tool = session._conversation_turn_deps.run_command
    out = tool("ssh me@buildbox")
    assert out.startswith("Connected to me@buildbox") and "file tools still work on this computer" in out
    assert "remote_home" in tool("pwd") and "Ran on me@buildbox" in tool("true")
    assert "Working directory on me@buildbox" in _line(session, "/cd /tmp")
    listing = _line(session, "/shell")
    assert "* me@buildbox" in listing and "local" in listing
    assert "closed" in tool("exit")
    out = tool("ssh badhost")
    assert out.startswith("Command error: could not connect to badhost. ssh said:") and "Connection refused" in out
    # ssh with something to run there is an ordinary command.
    assert "Exit code" in tool("ssh me@buildbox echo hi")


def test_shell_command_manages_the_set(session, fake_ssh):
    assert "starts with the first command" in _line(session, "/shell")
    assert "now current" in _line(session, "/shell new build")
    assert "Usage" in _line(session, "/shell new")
    assert "Connected to me@buildbox" in _line(session, "/shell ssh box=me@buildbox")
    assert session.shells.current == "box"
    assert "this computer" in _line(session, "/shell use local")
    assert "No shell is named" in _line(session, "/shell use nope")
    assert "Closed 'box'" in _line(session, "/shell close box")
    assert "start clean" in _line(session, "/shell restart") or "Nothing to restart" in _line(session, "/shell restart")
    assert "unknown subcommand" in _line(session, "/shell frobnicate")
    assert "/shell ssh" in _line(session, "/shell help")


def test_the_setting_turns_it_off(session, tmp_path):
    _line(session, "/set shell_persistent off")
    tool = session._conversation_turn_deps.run_command
    tool("cd proj")
    assert session.session_cwd == os.path.realpath(tmp_path)
    assert "turned off" in _line(session, "/shell")
    assert session.shells.shells == {}


def test_a_fork_gets_its_own_shell_in_the_same_directory(session, tmp_path):
    from agentlib.embedding import fork_embedded_session

    session._conversation_turn_deps.run_command("cd proj && export ONLY_PARENT=1")
    child = fork_embedded_session(session, app=session._host_app)
    try:
        out = child._conversation_turn_deps.run_command("pwd; echo ${ONLY_PARENT:-unset}")
        assert os.path.realpath(tmp_path / "proj") in out and "unset" in out
        assert child.shells is not session.shells
    finally:
        child.shells.close_all()


def test_shells_can_be_used_from_another_thread(session):
    tool = session._conversation_turn_deps.run_command
    tool("export FROM_MAIN=1")
    box = {}
    t = threading.Thread(target=lambda: box.update(out=tool("echo $FROM_MAIN")))
    t.start()
    t.join(30)
    assert "STDOUT:\n1\n" in box["out"]


def test_a_password_login_opens_a_shell_that_stays_open(session, fake_ssh):
    tool = session._tool_run_command
    # Without the password the model is told what to do next, not left to improvise.
    out = tool("ssh pwhost")
    assert "could not connect to pwhost" in out and "run the same ssh command again with it in password" in out
    assert "The password was not accepted" in tool("ssh pwhost", password="wrong")
    assert tool("ssh pwhost", password="secret").startswith("Connected to pwhost")
    args = (fake_ssh / ".ssh_args").read_text()
    assert "BatchMode" not in args and "NumberOfPasswordPrompts=1" in args and "secret" not in args
    # The connection is the same one from command to command.
    first = session.shells.current_shell()
    tool("export KEPT=yes")
    assert "yes" in tool("echo $KEPT")
    assert session.shells.current_shell() is first and first.remote and first.alive


def test_sshpass_typed_by_the_model_becomes_a_password_login(session, fake_ssh):
    assert S.split_ssh_password("sshpass -p 'a b' ssh me@h") == ("ssh me@h", "a b")
    assert S.split_ssh_password("sshpass -psecret ssh -p 22 me@h") == ("ssh -p 22 me@h", "secret")
    for untouched in ("sshpass -p x ssh h uptime", "ssh h", "sshpass -f file ssh h", "sshpass -p x scp a h:"):
        assert S.split_ssh_password(untouched) == (untouched, "")
    assert session._tool_run_command("sshpass -p secret ssh pwhost").startswith("Connected to pwhost")
    assert session.shells.remote_host() == "pwhost"


def test_shell_ssh_takes_a_password(session, fake_ssh):
    shell_cmd = _line
    out = shell_cmd(session, "/shell ssh pwhost")
    assert "/shell ssh --password PASSWORD pwhost" in out
    assert "Connected to pwhost" in shell_cmd(session, "/shell ssh --password secret box=pwhost")
    assert session.shells.current == "box"
    assert "Connected to pwhost" in shell_cmd(session, "/shell restart")  # logs in again with the same password
