"""--sandbox: the agent starts itself again under sandbox-exec, limited to the project directory."""

import os
import subprocess
import sys
import uuid

import pytest

from agentlib import sandbox


def test_flags_are_taken_out_of_the_arguments():
    rest, choice, extra = sandbox.pop_flags(["-v", "--sandbox", "--sandbox-allow", "/data", "hello", "--sandbox-allow=/more"])
    assert rest == ["-v", "hello"] and choice is True and extra == ["/data", "/more"]
    assert sandbox.pop_flags(["--no-sandbox", "x"]) == (["x"], False, [])
    assert sandbox.pop_flags(["x"]) == (["x"], None, [])


def test_the_rules_allow_changes_only_in_the_project_and_the_agents_own_files(tmp_path):
    proj = tmp_path / "proj with \"quote\""
    proj.mkdir()
    home = os.path.realpath(os.path.expanduser("~"))
    text = sandbox.profile_text(str(proj), prefs_path="~/.agent.json", extra=["/data/shared"], history_path="~/.agent_repl_history")
    assert "(deny file-write*)" in text and "(allow default)" in text
    assert "(deny network" not in text  # ssh, curl and web search keep working
    assert "(deny appleevent-send)" in text
    assert f'(subpath "{os.path.realpath(proj)}")'.replace('"quote"', '\\"quote\\"') in text
    assert '(subpath "/data/shared")' in text and '(subpath "/private/tmp")' in text
    assert f'(literal "{home}/.agent.json")' in text
    assert "known_hosts" in text and "agent_repl_history" in text
    # Nothing else under the home directory is writable.
    assert f'(subpath "{home}")' not in text and f'(subpath "{home}/.ssh")' not in text


def test_a_sandbox_rooted_at_home_is_refused(monkeypatch, tmp_path):
    assert "home directory" in sandbox.refusal("~")
    assert "home directory" in sandbox.refusal("/")
    assert sandbox.refusal(str(tmp_path)) == ""
    monkeypatch.delenv(sandbox.ENV_ACTIVE, raising=False)
    monkeypatch.setattr(sandbox, "supported", lambda: True)
    monkeypatch.chdir(os.path.expanduser("~"))
    with pytest.raises(SystemExit) as e:
        sandbox.enter_if_wanted(True, setting_on=False, program_argv=["x"], prefs_path="~/.agent.json")
    assert "Start the agent in a project directory" in str(e.value)


def test_it_is_entered_by_flag_or_setting_and_only_once(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(sandbox, "supported", lambda: True)
    monkeypatch.setattr(os, "execve", lambda path, argv, env: ran.append((path, argv, env)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(sandbox.ENV_ACTIVE, raising=False)
    kw = dict(program_argv=["python", "agent.py", "hi"], prefs_path="~/.agent.json")

    assert sandbox.enter_if_wanted(None, setting_on=False, **kw) == "" and not ran
    assert sandbox.enter_if_wanted(False, setting_on=True, **kw) == "" and not ran  # --no-sandbox wins
    sandbox.enter_if_wanted(None, setting_on=True, **kw)
    sandbox.enter_if_wanted(True, setting_on=False, **kw)
    assert len(ran) == 2
    path, argv, env = ran[-1]
    assert path == sandbox.SANDBOX_EXEC and argv[:2] == [path, "-f"] and argv[3:] == ["python", "agent.py", "hi"]
    assert env[sandbox.ENV_ACTIVE] == "1" and env[sandbox.ENV_ROOT] == os.path.realpath(tmp_path)

    monkeypatch.setenv(sandbox.ENV_ACTIVE, "1")  # already inside: do not start again
    sandbox.enter_if_wanted(True, setting_on=True, **kw)
    assert len(ran) == 2
    # Called from code or a test, never the real command line: no restart.
    monkeypatch.delenv(sandbox.ENV_ACTIVE)
    sandbox.enter_if_wanted(True, setting_on=True, may_exec=False, **kw)
    assert len(ran) == 2
    monkeypatch.setattr(sandbox, "supported", lambda: False)
    assert "only available on macOS" in sandbox.enter_if_wanted(True, setting_on=False, **kw)


def test_a_refused_write_is_explained_to_the_model(monkeypatch):
    refused = "STDERR:\nrm: /Users/me/notes.txt: Operation not permitted\nExit code: 1 (failed)"
    monkeypatch.delenv(sandbox.ENV_ACTIVE, raising=False)
    assert sandbox.note_for(refused) == refused
    monkeypatch.setenv(sandbox.ENV_ACTIVE, "1")
    monkeypatch.setenv(sandbox.ENV_ROOT, "/work/proj")
    noted = sandbox.note_for(refused)
    assert noted.startswith(refused) and "files can be changed only inside /work/proj" in noted
    assert sandbox.note_for(noted) == noted and sandbox.note_for("all fine") == "all fine"
    assert "Sandbox: on" in sandbox.status_line()


@pytest.mark.skipif(
    not sandbox.supported() or sandbox.active(), reason="needs macOS sandbox-exec, and to be outside a sandbox itself"
)
def test_the_kernel_enforces_it_on_child_processes_too(tmp_path):
    """The real thing: rm and a Python child cannot touch a file outside the project."""
    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / "keep.txt").write_text("project file")
    # Temporary directories are writable by design, so the file to protect must be elsewhere.
    outside = os.path.join(os.path.realpath(os.path.expanduser("~")), f".agent-sandbox-test-{uuid.uuid4().hex}")
    with open(outside, "w") as f:
        f.write("precious")
    try:
        def run(script):
            cmd = sandbox.command(str(proj), ["/bin/sh", "-c", script], prefs_path="~/.agent.json")
            return subprocess.run(cmd, cwd=str(proj), capture_output=True, text=True, timeout=30)

        r = run(f"rm -rf {outside}; echo rm=$?")
        assert "Operation not permitted" in r.stderr and os.path.isfile(outside)
        r = run(f"{sys.executable} -c \"import os; os.remove('{outside}')\"")
        assert "Operation not permitted" in r.stderr and open(outside).read() == "precious"
        r = run(f"echo overwritten > {outside}")
        assert open(outside).read() == "precious"
        # Inside the project, work goes on as usual.
        r = run("echo new > made.txt && rm keep.txt && ls")
        assert r.returncode == 0 and r.stdout.split() == ["made.txt"]
        assert open(outside).read() == "precious"  # readable throughout
    finally:
        os.remove(outside)


def test_the_tui_top_bar_says_when_it_is_sandboxed(monkeypatch, tmp_path):
    import asyncio

    import agent_tui

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(sandbox.ENV_ACTIVE, "1")
    monkeypatch.setenv(sandbox.ENV_ROOT, str(tmp_path))

    async def run():
        app = agent_tui.AgentTuiApp(agent_specs=["main"])
        async with app.run_test() as pilot:
            await pilot.pause()
            assert app.sub_title.endswith("sandbox")

    asyncio.run(run())
