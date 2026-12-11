from __future__ import annotations

import sys
from pathlib import Path

# Make `import agent` work when running pytest from the project root.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pytest


@pytest.fixture(autouse=True)
def _tests_behave_as_if_not_sandboxed(monkeypatch):
    """The suite can be run inside ``--sandbox``; what it asserts must not depend on that."""
    monkeypatch.delenv("AGENT_SANDBOX", raising=False)
    monkeypatch.delenv("AGENT_SANDBOX_ROOT", raising=False)


@pytest.fixture(autouse=True)
def _no_real_model_server_lookups(request, monkeypatch, tmp_path_factory):
    """Tests never read this computer's omlx settings or ask a real server for its models."""
    if request.module.__name__.rsplit(".", 1)[-1] == "test_openai_compat":
        yield
        return
    from agentlib.llm import openai_compat

    monkeypatch.setattr(openai_compat, "OMLX_SETTINGS_PATH", str(tmp_path_factory.getbasetemp() / "no-omlx.json"))
    monkeypatch.setattr(openai_compat, "list_models", lambda *a, **k: [])
    yield


@pytest.fixture(autouse=True)
def _isolate_os_clipboard(request, monkeypatch):
    """Never let a test read or write the developer's real OS clipboard.

    ``tests/test_clipboard_io.py`` exercises the platform backends with a mocked
    ``subprocess.run`` and is left alone.
    """
    if request.module.__name__.rsplit(".", 1)[-1] == "test_clipboard_io":
        yield
        return
    from agentlib import clipboard_io

    box = {"text": ""}

    def _read() -> str:
        return box["text"]

    def _write(text: str) -> None:
        box["text"] = text

    for name in ("_darwin_clipboard_read", "_windows_clipboard_read", "_linux_clipboard_read"):
        monkeypatch.setattr(clipboard_io, name, _read)
    for name in ("_darwin_clipboard_write", "_windows_clipboard_write", "_linux_clipboard_write"):
        monkeypatch.setattr(clipboard_io, name, _write)
    yield
