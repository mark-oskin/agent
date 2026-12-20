"""Run one eval case in this process and print the result as one JSON line.

The runner starts a fresh process per run (``python -m evals.worker``) so that every run has
its own work directory, prefs and patches, and so that a run that hangs can simply be killed
(which also drops the connection to the model server and stops the generation).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import replace
from typing import List
from urllib.parse import urlparse

RESULT_PREFIX = "EVAL_RESULT "


def install_fake_web(web) -> None:
    """Serve ``web`` to the agent's web tools; nothing outside this machine is contacted."""
    import requests

    from agentlib.tools import websearch

    def fake_search(query, params=None, *, settings=None, fetch_page=None):  # noqa: ARG001
        rows = [f"- {title}\n  {url}\n  {snippet}" for title, url, snippet in web.results]
        return "[Web results]\n" + "\n".join(rows)

    class _Response:
        def __init__(self, url: str, body: str, status: int) -> None:
            self.url = url
            self.text = body
            self.content = body.encode("utf-8")
            self.status_code = status
            self.headers = {"Content-Type": "text/html; charset=utf-8"}

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise requests.HTTPError(f"HTTP {self.status_code}")

    real_get = requests.get

    def fake_get(url, *args, **kwargs):
        host = (urlparse(str(url)).hostname or "").lower()
        if host in ("localhost", "127.0.0.1", "::1"):
            return real_get(url, *args, **kwargs)  # the model server
        body = web.pages.get(str(url).rstrip("/")) or web.pages.get(str(url))
        if body is None:
            return _Response(str(url), "Not found", 404)
        return _Response(str(url), body, 200)

    websearch.search_web = fake_search
    requests.get = fake_get


def _overrides() -> dict:
    """Agent settings given with ``--set KEY=VALUE`` (``evals/__main__.py``), for every run."""
    out = {}
    for item in json.loads(os.environ.get("EVALS_AGENT_SET") or "[]"):
        key, _, value = str(item).partition("=")
        low = value.strip().lower()
        out[key.strip()] = True if low in ("true", "on") else False if low in ("false", "off") else int(low) if low.isdigit() else value.strip()
    return out


def prefs_for(model: str, mode: str) -> dict:
    """The prefs a run uses: an Ollama model tag, or ``hosted:NAME`` for a model on the
    hosted server set up in ``~/.agent.json`` (its address and thinking setting are kept).
    ``--set`` settings are laid over either."""
    if not model.startswith("hosted:"):
        return {"ollama": {"model": model}, "agent": {"tool_call_mode": mode, **_overrides()}}
    with open(os.path.expanduser("~/.agent.json"), "r", encoding="utf-8") as f:
        user = json.load(f)
    llm = dict(user.get("primary_llm") or {})
    if llm.get("backend") != "hosted":
        raise SystemExit("hosted: needs a hosted primary_llm in ~/.agent.json")
    llm["model"] = model[len("hosted:") :] or llm.get("model")
    agent = {k: v for k, v in (user.get("agent") or {}).items() if k in ("thinking", "hosted_api", "hosted_context_tokens")}
    agent["tool_call_mode"] = mode
    agent.update(_overrides())
    out = {"primary_llm": llm, "agent": agent}
    if "version" in user:
        out["version"] = user["version"]
    return out


def run_case(case, *, model: str, mode: str, workdir: str) -> dict:
    from evals.framework import Run, evaluate

    for rel, content in case.files.items():
        path = os.path.join(workdir, rel)
        os.makedirs(os.path.dirname(path) or workdir, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
    os.chdir(workdir)

    prefs_dir = tempfile.mkdtemp(prefix="eval-prefs-")
    prefs_path = os.path.join(prefs_dir, "agent.json")
    with open(prefs_path, "w", encoding="utf-8") as f:
        json.dump(prefs_for(model, mode), f)

    from agentlib import build_embedded_session, prefs

    prefs.set_agent_prefs_path_override(prefs_path)
    if case.web is not None:
        install_fake_web(case.web)
    _app, session = build_embedded_session(verbose=0)
    for name in case.toolsets:
        session.execute_line(f"/tools enable {name}")
    site_url = ""
    if case.site:
        from evals import browser_site

        _server, site_url = browser_site.start()

    run = Run(workdir=workdir)

    # Every tool call passes through this hook exactly once, with the tool's id.
    deps = session._conversation_turn_deps
    real_merge = deps.merge_tool_param_aliases

    def recording_merge(tool, params):
        run.tools.append(str(tool))
        return real_merge(tool, params)

    session._conversation_turn_deps = replace(deps, merge_tool_param_aliases=recording_merge)

    def emit(ev: dict) -> None:
        if ev.get("type") != "gen_rate":
            run.events.append(dict(ev))

    t0 = time.time()
    for prompt in case.prompts:
        res = session.execute_line(prompt.replace("{site}", site_url), emit=emit)
        ans = res.get("answer") if isinstance(res, dict) else None
        run.answers.append(ans if isinstance(ans, str) else "")
        run.answered.append(bool(isinstance(res, dict) and res.get("answered")))
    seconds = time.time() - t0

    failures: List[str] = evaluate(case, run)
    return {
        "case": case.id,
        "passed": not failures,
        "failures": failures,
        "seconds": round(seconds, 1),
        "tools": run.tools,
        "answers": [a[:2000] for a in run.answers],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("case")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", default="native", choices=("native", "json"))
    ap.add_argument("--keep", action="store_true", help="keep the work directory and print its path")
    args = ap.parse_args(argv)

    from evals.cases import BY_ID

    case = BY_ID[args.case]
    workdir = tempfile.mkdtemp(prefix=f"eval-{case.id}-")
    try:
        result = run_case(case, model=args.model, mode=args.mode, workdir=workdir)
    finally:
        os.chdir(tempfile.gettempdir())
        if args.keep:
            print(f"work directory kept: {workdir}", file=sys.stderr)
        else:
            import shutil

            shutil.rmtree(workdir, ignore_errors=True)
    print(RESULT_PREFIX + json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
