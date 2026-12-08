"""Main stdin loop for interactive REPL sessions."""

from __future__ import annotations

from typing import Any, Callable, Optional

from agentlib.repl.io import read_repl_lines_until_balanced_triple_double_quotes
from agentlib.session import AgentSession


def print_line_result(res: dict) -> None:
    """Print what one executed line produced, the way the REPL shows it."""
    out = res.get("output") or ""
    if out:
        print(out)
    pref = res.get("prefill_prompt")
    if isinstance(pref, str) and pref.strip():
        print(pref)
    if res.get("type") == "turn":
        from agentlib.sink import print_turn_final_answer

        ans = res.get("answer")
        if isinstance(ans, str) and ans.strip():
            print_turn_final_answer(ans)
        print()  # blank line between the turn and the next prompt


def run_interactive_repl_loop(
    session: AgentSession,
    *,
    install_readline: Callable[[], None],
    repl_read_line: Callable[..., Any],
    flush_repl_history: Callable[[], None],
    agent_progress: Callable[[str], None],
    prompt: object = "> ",
    max_input_bytes: int,
    repl_commit_input_history: Optional[Callable[[str], None]] = None,
) -> None:
    install_readline()
    print("Interactive mode. Type /help for commands.")
    from agentlib import sandbox

    if sandbox.active():
        print(sandbox.status_line())
    while True:
        try:
            block = read_repl_lines_until_balanced_triple_double_quotes(
                repl_read_line,
                first_prompt=prompt() if callable(prompt) else prompt,
                continuation_prompt="... ",
                max_bytes=max_input_bytes,
                repl_commit_history=repl_commit_input_history,
            )
        except EOFError:
            print()
            break
        except KeyboardInterrupt:
            print("\n[Cancelled]\n")
            continue
        except ValueError as e:
            print(f"\n{e}\n", flush=True)
            continue
        s = block.strip()
        if not s:
            continue
        try:
            res = session.execute_line(s)
        except KeyboardInterrupt:
            agent_progress("Cancelled current request (Ctrl-C).")
            print("\n[Cancelled]\n")
            continue
        if res.get("quit"):
            break
        print_line_result(res)

    flush_repl_history()
