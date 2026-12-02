import shutil
import subprocess
import tempfile
from typing import Optional


def _as_bool(v: object) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y", "on")
    return bool(v)


def run_applescript(params: dict) -> str:
    """
    Run arbitrary AppleScript via macOS `osascript`.

    This tool has side effects by design: the script can automate apps, modify files, etc.
    """
    p = params or {}
    script = str(p.get("script") or "").strip()
    if not script:
        return "AppleScript tool error: missing required parameter: script"

    echo_script = _as_bool(p.get("echo_script", False))
    use_temp_file = _as_bool(p.get("use_temp_file", False))

    timeout_ms: Optional[int]
    try:
        timeout_ms = int(p.get("timeout_ms")) if p.get("timeout_ms") is not None else 20_000
    except (TypeError, ValueError):
        timeout_ms = 20_000
    timeout_s = max(1, timeout_ms) / 1000.0

    exe = shutil.which("osascript")
    if not exe:
        return "AppleScript tool error: osascript not found (this tool requires macOS)."

    try:
        cmd: list[str]
        tmp_path = None
        if use_temp_file:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".applescript", delete=False) as f:
                tmp_path = f.name
                f.write(script)
            cmd = [exe, tmp_path]
        else:
            cmd = [exe, "-e", script]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        return f"AppleScript tool error: timed out after {timeout_ms}ms"
    except Exception as e:
        return f"AppleScript tool error: {type(e).__name__}: {e}"
    finally:
        if use_temp_file and tmp_path:
            try:
                import os

                os.unlink(tmp_path)
            except Exception:
                pass

    out = (r.stdout or "").rstrip()
    err = (r.stderr or "").rstrip()
    lines: list[str] = []
    if use_temp_file:
        lines.append("COMMAND: osascript <tempfile.applescript>")
    else:
        lines.append("COMMAND: osascript -e <script>")
    if echo_script:
        lines.append("SCRIPT:\n" + script)
    if out:
        lines.append("STDOUT:\n" + out)
    if err:
        lines.append("STDERR:\n" + err)
    if not out and not err:
        lines.append("(no output)")
    lines.append(f"Exit code: {r.returncode} ({'success' if r.returncode == 0 else 'failed'})")
    return "\n".join(lines)


TOOLSET = {
    "name": "applescript",
    "description": "Control macOS apps by running AppleScript.",
    "triggers": [
        "applescript",
        "osascript",
        "safari",
        "mail",
        "messages",
        "finder",
        "system events",
    ],
    "tools": [
        {
            "id": "run_applescript",
            "description": (
                "Run AppleScript on this Mac to control apps (Finder, Mail, Calendar, Safari and others). "
                "It really performs the actions in the script. "
                "For a clock time on a given day, take current date into a variable and set its hours, "
                "minutes and seconds; do not add hours to current date."
            ),
            "aliases": ("applescript", "osascript", "run applescript"),
            "parameters_schema": {
                "type": "object",
                "properties": {
                    "script": {"type": "string", "description": "The AppleScript source to run."},
                    "timeout_ms": {
                        "type": "integer",
                        "description": "Stop the script after this many milliseconds. Default 20000.",
                    },
                    "use_temp_file": {
                        "type": "boolean",
                        "description": "true: run from a file so errors report line numbers. Default false.",
                    },
                    "echo_script": {
                        "type": "boolean",
                        "description": "true: include the script in the result. Default false.",
                    },
                },
                "required": ["script"],
                "additionalProperties": True,
            },
            "returns": "The script's output and errors, ending with: Exit code: N (success or failed).",
            "handler": run_applescript,
        }
    ],
}
