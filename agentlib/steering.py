"""Notes the user adds while the model is working on a request.

A note is put into the conversation as a user message just before the model's next step, so
the model reads it with the results of the tools it has just called. It opens with
:data:`STEER_MARK`, which says what it is to the model and tells the rest of the agent that
this user message continues the request in hand and does not start a new one.
"""

from __future__ import annotations

from typing import Iterable

STEER_MARK = "[The user adds this while you are working]"
_CLOSE = "Carry on with the task with this in mind."


def steer_message(notes: Iterable[str]) -> dict:
    text = "\n\n".join(str(n).strip() for n in notes if str(n).strip())
    return {"role": "user", "content": f"{STEER_MARK}\n{text}\n\n{_CLOSE}"}


def is_steer_message(message: object) -> bool:
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    content = message.get("content")
    return isinstance(content, str) and content.startswith(STEER_MARK)


def note_text(message: dict) -> str:
    """What the user typed, from a message made by :func:`steer_message`."""
    body = str(message.get("content") or "")[len(STEER_MARK):].strip()
    if body.endswith(_CLOSE):
        body = body[: -len(_CLOSE)].strip()
    return body
