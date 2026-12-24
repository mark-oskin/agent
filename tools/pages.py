"""Pages tool: the model publishes a web page or small app it wrote, in the web chat (``agent_http``).

The toolset is switched on by ``agent_http`` for each chat; anywhere else there is nothing to
publish to, and the tool says so.
"""

from __future__ import annotations


def publish_page(params: dict) -> str:
    from agentlib.session_context import current_session

    host = getattr(current_session(), "page_host", None)
    if host is None:
        return "publish_page error: pages can only be published from the web chat (agent_http)."
    p = params or {}
    folder = ""
    for k in ("folder", "path", "file", "dir", "directory", "name"):
        if str(p.get(k) or "").strip():
            folder = str(p[k]).strip()
            break
    if not folder:
        return "publish_page error: give the folder the page is in, for example publish_page(folder=\"quiz\")."
    return host(folder, str(p.get("title") or "").strip())


TOOLSET = {
    "name": "pages",
    "description": "Publish a web page or small app the model wrote, so the user can open it at a link.",
    "triggers": [],
    "tools": [
        {
            "id": "publish_page",
            "description": (
                "Put a web page or app you have written at a link the user can open and send to others. "
                "Use it when the user asks for an app, a page, a game, a quiz or anything to open on a "
                "phone. First write the page with write_file as FOLDER/index.html, for example "
                "quiz/index.html; then call publish_page(folder=\"quiz\", title=\"Spelling quiz\") and "
                "give the user the link it returns. After you change the files, call it again: the link "
                "stays the same.\n"
                "How to write the page: one complete HTML file with its CSS and JavaScript inside it, no "
                "outside libraries or fonts; made for a phone first (include <meta name=\"viewport\" "
                "content=\"width=device-width, initial-scale=1\">, large buttons, text of 16px or more) and "
                "fine on a computer; a <title>. A picture the user sent is saved as uploads/NAME.jpg: show "
                "it in the page with <img src=\"uploads/NAME.jpg\">. Other pictures: an https address, "
                "or draw with CSS, SVG or emoji.\n"
                "The page cannot use localStorage or cookies. To keep data and to ask the assistant from "
                "inside the page, add <script src=\"/p/agent.js\"></script> and use: "
                "await agent.save(\"key\", value) and await agent.load(\"key\") (value is any JSON; it is "
                "shared by everyone who opens the page); await agent.ask(\"question\") returns the "
                "assistant's answer as text and can take a minute, so show a waiting message; it can "
                "search the web. await agent.askJSON(\"question\") returns parsed JSON."
            ),
            "aliases": ("publish", "publish_app", "publish_site", "share_page"),
            "parameters_schema": {
                "type": "object",
                "properties": {
                    "folder": {"type": "string", "description": "The folder that holds index.html, such as quiz."},
                    "title": {"type": "string", "description": "A short name for the page."},
                },
                "required": ["folder"],
            },
            "handler": publish_page,
            "returns": "The page's link, or why it could not be published.",
        }
    ],
}
