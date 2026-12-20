"""Turn a fetched HTML page into text a model can read, and cut long pages to what matters.

Two steps:

- ``html_to_text`` keeps the page's structure: headings, paragraphs, list items and table rows
  each get their own line. It reads the whole content area. The "main article" guess of
  readability is used only when it keeps most of the page, because on long reference pages
  it tends to return one section and drop the rest (including the summary at the top).
- ``select_passages`` fits a long page into a character budget by keeping the opening and the
  blocks that match what the caller is looking for, instead of only the first N characters.

``page_report`` combines them and says so plainly when a page had almost no readable text or
was cut.
"""

from __future__ import annotations

import html as html_module
import math
import re
from typing import List, Optional, Tuple

_DROP_TAGS = (
    "script", "style", "noscript", "template", "svg", "canvas", "iframe", "form", "button",
    "nav", "footer", "aside", "header",
)
# Page furniture that is marked by class/id/role rather than by tag.
_DROP_XPATH = (
    "//*[@role='navigation' or @role='banner' or @role='contentinfo' or @role='search']"
    "|//*[@aria-hidden='true']"
    "|//*[contains(concat(' ', normalize-space(@class), ' '), ' navbox ')]"
    "|//*[contains(concat(' ', normalize-space(@class), ' '), ' reflist ')]"
    "|//*[contains(concat(' ', normalize-space(@class), ' '), ' references ')]"
    "|//*[contains(concat(' ', normalize-space(@class), ' '), ' mw-editsection ')]"
    "|//*[contains(concat(' ', normalize-space(@class), ' '), ' noprint ')]"
    "|//sup[contains(concat(' ', normalize-space(@class), ' '), ' reference ')]"
)
_CONTENT_ROOT_XPATHS = (
    "//*[@id='mw-content-text']",
    "//main",
    "//*[@role='main']",
    "//article",
    "//*[@id='content']",
    "//body",
)
_BLOCK_TAGS = {
    "p", "div", "section", "article", "main", "blockquote", "pre", "figure", "figcaption",
    "ul", "ol", "dl", "dt", "dd", "table", "thead", "tbody", "tfoot", "caption", "address",
    "details", "summary", "hr",
}
_HEADING_TAGS = {"h1": "#", "h2": "##", "h3": "###", "h4": "####", "h5": "####", "h6": "####"}

# A page whose HTML is this large but yields this little text is drawn by JavaScript.
_THIN_TEXT_CHARS = 600
_THIN_HTML_CHARS = 20000
# readability's pick is trusted when it keeps at least this share of the content area.
_READABILITY_MIN_SHARE = 0.5

_STOPWORDS = frozenset(
    """a about after all also an and any are as at be been but by can did do does for from had has
    have how if in into is it its more most not of on or other our out over than that the their
    them then there these they this to was were what when where which who why will with would
    you your sure really please tell me give show know""".split()
)


def _squash(s: str) -> str:
    return re.sub(r"[ \t\r\f\v ]+", " ", s or "").strip()


def _render(node, out: List[str]) -> None:
    """Append text for ``node`` to ``out``; block boundaries become newlines."""
    tag = node.tag if isinstance(node.tag, str) else ""
    if not tag:
        return  # comment / processing instruction
    tag = tag.lower()

    if tag == "br":
        out.append("\n")
    elif tag in _HEADING_TAGS:
        text = _squash(node.text_content())
        if text:
            out.append(f"\n\n{_HEADING_TAGS[tag]} {text}\n\n")
        if node.tail:
            out.append(node.tail)
        return
    elif tag == "tr":
        cells = [_squash(c.text_content()) for c in node if isinstance(c.tag, str) and c.tag.lower() in ("td", "th")]
        cells = [c for c in cells if c]
        if cells:
            out.append("\n" + " | ".join(cells) + "\n")
        if node.tail:
            out.append(node.tail)
        return
    elif tag == "li":
        out.append("\n- ")
    elif tag in _BLOCK_TAGS:
        out.append("\n\n")

    if node.text:
        out.append(node.text)
    for child in node:
        _render(child, out)
    if tag in _BLOCK_TAGS or tag == "li":
        out.append("\n\n" if tag != "li" else "\n")
    if node.tail:
        out.append(node.tail)


def _tidy(text: str) -> str:
    lines = [_squash(ln) for ln in text.split("\n")]
    out: List[str] = []
    for ln in lines:
        if ln in ("-", "|"):
            continue
        if not ln and (not out or not out[-1]):
            continue
        out.append(ln)
    return "\n".join(out).strip()


def _structured_text(root) -> str:
    out: List[str] = []
    _render(root, out)
    return _tidy("".join(out))


def _title_of(html_text: str) -> str:
    m = re.search(r"(?is)<title[^>]*>(.*?)</title>", html_text)
    return html_module.unescape(_squash(m.group(1))) if m else ""


def html_to_text(html_text: str) -> Tuple[str, str]:
    """Return ``(title, text)`` for an HTML document, keeping block structure."""
    body = str(html_text or "")
    if not body.strip():
        return "", ""
    title = _title_of(body)
    try:
        import lxml.html  # type: ignore[import-not-found]

        doc = lxml.html.fromstring(body)
    except Exception:
        return title, _squash(re.sub(r"<[^>]*>", " ", body))

    root = None
    for xp in _CONTENT_ROOT_XPATHS:
        found = doc.xpath(xp)
        if found:
            root = found[0]
            break
    if root is None:
        root = doc
    for el in list(root.iter(*_DROP_TAGS)) + list(root.xpath("." + _DROP_XPATH.replace("|//", "|.//"))):
        if el is root:
            continue
        parent = el.getparent()
        if parent is not None:
            el.drop_tree()
    full = _structured_text(root)

    # Prefer readability's article when it is most of the page (it sheds menus and sidebars
    # on news sites); otherwise it has dropped real content, so keep the whole content area.
    try:
        from readability import Document  # type: ignore[import-not-found]

        rd = Document(body)
        if not title:
            title = _squash(rd.short_title() or "")
        article = _structured_text(lxml.html.fromstring(rd.summary(html_partial=True) or "<div/>"))
        if article and len(article) >= _READABILITY_MIN_SHARE * len(full):
            return title, article
    except Exception:
        pass
    return title, full


def _query_terms(query: str) -> List[str]:
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]+", (query or "").lower())
    seen: List[str] = []
    for w in words:
        if w in _STOPWORDS or (len(w) < 3 and not w.isdigit()) or w in seen:
            continue
        seen.append(w)
    return seen


def _blocks(text: str, max_block: int = 1500) -> List[str]:
    """Split on blank lines; long blocks (big tables) are split further on line breaks."""
    out: List[str] = []
    for blk in re.split(r"\n\s*\n", text):
        blk = blk.strip()
        if not blk:
            continue
        if len(blk) <= max_block:
            out.append(blk)
            continue
        lines = blk.split("\n")
        head = lines[0] if " | " in lines[0] else ""  # table header row, repeated per piece
        cur: List[str] = []
        size = 0
        for ln in lines:
            if len(ln) > max_block:
                ln = ln[: max_block - 1] + "…"
            if cur and size + len(ln) > max_block:
                out.append("\n".join(cur))
                cur, size = ([head], len(head)) if head and ln != head else ([], 0)
            cur.append(ln)
            size += len(ln) + 1
        if cur:
            out.append("\n".join(cur))
    return out


def select_passages(text: str, query: str, max_chars: int) -> Tuple[str, bool]:
    """Fit ``text`` into ``max_chars``. Returns ``(excerpt, was_cut)``.

    The opening of the page is always kept (about a quarter of the budget). The rest of the
    budget goes to the blocks that best match ``query``, shown in page order under their
    section heading, with ``[...]`` where text was left out. Without a query, or when nothing
    matches, the excerpt is simply the start of the page.
    """
    text = (text or "").strip()
    max_chars = max(200, int(max_chars))
    if len(text) <= max_chars:
        return text, False
    blocks = _blocks(text)
    terms = _query_terms(query)

    def head_only() -> str:
        return text[: max_chars - 1].rstrip() + "…"

    if not terms:
        return head_only(), True

    lowered = [b.lower() for b in blocks]
    n = len(blocks)
    scores = [0.0] * n
    for t in terms:
        pat = re.compile(r"(?<![a-z0-9])" + re.escape(t))
        hits = [len(pat.findall(lb)) for lb in lowered]
        df = sum(1 for h in hits if h)
        if not df:
            continue
        idf = math.log(1.0 + n / df)
        for i, h in enumerate(hits):
            if h:
                scores[i] += idf * (1.0 + math.log(h))
    if not any(scores):
        return head_only(), True

    heading_of: List[Optional[int]] = []
    last_heading: Optional[int] = None
    for i, b in enumerate(blocks):
        if b.startswith("#"):
            last_heading = i
        heading_of.append(last_heading)

    chosen: set = set()
    used = 0
    lead_budget = max_chars // 4
    for i, b in enumerate(blocks):  # the opening
        if used + len(b) + 2 > lead_budget:
            break
        chosen.add(i)
        used += len(b) + 2
    # Leave room for the "[...]" gap markers.
    budget = max_chars - 8 * 12
    for i in sorted(range(n), key=lambda k: (-scores[k], k)):
        if scores[i] <= 0:
            break
        if i in chosen:
            continue
        extra = [i]
        h = heading_of[i]
        if h is not None and h not in chosen and h != i:
            extra.append(h)
        cost = sum(len(blocks[k]) + 2 for k in extra)
        if used + cost > budget:
            continue
        chosen.update(extra)
        used += cost

    # Room left over goes to what follows the chosen blocks, a block at a time: a heading
    # that matched is of no use without the text under it, and a fuller excerpt saves a
    # second fetch.
    grew = True
    while grew:
        grew = False
        for i in range(1, n):
            if i not in chosen and (i - 1) in chosen and used + len(blocks[i]) + 2 <= budget:
                chosen.add(i)
                used += len(blocks[i]) + 2
                grew = True

    parts: List[str] = []
    prev = -1
    for i in sorted(chosen):
        if i != prev + 1:
            parts.append("[...]")
        parts.append(blocks[i])
        prev = i
    if prev != n - 1:
        parts.append("[...]")
    return "\n\n".join(parts)[:max_chars], True


def split_parts(text: str, max_chars: int) -> List[str]:
    """``text`` in order, as parts of at most ``max_chars``, broken between blocks."""
    max_chars = max(200, int(max_chars))
    parts: List[str] = []
    cur = ""
    for blk in _blocks((text or "").strip(), max_block=max_chars):
        while len(blk) > max_chars:  # one line longer than a part
            if cur:
                parts.append(cur)
                cur = ""
            parts.append(blk[:max_chars])
            blk = blk[max_chars:]
        if cur and len(cur) + 2 + len(blk) > max_chars:
            parts.append(cur)
            cur = blk
        else:
            cur = f"{cur}\n\n{blk}" if cur else blk
    if cur:
        parts.append(cur)
    return parts or [""]


def part_of(text: str, part: int, max_chars: int) -> str:
    """Part ``part`` (from 1) of ``text`` read in order, with a note saying where it stands."""
    parts = split_parts(text, max_chars)
    n = len(parts)
    if n == 1:
        return parts[0] + ("\n\n[This is the whole page; it has no other parts.]" if part > 1 else "")
    if part > n:
        return f"[This page has {n} parts; there is no part {part}.]"
    note = f"[Part {part} of {n} of this page ({len(text)} characters in all)."
    note += f" For the next, call fetch_page with the same url and part={part + 1}.]" if part < n else " This is the last part.]"
    return parts[part - 1] + "\n\n" + note


def cut_note(text: str, shown: int, max_chars: int, what: str = "") -> str:
    """What a reader of a cut page or document is told: how much is shown and how to read the rest."""
    n = len(split_parts(text, max_chars))
    return (
        f"showing {shown} of {len(text)} characters{f' ({what})' if what else ''}. "
        f"To read all of it in order, give the same url with part=1, then part=2 and so on "
        f"(it has {n} parts)."
    )


def page_report(html_text: str, *, find: str = "", max_chars: int = 8000, part: int = 0) -> Tuple[str, str]:
    """``(title, body)`` for a fetched page: its text, cut to ``max_chars`` around ``find``,
    or, with ``part``, that part of it read in order.

    The body ends with a bracketed note when the page had almost no text or was cut, so the
    reader knows what it is and is not looking at.
    """
    title, text = html_to_text(html_text)
    total = len(text)
    if part > 0:
        return title, part_of(text, part, max_chars)
    if total < _THIN_TEXT_CHARS and len(html_text or "") > _THIN_HTML_CHARS:
        note = (
            "[This page has almost no readable text: its content is probably drawn by JavaScript, "
            "which this tool does not run. The data is NOT here. Use a different source.]"
        )
        return title, (text + "\n\n" + note).strip()
    excerpt, cut = select_passages(text, find, max_chars)
    if cut:
        terms = _query_terms(find)
        low = text.lower()
        absent = [t for t in terms if not re.search(r"(?<![a-z0-9])" + re.escape(t), low)]
        present = [t for t in terms if t not in absent]
        if present and "[...]" in excerpt:
            what = f"the opening and the parts matching: {' '.join(present)}"
        else:
            what = "the opening only"
        note = "[Page cut: " + cut_note(text, len(excerpt), max_chars, what)
        if absent:
            # A plain "not on this page" stops the model fetching the same page again and
            # again with new words, and keeps it from inventing what it could not find.
            note += (
                f" These words appear NOWHERE on the full page: {', '.join(absent)}. "
                "Fetching it again will not find them."
            )
        if present:
            note += " To jump to something else, call fetch_page again with find set to what you need."
        excerpt += "\n\n" + note + "]"
    return title, excerpt
