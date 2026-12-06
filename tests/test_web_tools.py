"""The browser toolset (``tools/web.py``): how a page is shown, and driving real pages.

The rendering tests need no browser. The rest drive a real headless browser against the local
test site in ``evals/browser_site.py`` and are skipped when Playwright is not installed.
"""

from __future__ import annotations

import importlib.util
import threading

import pytest

import agentlib.tools.plugins as plugins
from agentlib.tools import browser_config
from evals import browser_site
from tools import web as w

# --- Rendering: no browser needed ----------------------------------------------------------


def _el(ref, kind, label, **kw):
    return {"t": "el", "ref": ref, "kind": kind, "label": label, **kw}


def _text(s):
    return {"t": "text", "text": s}


def test_element_lines_show_kind_label_and_state():
    assert w.element_line(_el(4, "email field", "Email", value="", required=True)) == (
        '[4] email field "Email" (empty, required)'
    )
    assert w.element_line(_el(5, "password field", "Password", value="(filled)")) == (
        '[5] password field "Password" = (filled)'
    )
    assert w.element_line(_el(7, "checkbox", "Remember me", checked=False)) == (
        '[7] checkbox "Remember me" (not checked)'
    )
    assert w.element_line(_el(8, "radio", "Pro", checked=True)) == '[8] radio "Pro" (selected)'
    assert w.element_line(_el(8, "radio", "Free", checked=False)) == '[8] radio "Free"'
    assert w.element_line(_el(9, "button", "Check out", disabled=True)) == '[9] button "Check out" (disabled)'
    line = w.element_line(
        _el(6, "dropdown", "Country", value="France", options=[f"C{i}" for i in range(20)], optionCount=30)
    )
    assert line.startswith('[6] dropdown "Country" = "France"; options: C0, C1') and line.endswith("(+18 more)")


def test_view_collapses_long_runs_of_links_and_find_brings_them_back():
    items = [_el(i, "link", f"Department {i}") for i in range(1, 31)] + [_text("# Shop"), _el(40, "button", "Go")]
    view = w.render_view(items, title="Shop", url="http://x/")
    assert '[5] link "Department 5"' in view and '[6] link "Department 6"' not in view
    assert "25 more links here" in view and '[40] button "Go"' in view
    assert '[17] link "Department 17"' in w.render_view(items, title="Shop", url="http://x/", find="17")
    assert "Nothing on this page matches 'zebra'" in w.render_view(items, url="http://x/", find="zebra")


def test_find_keeps_a_matching_line_together_with_its_button():
    items = [_text("Brass Desk Lamp $64"), _el(3, "button", "Add to cart"), _text("Walnut Bookend $23"),
             _el(4, "button", "Add to cart")]  # fmt: skip
    view = w.render_view(items, url="http://x/", find="brass")
    assert "Brass Desk Lamp" in view and "[3] button" in view and "[4] button" not in view


def test_a_long_page_comes_in_parts():
    items = [_text(f"Paragraph {i} " + "x" * 100) for i in range(200)]
    first = w.render_view(items, url="http://x/")
    assert "[Part 1 of" in first and "part=2 shows the next part" in first and len(first) < w.VIEW_CHARS + 400
    last = w.render_view(items, url="http://x/", part=99)
    assert "Paragraph 199" in last and "shows the next part" not in last


def test_diff_reports_new_items_changed_state_and_gone_elements():
    before = [_text("Cart: 0 items"), _el(1, "radio", "Free", checked=True), _el(2, "radio", "Pro", checked=False),
              _el(3, "button", "Old")]  # fmt: skip
    after = [_text("Cart: 1 item"), _el(1, "radio", "Free", checked=False), _el(2, "radio", "Pro", checked=True),
             _el(9, "button", "New")]  # fmt: skip
    new, changed, gone = w.diff_items(before, after)
    assert [w.item_line(i) for i in new] == ["Cart: 1 item", '[9] button "New"']
    assert [i["ref"] for i in changed] == [1, 2] and gone == 1


def test_options_and_elements_are_matched_forgivingly():
    opts = [("Choose…", ""), ("Portugal", "PT"), ("Poland", "PL"), ("Peru", "PE")]
    assert w.match_option(opts, "portugal") == ("PT", "")
    assert w.match_option(opts, "PL") == ("PL", "")
    assert w.match_option(opts, "per") == ("PE", "")
    assert "More than one option matches" in w.match_option(opts, "po")[1]
    assert "The options are: Choose…, Portugal, Poland, Peru" in w.match_option(opts, "Atlantis")[1]

    for raw in (7, "7", "[7]", " #7 ", '[7] button "Go"'):
        assert w.parse_element(raw) == (7, "")
    assert w.parse_element("Sign in") == (None, "Sign in")
    items = [_el(3, "link", "Sign in"), _el(9, "button", "Sign in"), _el(4, "button", "Create account")]
    assert w.find_by_label(items, "create account") == (4, "")
    assert "Several elements match" in w.find_by_label(items, "sign in")[1]
    assert "No element is labelled" in w.find_by_label(items, "nope")[1]
    assert w.normalize_key("enter") == "Enter" and w.normalize_key("page down") == "PageDown"
    assert w.normalize_key("") == "Enter" and w.normalize_key("Control+a") == "Control+a"


def test_only_http_urls_are_opened():
    assert w._url_allowed("https://example.com/path") is None
    assert "scheme" in w.browser_open({"url": "file:///etc/passwd"})
    assert "scheme" in w.browser_open({"url": "javascript:alert(1)"})


def test_toolset_registers_and_marks_its_tools_repeatable(tmp_path):
    from pathlib import Path

    import tools as tools_pkg

    plugins.load_plugin_toolsets(tools_dir=str(tmp_path), default_tools_dir=str(tmp_path))
    assert "browser_open" not in plugins.PLUGIN_TOOL_HANDLERS
    plugins.load_plugin_toolsets(tools_dir=None, default_tools_dir=str(Path(tools_pkg.__file__).resolve().parent))
    assert plugins.PLUGIN_TOOL_TO_TOOLSET.get("browser_click") == "browser"
    # Clicking "Next" twice is two different actions: the duplicate-call guard must not skip it.
    assert plugins.plugin_tool_is_repeatable("browser_click")
    assert not plugins.plugin_tool_is_repeatable("browser_close")
    assert not plugins.plugin_tool_is_repeatable("read_file")


def test_tools_say_so_when_no_page_is_open():
    w.browser_close({})
    for tool in (w.browser_view, w.browser_read, w.browser_back, w.browser_press):
        assert "browser_open" in tool({})
    assert "browser_open" in w.browser_click({"element": 1})


def test_settings_reach_the_toolset(monkeypatch):
    from tests.harness import build_test_session

    app, _session = build_test_session(monkeypatch)
    app.settings.set(("agent", "browser_engine"), "webkit")
    app.settings.set(("agent", "browser_headless"), False)
    assert browser_config.current() == {
        "engine": "webkit", "headless": False, "executable": "", "profile_dir": "",
    }  # fmt: skip
    browser_config.set_provider(lambda: {})
    assert browser_config.current()["engine"] == "chromium"


# --- A real browser against the local test site --------------------------------------------

needs_browser = pytest.mark.skipif(
    importlib.util.find_spec("playwright") is None,
    reason="Playwright not installed (uv sync --extra browser; playwright install chromium)",
)


@pytest.fixture(scope="module")
def site():
    browser_config.set_provider(lambda: {})
    server, base = browser_site.start()
    probe = w.browser_open({"url": base + "/shop"})
    if "browser_open error" in probe:
        server.shutdown()
        pytest.skip(f"no usable browser: {probe.splitlines()[0]}")
    yield base
    w.browser_close({})
    server.shutdown()


def _ref(label: str) -> int:
    return next(i["ref"] for i in w._S.items if i.get("t") == "el" and i.get("label") == label)


@needs_browser
def test_fill_in_a_form_and_submit(site):
    view = w.browser_open({"url": site + "/signup"})
    assert "# Create your account" in view
    assert 'text field "Full name" (empty, required)' in view
    assert 'dropdown "Country" = "Choose…"; options: Choose…, Argentina' in view
    assert 'radio "Free" (selected)' in view
    # The checkbox is display:none behind a styled label and must still be offered.
    assert 'checkbox "Send me the newsletter" (not checked)' in view
    assert "Send me the newsletter\n" not in view.replace('"Send me the newsletter"', "")  # label not repeated as text

    out = w.browser_fill({"element": _ref("Full name"), "text": "Maria Santos"})
    assert out == f'Filled [{_ref("Full name")}] text field "Full name" with "Maria Santos".'
    w.browser_fill({"element": "Email", "text": "maria-at-example"})
    w.browser_fill({"element": "Password", "text": "hunter2!"})

    # The page's own validation message comes back as what is new.
    out = w.browser_click({"element": "Create account"})
    assert "New on the page:\nPlease enter a valid email address." in out
    w.browser_fill({"element": "Email", "text": "maria@example.org"})

    assert "No option matches 'Atlantis'" in w.browser_select({"element": "Country", "option": "Atlantis"})
    assert 'dropdown "Country" = "Portugal"' in w.browser_select({"element": "Country", "option": "portugal"})
    assert "browser_select" in w.browser_click({"element": "Country"})  # a click on a dropdown explains itself

    pro = _ref("Pro")
    assert w.browser_click({"element": "Pro"}) == f'Clicked [{pro}] radio "Pro". It is now selected.'
    assert w.browser_click({"element": "Send me the newsletter"}).endswith("It is now checked.")
    assert "This is a checkbox" in w.browser_fill({"element": "Send me the newsletter", "text": "yes"})

    out = w.browser_click({"element": "Create account"})
    assert "The browser is now on this page:" in out and "Page: Welcome" in out
    assert browser_site.account_code("Maria Santos", "Portugal", "pro", True) in out
    assert "Went back." in w.browser_back({})


@needs_browser
def test_search_script_buttons_a_script_menu_and_a_dialog(site):
    view = w.browser_open({"url": site + "/shop"})
    assert "25 more links here" in view and 'button "Check out" (disabled)' in view
    assert "disabled" in w.browser_click({"element": "Check out"})

    out = w.browser_fill({"element": "Search products", "text": "lamp", "submit": True})
    assert "Pressed Enter" in out and "Brass Desk Lamp $64" in out and "Walnut Bookend" not in out

    # A menu built by script: clicking it shows its options as new elements.
    out = w.browser_click({"element": "Featured"})
    assert 'option "Price: low to high"' in out
    out = w.browser_click({"element": "Price: low to high"})
    assert 'dropdown (click to open) "Price: low to high" (closed)' in out
    assert "Several elements match" in w.browser_click({"element": "Add to cart"})

    found = w.browser_view({"find": "brass"})
    button = int(found.split("Brass Desk Lamp $64\n[")[1].split("]")[0])
    assert "Cart: 1 item" in w.browser_click({"element": button})

    out = w.browser_click({"element": "Check out"})
    assert "A dialog opened" in out and "Place this order?" in out and "Search products" not in out
    out = w.browser_click({"element": "Place order"})
    assert browser_site.order_number("p1") in out


@needs_browser
def test_frames_long_pages_reading_and_stale_numbers(site):
    view = w.browser_open({"url": site + "/pay"})
    assert "Embedded frame" in view and 'text field "Card number"' in view
    w.browser_fill({"element": "Card number", "text": "4111111111111234"})
    assert "Card saved: 1234" in w.browser_click({"element": "Save card"})
    old_number = _ref("Save card")

    view = w.browser_open({"url": site + "/long"})
    assert "[Part 1 of 2" in view
    assert "marmalade" in w.browser_view({"part": 2})
    assert "The last line says: marmalade." in w.browser_read({"find": "marmalade"})
    # Numbers are never reused, so one from an earlier page cannot hit the wrong element.
    out = w.browser_click({"element": old_number})
    assert f"There is no element {old_number} on the page now" in out and "Page: A long page" in out
    assert "marmalade" in w.browser_view({"wait_for": "marmalade", "find": "marmalade"})


@needs_browser
def test_the_browser_can_be_used_from_any_thread(site):
    """Each TUI lane runs its turns on its own thread; Playwright objects are bound to one."""
    w.browser_open({"url": site + "/signup"})
    box = {}
    t = threading.Thread(target=lambda: box.update(out=w.browser_fill({"element": "Full name", "text": "Thread"})))
    t.start()
    t.join(60)
    assert 'with "Thread"' in box["out"]


@needs_browser
def test_a_bad_browser_path_is_reported(site):
    browser_config.set_provider(lambda: {"executable": "/no/such/browser"})
    try:
        assert "is not a file" in w.browser_open({"url": site + "/shop"})
    finally:
        browser_config.set_provider(lambda: {})
