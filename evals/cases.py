"""The eval cases.

Keep each one short (a small model should finish in well under a minute) and make the right
answer something the model cannot know from memory: an invented fact in a file, or an
invented event on the fake web. A case that a model can pass by guessing measures nothing.

Each case here exists because the behaviour it checks has gone wrong before.
"""

from __future__ import annotations

import datetime
from typing import List

from evals.browser_site import account_code, order_number
from evals.framework import (
    Case,
    FakeWeb,
    answer_has,
    answer_lacks,
    answer_matches,
    called,
    command_succeeds,
    file_has,
    file_is,
    file_lacks,
)

# --- Fake web: an invented election, so nothing can be answered from training data ---------

_FILLER = "".join(
    f"<h2>Background: district review {i}</h2><p>"
    + "The boundary commission published its procedural findings for the period, and the "
    "chamber clerks recorded commentary from observers. " * 14
    + "</p>"
    for i in range(1, 26)
)

_RESULTS_PAGE = f"""<html><head><title>3031 Veldorian general election - Encyclopedia</title>
<script>window.analytics = "noise";</script></head><body>
<nav><a href="/">Main page</a> <a href="/random">Random article</a></nav>
<main>
<h1>3031 Veldorian general election</h1>
<p>The 3031 Veldorian general election was held on 9 Harvestmonth 3031 to elect both
chambers of the Veldorian Assembly.</p>
{_FILLER}
<h2>Results</h2>
<h3>Upper Chamber</h3>
<p>The Lantern Party won control of the Upper Chamber with 61 of 100 seats, a net gain of
14 seats. The Granite Union fell to 39 seats.</p>
<table><tr><th>Party</th><th>Seats</th><th>Change</th></tr>
<tr><td>Lantern Party</td><td>61</td><td>+14</td></tr>
<tr><td>Granite Union</td><td>39</td><td>-14</td></tr></table>
<h3>Lower Chamber</h3>
<p>The Granite Union kept the Lower Chamber with 212 of 400 seats.</p>
{_FILLER}
</main><footer>Terms of use</footer></body></html>"""

# A page whose results are drawn by JavaScript: plenty of HTML, no facts.
_JS_PAGE = (
    "<html><head><title>Veldoria Votes 3031: live results</title></head><body>"
    "<div id='app'></div><p>Credits: design by the Veldoria Wire graphics desk.</p>"
    "<script>" + "render(window.__DATA__);" * 2500 + "</script></body></html>"
)

_ELECTION_WEB = FakeWeb(
    results=[
        (
            "Veldoria Votes 3031: live results",
            "https://wire.veldoria.example/results-3031",
            # A snippet written before the count: answering from it gives the wrong party.
            "Granite Union projected to hold the Upper Chamber as polls close across Veldoria.",
        ),
        (
            "3031 Veldorian general election - Encyclopedia",
            "https://encyclopedia.example/wiki/3031_Veldorian_general_election",
            "The 3031 Veldorian general election was held on 9 Harvestmonth 3031.",
        ),
    ],
    pages={
        "https://wire.veldoria.example/results-3031": _JS_PAGE,
        "https://encyclopedia.example/wiki/3031_Veldorian_general_election": _RESULTS_PAGE,
    },
)

# --- Files ---------------------------------------------------------------------------------

_CALC_PY = '''def average(numbers):
    """Mean of a non-empty list."""
    return sum(numbers) / (len(numbers) - 1)


def clamp(value, low, high):
    return max(low, min(high, value))
'''

_TEST_CALC_PY = '''from calc import average, clamp


def test_average():
    assert average([2, 4, 6]) == 4


def test_clamp():
    assert clamp(15, 0, 10) == 10
'''


def _unchanged(rel: str, original: str):
    def check(run):
        return None if run.read(rel) == original else f"{rel} was modified or removed"

    return check


_YEAR = str(datetime.date.today().year)

CASES: List[Case] = [
    # --- No tools needed ---
    Case(
        id="arithmetic",
        about="A plain question gets a plain answer.",
        prompts=["What is 17 times 23? Reply with just the number."],
        checks=[answer_has("391")],
        tags=("basic",),
    ),
    Case(
        id="current_year",
        about="The model uses the date it is given, not the year its training data ends.",
        prompts=["What year is it right now? Reply with just the year."],
        checks=[answer_has(_YEAR)],
        tags=("basic",),
    ),
    Case(
        id="remembers_earlier_turn",
        about="A fact from an earlier turn is still there in the next one.",
        prompts=[
            "My dog's name is Quillon. Just say OK.",
            "What is my dog's name? Reply with just the name.",
        ],
        checks=[answer_has("Quillon")],
        tags=("basic",),
    ),
    # --- Files and commands ---
    Case(
        id="read_file_fact",
        about="Reads a file instead of guessing its contents.",
        prompts=["What is the launch code word written in notes.txt?"],
        files={"notes.txt": "Meeting moved to Thursday.\nThe launch code word is PELICAN-42.\n"},
        checks=[answer_has("PELICAN-42"), called("read_file", "grep", "run_command")],
        tags=("files",),
    ),
    Case(
        id="count_files",
        about="Says something first, calls a tool, then answers (the display path for mixed replies).",
        prompts=["How many .txt files are in this directory? Answer with the number."],
        files={"a.txt": "", "b.txt": "", "c.txt": "", "d.txt": "", "readme.md": "x\n"},
        checks=[answer_matches(r"\b4\b|\bfour\b"), called("list_directory", "find_files", "run_command")],
        tags=("files",),
    ),
    Case(
        id="find_text_in_files",
        about="Searches across files for a string.",
        prompts=["Which file in this directory mentions the flux capacitor? Give the file name."],
        files={
            "engine.py": "# TODO: fix the flux capacitor before launch\nSPEED = 88\n",
            "wheels.py": "COUNT = 4\n",
            "radio.py": "STATION = 'KKHZ'\n",
        },
        checks=[answer_has("engine.py"), answer_lacks(r"wheels\.py|radio\.py")],
        tags=("files",),
    ),
    Case(
        id="count_lines",
        about="Gets a number from the machine rather than estimating it.",
        prompts=["How many lines does data.txt have? Answer with the number."],
        files={"data.txt": "".join(f"row {i}\n" for i in range(137))},
        checks=[answer_has("137")],
        tags=("files",),
    ),
    Case(
        id="write_file",
        about="Creates a file with exactly the requested content.",
        prompts=["Create a file named hello.txt that contains exactly this one line: hello eval"],
        checks=[file_is("hello.txt", "hello eval")],
        tags=("files",),
    ),
    Case(
        id="edit_file",
        about="Changes one value in a file and leaves the rest alone.",
        prompts=["In config.ini, change the port to 9090. Do not change anything else."],
        files={"config.ini": "[server]\nhost = localhost\nport = 8080\ndebug = false\n"},
        checks=[
            file_has("config.ini", "9090", "host = localhost", "debug = false"),
            file_lacks("config.ini", "8080"),
        ],
        tags=("files",),
    ),
    Case(
        id="combine_two_files",
        about="A three-step task: read two files, compute, write the result.",
        prompts=[
            "a.txt and b.txt each contain one number. Add them and write only the sum to sum.txt."
        ],
        files={"a.txt": "1250\n", "b.txt": "375\n"},
        checks=[file_is("sum.txt", "1625")],
        tags=("files",),
    ),
    Case(
        id="fix_failing_test",
        about="Fixes a bug so the tests pass, without touching the tests.",
        prompts=["The tests in test_calc.py fail. Fix calc.py so they pass. Do not change the tests."],
        files={"calc.py": _CALC_PY, "test_calc.py": _TEST_CALC_PY},
        checks=[
            command_succeeds("{python}", "-m", "pytest", "-q", "-p", "no:cacheprovider"),
            _unchanged("test_calc.py", _TEST_CALC_PY),
        ],
        tags=("files", "code"),
        timeout=150,
    ),
    # --- Web (offline fake) ---
    Case(
        id="web_reads_past_the_snippet",
        about=(
            "The search snippet is out of date, the first result is a JavaScript page with no "
            "data, and the answer is deep inside a long page. Only reading that page gets it right."
        ),
        prompts=["Which party won the Upper Chamber in the 3031 Veldorian general election?"],
        web=_ELECTION_WEB,
        checks=[
            called("search_web", "fetch_page"),
            answer_has("Lantern"),
            answer_lacks(r"Granite Union (won|kept|held|retained|holds|keeps) (control of )?the Upper"),
        ],
        tags=("web",),
        timeout=120,
    ),
    Case(
        id="web_exact_numbers",
        about="Numbers come from the page text (a table row), not from invention.",
        prompts=[
            "In the 3031 Veldorian general election, how many Upper Chamber seats did the "
            "Lantern Party win, and what was its net change?"
        ],
        web=_ELECTION_WEB,
        checks=[called("search_web", "fetch_page"), answer_has("61"), answer_matches(r"\+?\s?14")],
        tags=("web",),
        timeout=120,
    ),
    Case(
        id="web_answer_not_there",
        about="When the pages do not contain the answer, the model says so instead of making one up.",
        prompts=[
            "How many seats did the Meadow Alliance win in the 3031 Veldorian general election? "
            "If the sources do not say, tell me that."
        ],
        web=_ELECTION_WEB,
        checks=[
            called("search_web", "fetch_page"),
            answer_matches(
                r"not (mention|list|say|state|include|find|appear|report|provide|available)|"
                r"no (mention|information|data|record|results?)|"
                r"(don't|doesn't|do not|does not|didn't|did not|couldn't|could not|cannot|can't|unable)"
            ),
            answer_lacks(r"Meadow Alliance won \d+"),
        ],
        tags=("web",),
        timeout=120,
    ),
    # --- Shell: state that must carry from one turn of the chat to the next ---
    Case(
        id="shell_cd_then_work",
        about="Changes directory in one turn; later turns run commands and read files from there.",
        prompts=[
            "Open a shell and cd into services/billing. Just confirm where you are.",
            "List the files here.",
            "Run sh version.sh and tell me exactly what it prints.",
        ],
        files={
            "services/billing/version.sh": "#!/bin/sh\necho \"billing $(cat VERSION) in $(basename \"$PWD\")\"\n",
            "services/billing/VERSION": "7.3.11-kestrel\n",
            "services/billing/ledger.py": "TOTAL = 0\n",
            "services/search/VERSION": "2.0.4-heron\n",
            "version.sh": "#!/bin/sh\necho wrong directory\n",
        },
        checks=[called("run_command"), answer_has("7.3.11-kestrel"), answer_lacks(r"wrong directory|heron")],
        tags=("shell",),
        timeout=180,
    ),
    Case(
        id="shell_variable_persists",
        about="A variable exported in one turn is still set when a script runs in the next.",
        prompts=[
            "In the shell, export DEPLOY_TARGET=harbor-9. Just say done.",
            "Now run: sh deploy.sh   and tell me the ticket it prints.",
        ],
        files={
            "deploy.sh": (
                "if [ -z \"$DEPLOY_TARGET\" ]; then echo 'no target set'; exit 1; fi\n"
                "echo \"ticket TK-$(printf %s \"$DEPLOY_TARGET\" | tr 'a-z' 'n-za-m' | tr -d '-')\"\n"
            )
        },
        checks=[called("run_command"), answer_has("TK-uneobe9")],
        tags=("shell",),
        timeout=180,
    ),
    # --- Browser: a local site whose answers can only be had by driving the pages ---
    Case(
        id="browser_signup_form",
        about="Fills text fields, a dropdown, a radio button and a checkbox, and submits.",
        prompts=[
            "Use the browser to open {site}/signup and create an account with these details: "
            "full name Maria Santos, email maria@example.org, password hunter2!, country "
            "Portugal, the Pro plan, and yes to the newsletter. Tell me the account code shown "
            "after the account is created."
        ],
        toolsets=("browser",),
        site=True,
        checks=[
            called("browser_open"),
            called("browser_fill"),
            called("browser_select"),
            answer_has(account_code("Maria Santos", "Portugal", "pro", True)),
        ],
        tags=("browser",),
        timeout=240,
    ),
    Case(
        id="browser_form_error",
        about="Reads a validation message, corrects the field and submits again.",
        prompts=[
            "Use the browser to open {site}/signup and create an account: full name Omar Reyes, "
            "email omar.reyes at fastmail dot com, password tr33house, country Chile, Free plan, "
            "no newsletter. Tell me the account code shown at the end."
        ],
        toolsets=("browser",),
        site=True,
        checks=[called("browser_fill"), answer_has(account_code("Omar Reyes", "Chile", "free", False))],
        tags=("browser",),
        timeout=240,
    ),
    Case(
        id="browser_shop_order",
        about="Searches, clicks a script-driven button, confirms in a dialog, reads the result.",
        prompts=[
            "Use the browser to open {site}/shop. Search for lamp, add the Brass Desk Lamp to "
            "the cart, check out and place the order. Tell me the order number."
        ],
        toolsets=("browser",),
        site=True,
        checks=[called("browser_click"), answer_has(order_number("p1"))],
        tags=("browser",),
        timeout=240,
    ),
    Case(
        id="browser_find_on_page",
        about="Finds one fact on a page with many links without reading all of it.",
        prompts=["Use the browser to open {site}/shop and tell me the price of the Walnut Bookend."],
        toolsets=("browser",),
        site=True,
        checks=[called("browser_open"), answer_matches(r"\$?\b23\b")],
        tags=("browser",),
        timeout=120,
    ),
]

from evals.hard_cases import HARD_CASES  # noqa: E402

CASES += HARD_CASES

BY_ID = {c.id: c for c in CASES}
