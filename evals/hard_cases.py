"""Harder cases, tagged ``hard``: ones a mid-sized model passes on some runs and not others.

They exist to measure what repeating a task could buy (``python -m evals.repeats``), so each
needs several steps, has a result that cannot be guessed, and is checked mechanically: by
tests the model never sees, or by recomputing the answer here.
"""

from __future__ import annotations

import itertools
import json
import random
from typing import Dict, List, Optional

from evals.framework import Case, answer_has, answer_matches, command_succeeds, hidden_tests

# --- A codec written from a specification ---------------------------------------------------

_KRLE_SPEC = """# KRLE text encoding

Write `krle.py` with two functions, `encode(text: str) -> str` and `decode(data: str) -> str`.

Rules for `encode`, applied from left to right:

1. A run is one character repeated. A run is never longer than 9: a longer repeat is cut
   into runs of 9 starting from the left, and what is left over is a run of its own.
2. A run of 3 to 9 characters is written as `~`, then the length as one digit, then the
   character. Five `x` become `~5x`.
3. A run of 1 or 2 characters is written as it is, except for the character `~`.
4. Each `~` in a run of 1 or 2 is written as `~0`.
5. Digits are ordinary characters. Three `1` become `~31`.

`decode` reverses `encode` exactly: `decode(encode(t)) == t` for every string `t`.
"""

_KRLE_HIDDEN = '''import random
from krle import decode, encode


def test_short_runs_are_literal():
    assert encode("") == "" and encode("abbc") == "abbc"


def test_runs():
    assert encode("aaabcc") == "~3abcc" and encode("xxxxx") == "~5x"


def test_long_runs_are_cut_from_the_left():
    assert encode("a" * 10) == "~9aa" and encode("a" * 12) == "~9a~3a" and encode("a" * 18) == "~9a~9a"


def test_tilde():
    assert encode("~") == "~0" and encode("a~~b") == "a~0~0b" and encode("~~~~") == "~4~"


def test_digits():
    assert encode("111") == "~31" and decode("~31") == "111" and encode("0007") == "~307"


def test_decode():
    assert decode("~3abcc~0") == "aaabcc~" and decode("~9aa") == "a" * 10 and decode("~4~") == "~~~~"


def test_round_trip():
    rng = random.Random(7)
    for _ in range(300):
        t = "".join(rng.choice("ab~19") * rng.choice([1, 1, 2, 3, 4, 9, 10, 11]) for _ in range(rng.randrange(0, 8)))
        assert decode(encode(t)) == t
'''

# --- Bugs the visible tests do not catch ----------------------------------------------------

_INVENTORY_README = """# Inventory rules

`Inventory` keeps a quantity and a unit price for each item name.

- `restock(name, quantity, price)` adds `quantity` to the item and sets its price. A
  quantity of zero or less raises `ValueError` and changes nothing.
- `remove(name, quantity)` takes `quantity` away. An unknown name raises `KeyError`. Asking
  for more than there is raises `ValueError` and changes nothing. An item whose quantity
  reaches zero is deleted, so `names()` no longer lists it.
- `names()` returns the item names in alphabetical order.
- `total_value()` is the sum of quantity times price over all items, rounded to 2 decimals.
  An item with a quantity of 100 or more counts at a 10% discount.
"""

_INVENTORY_PY = '''class Inventory:
    def __init__(self):
        self._items = {}

    def restock(self, name, quantity, price):
        if quantity == 0:
            raise ValueError("quantity must be positive")
        qty, _ = self._items.get(name, (0, price))
        self._items[name] = (qty + quantity, price)

    def remove(self, name, quantity):
        qty, price = self._items[name]
        if quantity > qty:
            raise ValueError("not enough stock")
        self._items[name] = (qty - quantity, price)

    def names(self):
        return list(self._items)

    def total_value(self):
        total = 0.0
        for qty, price in self._items.values():
            value = qty * price
            if qty > 100:
                value *= 0.9
            total += value
        return round(total, 2)
'''

_INVENTORY_TEST = '''import pytest
from inventory import Inventory


def test_restock_and_value():
    inv = Inventory()
    inv.restock("bolt", 10, 0.25)
    inv.restock("bolt", 5, 0.30)
    assert inv.total_value() == 4.5


def test_remove_too_many():
    inv = Inventory()
    inv.restock("nut", 3, 1.0)
    with pytest.raises(ValueError):
        inv.remove("nut", 4)


def test_discount():
    inv = Inventory()
    inv.restock("washer", 200, 0.5)
    assert inv.total_value() == 90.0
'''

_INVENTORY_HIDDEN = '''import pytest
from inventory import Inventory


def test_negative_restock_is_refused():
    inv = Inventory()
    inv.restock("bolt", 5, 1.0)
    with pytest.raises(ValueError):
        inv.restock("bolt", -2, 1.0)
    assert inv.total_value() == 5.0


def test_item_at_zero_is_deleted():
    inv = Inventory()
    inv.restock("nut", 3, 1.0)
    inv.remove("nut", 3)
    assert inv.names() == []
    with pytest.raises(KeyError):
        inv.remove("nut", 1)


def test_names_are_sorted():
    inv = Inventory()
    for n in ("washer", "bolt", "nut"):
        inv.restock(n, 1, 1.0)
    assert inv.names() == ["bolt", "nut", "washer"]


def test_discount_starts_at_exactly_100():
    inv = Inventory()
    inv.restock("pin", 100, 1.0)
    assert inv.total_value() == 90.0
    inv.remove("pin", 1)
    assert inv.total_value() == 99.0


def test_what_already_worked():
    inv = Inventory()
    inv.restock("bolt", 10, 0.25)
    inv.restock("bolt", 5, 0.30)
    assert inv.total_value() == 4.5
    with pytest.raises(ValueError):
        inv.remove("bolt", 16)
    assert inv.total_value() == 4.5
'''

# --- A question about a log that needs a script ---------------------------------------------


def _auth_log():
    rng = random.Random(3031)
    users = ["mbrandt", "okafor", "tsvetan", "lindqvist", "haruto", "delacroix", "nwosu"]
    rows, fails = [], {}
    for day in ("2031-03-13", "2031-03-14", "2031-03-15"):
        for _ in range(230):
            h, m, s = rng.randrange(24), rng.randrange(60), rng.randrange(60)
            user = rng.choices(users, weights=[5, 3, 4, 3, 2, 4, 1])[0]
            # mbrandt fails most overall, but mostly at night.
            p_fail = 0.75 if (user == "mbrandt" and not 9 <= h < 17) else 0.3
            if user == "lindqvist" and day == "2031-03-14" and 9 <= h < 17:
                p_fail = 0.8
            event = "LOGIN_FAILED" if rng.random() < p_fail else rng.choice(["LOGIN_OK", "LOGOUT", "TOKEN_REFRESH"])
            rows.append(f"{day}T{h:02d}:{m:02d}:{s:02d} auth[{rng.randrange(100, 999)}] {event} user={user} ip=10.0.{rng.randrange(8)}.{rng.randrange(1, 255)}")
            if event == "LOGIN_FAILED" and day == "2031-03-14" and 9 <= h < 17:
                fails[user] = fails.get(user, 0) + 1
    rng.shuffle(rows)
    ranked = sorted(fails.items(), key=lambda kv: -kv[1])
    assert ranked[0][1] > ranked[1][1], "the log needs one clear winner"
    return "\n".join(rows) + "\n", ranked[0][0], ranked[0][1]


_AUTH_LOG, _AUTH_USER, _AUTH_COUNT = _auth_log()

# --- A report from two tables ---------------------------------------------------------------


def _orders():
    rng = random.Random(1409)
    regions = ["north", "south", "east", "west"]
    orders, refunds, net = ["order_id,region,quantity,unit_price,status"], ["order_id,amount"], {r: 0.0 for r in regions}
    for i in range(1, 141):
        region, qty = rng.choice(regions), rng.randrange(1, 9)
        price = rng.choice([4.99, 12.5, 19.95, 3.2, 47.0])
        status = rng.choices(["paid", "cancelled", "paid "], weights=[8, 1, 1])[0]  # some have a trailing space
        orders.append(f"A{i:04d},{region.upper() if i % 9 == 0 else region},{qty},{price},{status}")
        if status.strip() != "paid":
            continue
        value = qty * price
        if rng.random() < 0.15:
            amount = round(value if rng.random() < 0.4 else value * rng.choice([0.25, 0.5]), 2)
            refunds.append(f"A{i:04d},{amount}")
            value -= amount
        net[region] += value
    refunds.append("A9999,25.00")  # a refund for an order that does not exist
    return "\n".join(orders) + "\n", "\n".join(refunds) + "\n", {r: round(v, 2) for r, v in net.items()}


_ORDERS_CSV, _REFUNDS_CSV, _NET = _orders()

_REPORT_TASK = (
    "orders.csv and refunds.csv are in this directory. Write report.json: a JSON object that maps each "
    "region (lower case) to its net revenue, rounded to 2 decimals. Net revenue is quantity times unit_price "
    "summed over the orders whose status is paid, minus the refunds for those orders. Region names differ in "
    "case and some values have stray spaces: treat them as the same. Ignore refunds for orders that are not "
    "in orders.csv."
)


def _report_is_right(run) -> Optional[str]:
    text = run.read("report.json")
    if text is None:
        return "report.json does not exist"
    try:
        got = json.loads(text)
    except ValueError:
        return "report.json is not JSON"
    if not isinstance(got, dict) or sorted(got) != sorted(_NET):
        return f"report.json has the wrong regions: {sorted(got) if isinstance(got, dict) else type(got).__name__}"
    wrong = [r for r in _NET if not isinstance(got[r], (int, float)) or abs(got[r] - _NET[r]) > 0.011]
    return f"report.json is wrong for {wrong}" if wrong else None


# --- A small interpreter written from a specification ---------------------------------------

_STACK_SPEC = """# Pebble: a stack language

Write `pebble.py` with a function `run(program: str) -> list[int]` and two exception classes,
`StackError` and `StepLimit`.

A program is lines of text. Everything from `;` to the end of a line is a comment. Blank lines
are ignored, and so are spaces at the start and end of a line. A line holds one instruction, or a label written as a name followed by `:`.
Instruction names are upper case. The stack holds integers and starts empty.

| Instruction | Effect |
|---|---|
| `PUSH n` | push the integer n (may be negative) |
| `POP` | discard the top |
| `DUP` | push a copy of the top |
| `SWAP` | exchange the top two |
| `OVER` | push a copy of the second from the top |
| `ADD`, `SUB`, `MUL` | pop b, pop a, push a+b, a-b or a*b |
| `PRINT` | pop the top and append it to the output |
| `JMP name` | continue at the label |
| `JZ name` | pop the top; continue at the label if it was 0 |
| `HALT` | stop |

`run` returns the output list. The program also stops after its last line. An instruction that
needs more values than the stack holds raises `StackError`. A program that executes more than
10000 instructions raises `StepLimit`. Labels are not instructions and are not counted. A
label may be used before the line that defines it.
"""

_STACK_HIDDEN = '''import pytest
from pebble import StackError, StepLimit, run


def test_arithmetic_order():
    assert run("PUSH 7\\nPUSH 2\\nSUB\\nPRINT") == [5]
    assert run("PUSH -3\\nPUSH 4\\nMUL\\nPRINT\\nPUSH 1\\nPUSH 2\\nADD\\nPRINT") == [-12, 3]


def test_stack_words():
    assert run("PUSH 1\\nPUSH 2\\nSWAP\\nPRINT\\nPRINT") == [1, 2]
    assert run("PUSH 1\\nPUSH 2\\nOVER\\nPRINT\\nPRINT\\nPRINT") == [1, 2, 1]
    assert run("PUSH 9\\nDUP\\nPOP\\nPRINT") == [9]


def test_comments_blank_lines_and_halt():
    assert run("; nothing\\n\\n  PUSH 4 ; four\\nPRINT\\nHALT\\nPUSH 5\\nPRINT\\n") == [4]
    assert run("") == []


def test_forward_and_backward_jumps():
    count = "PUSH 3\\ntop:\\nDUP\\nPRINT\\nPUSH 1\\nSUB\\nDUP\\nJZ end\\nJMP top\\nend:\\nPUSH 99\\nPRINT"
    assert run(count) == [3, 2, 1, 99]


def test_jz_pops_and_falls_through():
    assert run("PUSH 5\\nPUSH 1\\nJZ skip\\nPRINT\\nskip:\\nHALT") == [5]


def test_errors():
    with pytest.raises(StackError):
        run("PUSH 1\\nADD")
    with pytest.raises(StackError):
        run("PRINT")
    with pytest.raises(StepLimit):
        run("again:\\nJMP again")


def test_long_programs_run_and_labels_are_not_counted():
    # 1 + 1500 rounds of 5 instructions + 2: about 7500 instructions, under the limit.
    loop = "PUSH {n}\\na:\\nb:\\nPUSH 1\\nSUB\\nDUP\\nJZ out\\nJMP a\\nout:\\nPUSH 7\\nPRINT"
    assert run(loop.format(n=1500)) == [7]
'''

# --- Settings resolved through several files ------------------------------------------------

_CONF_README = """# How settings are resolved

Start at `app.conf`. A file is read from top to bottom:

- `include NAME` reads the file NAME at that point, as if its lines were written there.
- `key = value` sets a key, replacing any earlier value.
- `unset key` removes a key. A later line may set it again.
- A line starting with `#` is a comment.
- `key ?= value` sets the key only if it has no value at that point.
"""

_CONF_FILES = {
    "README.md": _CONF_README,
    "app.conf": "include base.conf\nretries = 5\ninclude region-eu.conf\ncache_dir ?= /var/cache/app\nunset banner\ninclude overrides.conf\n",
    "base.conf": "# defaults\nretries = 2\ntimeout = 30\nbanner = Welcome\nqueue = slate\ninclude logging.conf\n",
    "logging.conf": "log_level = info\nlog_target = stderr\ntimeout ?= 90\n",
    "region-eu.conf": "queue = heron\nretries ?= 9\nunset timeout\ninclude logging.conf\nlog_level = warn\n",
    "overrides.conf": "# site changes\nbanner ?= Maintenance at 0200\nlog_target = syslog\ncache_dir ?= /tmp/app\n",
}
# Resolved by hand and by the test suite's own resolver:
# retries=5 timeout=90 banner="Maintenance at 0200" queue=heron log_level=warn
# log_target=syslog cache_dir=/var/cache/app

# --- A rename that a blunt search-and-replace gets wrong -----------------------------------

_RENAME_FILES = {
    "store/__init__.py": "from store.query import fetch_rows, fetch_rows_legacy\n\n__all__ = [\"fetch_rows\", \"fetch_rows_legacy\"]\n",
    "store/query.py": (
        "def fetch_rows(table, limit=None):\n"
        "    \"\"\"Rows of ``table`` as dicts.\"\"\"\n"
        "    rows = [{\"table\": table, \"n\": i} for i in range(5)]\n"
        "    return rows if limit is None else rows[:limit]\n\n\n"
        "def fetch_rows_legacy(table):\n"
        "    \"\"\"Old tuple form, still used by the billing export. Do not remove.\"\"\"\n"
        "    return [(r[\"table\"], r[\"n\"]) for r in fetch_rows(table)]\n"
    ),
    "store/commands.py": (
        "from store import query\n\n"
        "COMMANDS = {\"list\": \"fetch_rows\", \"export\": \"fetch_rows_legacy\"}\n\n\n"
        "def dispatch(name, table):\n"
        "    return getattr(query, COMMANDS[name])(table)\n"
    ),
    "report.py": (
        "from store import fetch_rows\n\n\n"
        "def summary(table):\n"
        "    return f\"{table}: {len(fetch_rows(table))} rows, first {fetch_rows(table, limit=1)[0]['n']}\"\n"
    ),
    "test_store.py": (
        "from report import summary\nfrom store.commands import dispatch\n\n\n"
        "def test_summary():\n    assert summary(\"t\") == \"t: 5 rows, first 0\"\n\n\n"
        "def test_dispatch():\n"
        "    assert len(dispatch(\"list\", \"t\")) == 5\n"
        "    assert dispatch(\"export\", \"t\")[0] == (\"t\", 0)\n"
    ),
}

_RENAME_HIDDEN = '''import pathlib
import re

import store
from report import summary
from store import query
from store.commands import dispatch


def test_new_name_works_everywhere():
    assert len(store.load_records("t", limit=2)) == 2
    assert summary("t") == "t: 5 rows, first 0"
    assert len(dispatch("list", "t")) == 5


def test_legacy_function_is_untouched():
    assert query.fetch_rows_legacy("t")[0] == ("t", 0)
    assert dispatch("export", "t")[4] == ("t", 4)
    assert "fetch_rows_legacy" in store.__all__ and "load_records" in store.__all__


def test_old_name_is_gone():
    assert not hasattr(query, "fetch_rows") and not hasattr(store, "fetch_rows")
    for path in list(pathlib.Path("store").glob("*.py")) + [pathlib.Path("report.py")]:
        assert not re.search(r"\\bfetch_rows\\b", path.read_text()), path
'''

# --- A schedule that satisfies stated constraints -------------------------------------------

_TALKS = {
    "kiln": ("Ansel", True),
    "lathe": ("Birgit", False),
    "moss": ("Ansel", False),
    "nettle": ("Cato", True),
    "ochre": ("Birgit", True),
    "plover": ("Dara", False),
}

_SCHEDULE_TASK = """# Workshop day

Six talks go into three time slots (1, 2, 3) and two rooms (A, B): one talk per room per slot.

| Talk | Speaker | Needs projector |
|---|---|---|
| kiln | Ansel | yes |
| lathe | Birgit | no |
| moss | Ansel | no |
| nettle | Cato | yes |
| ochre | Birgit | yes |
| plover | Dara | no |

Rules:

1. Only room A has a projector.
2. A speaker cannot give two talks in the same slot.
3. kiln must be in an earlier slot than nettle.
4. Dara leaves early: plover cannot be in slot 3.
5. moss and lathe must not be in the same slot.
6. Cato arrives late: nettle cannot be in slot 1.

Write the answer to `schedule.json` as an object that maps each talk name to an object with
`slot` (a number) and `room` (a letter), for example `{"kiln": {"slot": 1, "room": "A"}, ...}`.
"""


def schedule_problems(sched) -> List[str]:
    """What is wrong with a schedule (empty when it obeys every rule)."""
    if not isinstance(sched, dict) or sorted(sched) != sorted(_TALKS):
        return ["it does not list exactly the six talks"]
    try:
        at = {t: (int(v["slot"]), str(v["room"]).upper()) for t, v in sched.items()}
    except (KeyError, TypeError, ValueError):
        return ["an entry lacks slot or room"]
    out = []
    if any(s not in (1, 2, 3) or r not in ("A", "B") for s, r in at.values()):
        out.append("a slot or room does not exist")
    if len(set(at.values())) != 6:
        out.append("two talks share a room and slot")
    if any(_TALKS[t][1] and at[t][1] != "A" for t in at):
        out.append("rule 1")
    if any(_TALKS[a][0] == _TALKS[b][0] and at[a][0] == at[b][0] for a, b in itertools.combinations(at, 2)):
        out.append("rule 2")
    if not at["kiln"][0] < at["nettle"][0]:
        out.append("rule 3")
    if at["plover"][0] == 3:
        out.append("rule 4")
    if at["moss"][0] == at["lathe"][0]:
        out.append("rule 5")
    if at["nettle"][0] == 1:
        out.append("rule 6")
    return out


def _schedule_is_valid(run) -> Optional[str]:
    text = run.read("schedule.json")
    if text is None:
        return "schedule.json does not exist"
    try:
        sched = json.loads(text)
    except ValueError:
        return "schedule.json is not JSON"
    problems = schedule_problems(sched)
    return f"schedule breaks: {', '.join(problems)}" if problems else None


def _unchanged(files: Dict[str, str], rel: str):
    def check(run):
        return None if run.read(rel) == files[rel] else f"{rel} was modified or removed"

    return check


_PYTEST = ("{python}", "-m", "pytest", "-q", "-p", "no:cacheprovider")

HARD_CASES: List[Case] = [
    Case(
        id="hard_codec_from_spec",
        about="Writes an encoder and decoder from a written specification with several edge rules.",
        prompts=["Read SPEC.md and write krle.py as it describes. Check your work by running it."],
        files={"SPEC.md": _KRLE_SPEC},
        checks=[hidden_tests(_KRLE_HIDDEN)],
        tags=("hard", "code"),
        timeout=300,
    ),
    Case(
        id="hard_bugs_tests_miss",
        about="Finds four rule violations in code whose own tests all pass.",
        prompts=[
            "inventory.py is meant to follow the rules in README.md, and its tests pass, but users report "
            "wrong behaviour. Find every place where the code breaks a rule and fix it. Do not change the tests."
        ],
        files={"README.md": _INVENTORY_README, "inventory.py": _INVENTORY_PY, "test_inventory.py": _INVENTORY_TEST},
        checks=[
            hidden_tests(_INVENTORY_HIDDEN),
            _unchanged({"test_inventory.py": _INVENTORY_TEST}, "test_inventory.py"),
        ],
        tags=("hard", "code"),
        timeout=300,
    ),
    Case(
        id="hard_log_question",
        about="Answers a question about a 690-line log that needs filtering by day, hour and event.",
        prompts=[
            "auth.log is in this directory. Which user had the most LOGIN_FAILED events on 2031-03-14 from "
            "09:00:00 up to but not including 17:00:00, and how many?"
        ],
        files={"auth.log": _AUTH_LOG},
        checks=[answer_has(_AUTH_USER, str(_AUTH_COUNT))],
        tags=("hard", "files"),
        timeout=240,
    ),
    Case(
        id="hard_report_two_tables",
        about="Joins two CSV files with untidy values and writes exact totals.",
        prompts=[_REPORT_TASK],
        files={"orders.csv": _ORDERS_CSV, "refunds.csv": _REFUNDS_CSV},
        checks=[_report_is_right],
        tags=("hard", "files"),
        timeout=300,
    ),
    Case(
        id="hard_interpreter_from_spec",
        about="Writes a small stack-language interpreter from a specification, with jumps and error rules.",
        prompts=["Read SPEC.md and write pebble.py as it describes. Check your work by running it."],
        files={"SPEC.md": _STACK_SPEC},
        checks=[hidden_tests(_STACK_HIDDEN)],
        tags=("hard", "code"),
        timeout=300,
    ),
    Case(
        id="hard_settings_chain",
        about="Works out final settings through includes, unsets and set-if-missing lines in five files.",
        prompts=[
            "README.md explains how the .conf files here are resolved. What are the final values of timeout, "
            "banner, queue and cache_dir? Answer with one 'key = value' line for each."
        ],
        files=_CONF_FILES,
        checks=[
            answer_matches(r"timeout\W+90\b"),
            answer_matches(r"banner\W+Maintenance at 0200"),
            answer_matches(r"queue\W+heron"),
            answer_matches(r"cache_dir\W+/var/cache/app"),
        ],
        tags=("hard", "files"),
        timeout=240,
    ),
    Case(
        id="hard_rename_with_lookalike",
        about="Renames a function everywhere, including a name held in a string, without touching a lookalike.",
        prompts=[
            "Rename the function fetch_rows to load_records everywhere in this project, so that the old name "
            "no longer exists. fetch_rows_legacy is a different function and must keep its name. The tests "
            "must still pass."
        ],
        files=_RENAME_FILES,
        checks=[
            command_succeeds(*_PYTEST, "test_store.py"),
            hidden_tests(_RENAME_HIDDEN),
            _unchanged(_RENAME_FILES, "test_store.py"),
        ],
        tags=("hard", "code"),
        timeout=300,
    ),
    Case(
        id="hard_schedule",
        about="Produces a schedule that obeys six stated rules.",
        prompts=["Read TASK.md and do what it asks."],
        files={"TASK.md": _SCHEDULE_TASK},
        checks=[_schedule_is_valid],
        tags=("hard",),
        timeout=240,
    ),
]
