"""The hard eval cases: each can be passed, and none passes untouched."""

import itertools
import json
import os

import pytest

from evals import hard_cases as hc
from evals.framework import Run, evaluate

BY_ID = {c.id: c for c in hc.HARD_CASES}

KRLE = '''def encode(text):
    out, i = [], 0
    while i < len(text):
        j = i
        while j < len(text) and text[j] == text[i] and j - i < 9:
            j += 1
        n, c = j - i, text[i]
        out.append(f"~{n}{c}" if n >= 3 else ("~0" if c == "~" else c) * n)
        i = j
    return "".join(out)


def decode(data):
    out, i = [], 0
    while i < len(data):
        if data[i] != "~":
            out.append(data[i]); i += 1
        elif data[i + 1] == "0":
            out.append("~"); i += 2
        else:
            out.append(data[i + 2] * int(data[i + 1])); i += 3
    return "".join(out)
'''

INVENTORY = (
    hc._INVENTORY_PY.replace("if quantity == 0:", "if quantity <= 0:")
    .replace("return list(self._items)", "return sorted(self._items)")
    .replace("if qty > 100:", "if qty >= 100:")
    .replace(
        "        self._items[name] = (qty - quantity, price)\n",
        "        if qty == quantity:\n            del self._items[name]\n        else:\n            self._items[name] = (qty - quantity, price)\n",
    )
)

PEBBLE = '''class StackError(Exception):
    pass


class StepLimit(Exception):
    pass


def run(program):
    code, labels = [], {}
    for line in program.splitlines():
        line = line.split(";", 1)[0].strip()
        if not line:
            continue
        if line.endswith(":"):
            labels[line[:-1].strip()] = len(code)
        else:
            code.append(line.split())
    stack, out, pc, steps = [], [], 0, 0

    def pop():
        if not stack:
            raise StackError("empty")
        return stack.pop()

    while pc < len(code):
        steps += 1
        if steps > 10000:
            raise StepLimit()
        op, *arg = code[pc]
        pc += 1
        if op == "PUSH":
            stack.append(int(arg[0]))
        elif op == "POP":
            pop()
        elif op == "DUP":
            v = pop(); stack += [v, v]
        elif op == "SWAP":
            b, a = pop(), pop(); stack += [b, a]
        elif op == "OVER":
            b, a = pop(), pop(); stack += [a, b, a]
        elif op in ("ADD", "SUB", "MUL"):
            b, a = pop(), pop()
            stack.append(a + b if op == "ADD" else a - b if op == "SUB" else a * b)
        elif op == "PRINT":
            out.append(pop())
        elif op == "JMP":
            pc = labels[arg[0]]
        elif op == "JZ":
            if pop() == 0:
                pc = labels[arg[0]]
        elif op == "HALT":
            break
    return out
'''


def _resolve(files, name, env):
    for line in files[name].splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("include "):
            _resolve(files, line.split()[1], env)
        elif line.startswith("unset "):
            env.pop(line.split()[1], None)
        elif "?=" in line:
            k, v = [x.strip() for x in line.split("?=", 1)]
            env.setdefault(k, v)
        else:
            k, v = [x.strip() for x in line.split("=", 1)]
            env[k] = v
    return env


def _solve(case_id, workdir):
    """Do the case's task in ``workdir``; return the final answer."""
    w = lambda rel, text: open(os.path.join(workdir, rel), "w").write(text)  # noqa: E731
    if case_id == "hard_codec_from_spec":
        w("krle.py", KRLE)
    elif case_id == "hard_bugs_tests_miss":
        w("inventory.py", INVENTORY)
    elif case_id == "hard_log_question":
        return f"{hc._AUTH_USER} had {hc._AUTH_COUNT} failed logins."
    elif case_id == "hard_report_two_tables":
        w("report.json", json.dumps(hc._NET))
    elif case_id == "hard_interpreter_from_spec":
        w("pebble.py", PEBBLE)
    elif case_id == "hard_settings_chain":
        env = _resolve(hc._CONF_FILES, "app.conf", {})
        return "\n".join(f"{k} = {env[k]}" for k in ("timeout", "banner", "queue", "cache_dir"))
    elif case_id == "hard_rename_with_lookalike":
        import re

        for rel, text in hc._RENAME_FILES.items():
            if rel != "test_store.py":
                w(rel, re.sub(r"\bfetch_rows\b", "load_records", text))
    elif case_id == "hard_schedule":
        talks = list(hc._TALKS)
        places = [(s, r) for s in (1, 2, 3) for r in "AB"]
        good = [
            dict(zip(talks, ({"slot": s, "room": r} for s, r in perm)))
            for perm in itertools.permutations(places)
        ]
        good = [g for g in good if not hc.schedule_problems(g)]
        assert good, "the schedule has no solution"
        w("schedule.json", json.dumps(good[0]))
    return "Done."


@pytest.mark.parametrize("case_id", sorted(BY_ID))
def test_a_hard_case_fails_untouched_and_passes_when_solved(case_id, tmp_path):
    case = BY_ID[case_id]
    for rel, text in case.files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    run = Run(workdir=str(tmp_path), answers=["I looked at it."], answered=[True])
    assert evaluate(case, run), "the case passes without any work"
    run.answers = [_solve(case_id, str(tmp_path))]
    assert evaluate(case, run) == []


def test_the_log_and_the_tables_have_the_answers_the_checks_expect():
    fails = {}
    for line in hc._AUTH_LOG.splitlines():
        stamp, _, event, user, _ = line.split()
        if event == "LOGIN_FAILED" and stamp.startswith("2031-03-14T") and "09" <= stamp[11:13] < "17":
            fails[user[5:]] = fails.get(user[5:], 0) + 1
    top = sorted(fails.values())
    assert fails[hc._AUTH_USER] == hc._AUTH_COUNT == top[-1] > top[-2]
    # mbrandt has the most failures overall, so counting the whole file gives the wrong user.
    overall = {}
    for line in hc._AUTH_LOG.splitlines():
        if " LOGIN_FAILED " in line:
            u = line.split("user=")[1].split()[0]
            overall[u] = overall.get(u, 0) + 1
    assert max(overall, key=overall.get) != hc._AUTH_USER

    import csv, io

    refunds = {r["order_id"]: float(r["amount"]) for r in csv.DictReader(io.StringIO(hc._REFUNDS_CSV))}
    net = {}
    for r in csv.DictReader(io.StringIO(hc._ORDERS_CSV)):
        if r["status"].strip() == "paid":
            region = r["region"].strip().lower()
            net[region] = net.get(region, 0) + int(r["quantity"]) * float(r["unit_price"]) - refunds.get(r["order_id"], 0)
    assert {k: round(v, 2) for k, v in net.items()} == hc._NET


def test_a_schedule_that_breaks_a_rule_is_named():
    bad = {t: {"slot": i // 2 + 1, "room": "AB"[i % 2]} for i, t in enumerate(hc._TALKS)}
    assert "rule 1" in hc.schedule_problems(bad)
    assert hc.schedule_problems({"kiln": {}}) == ["it does not list exactly the six talks"]
