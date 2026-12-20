"""
``/creative``: brainstorm several ways to answer a request, keep the most original, then answer.

Load with ``/load extensions/creative.py`` (from the repo root) or an absolute path.

An experiment. Each round gives the request to the model several times with thinking on,
each time with a different angle to come at it from. A sorting pass then states what the
request asks for, discards the ideas that would not achieve it, and keeps the most original
of the rest. The next round starts from the ideas that were kept and is asked to go further.
After the last round the request is answered in an ordinary turn that is given the one idea
ranked first, so that it develops that idea instead of choosing a safer one.

    /creative [N] [r=ROUNDS] [k=KEEP] [t=TEMP] [p=MIN_P] [domain=D] [favor=F] <prompt>

``domain=`` chooses the angles the passes start from (``general``, ``writing``, ``art``,
``engineering``, ``science``, ``business``). ``favor=`` chooses what the sorting ranks by
(``novelty``, ``practical``, ``simple``, ``balanced``).

The brainstorming passes can be run hot (``t=2.5``): the extension then turns the server's
own top_p and top_k off and filters with min_p alone. In the comparisons made so far the
heat added nothing that could be measured, so the default (``t=0``) leaves sampling as the
server has it. Temperature is fixed for a whole request on every server the agent talks to,
which is why hot thinking and a cool answer are separate requests.

Settings: ``/set creative.<key> <value>`` (then ``/save``); ``/show creative`` lists them.
``evals/creative_compare.py`` compares plain answers with ``/creative`` ones, rated blind.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import requests

from agentlib.llm.calls import raise_for_status_with_reason
from agentlib.llm.profile import effective_ollama_model_from_profile
from agentlib.repl_extensions import ReplExtensionRegistry
from agentlib.session import SessionLineResult
from agentlib.sink import sink_emit, sink_print_compat

EXTENSION_SETTINGS_ID = "creative"
_DEFAULTS = {"passes": 3, "rounds": 2, "keep": 3, "temperature": 0.0, "min_p": 0.05, "domain": "general", "favor": "novelty"}
_SETTINGS_HELP = {
    "passes": "Brainstorming passes in each round.",
    "rounds": "Rounds of brainstorming and sorting; each round after the first starts from the ideas the one before kept.",
    "keep": "Ideas kept when a round is sorted.",
    "temperature": "Sampling temperature of the brainstorming passes (0: leave sampling as the server has it).",
    "min_p": "min_p of a hot brainstorming pass: words less likely than this fraction of the most likely one are dropped (0: no filter, and noise from a temperature of about 1.5).",
    "domain": "Which angles the brainstorming passes start from: general, writing, art, engineering, science or business.",
    "favor": "What the sorting ranks ideas by: novelty, practical, simple or balanced.",
}

# Limits on one brainstorming pass. A hot model can run on without ever finishing.
PASS_MAX_TOKENS = 3000
PASS_NOTE_CHARS = 9000

# Servers apply a top_p and top_k of their own (omlx: 0.95 and the model's default), and
# those cut the unlikely words a high temperature is meant to reach: with them in place a
# temperature of 4 reads like 1. The passes turn both off, which leaves min_p as the one
# filter. With no filter at all, text is noise from a temperature of about 1.5.
_OPEN_SAMPLING = {"top_p": 1.0, "top_k": 0}

BRAINSTORM_SYSTEM = (
    "You are brainstorming, not answering. First say in one sentence what the request is "
    "trying to achieve. Then think freely and at length, and list several clearly different "
    "ways to achieve exactly that. The ways must differ in how they work and not only in "
    "wording, and each must still do what the request asks, within any limits it states. Do "
    "not write the final answer; give each idea in two or three sentences so that someone "
    "else can develop it."
)

# Each pass starts from a different one of these, so the passes differ in idea and not only
# in wording. A domain's angles are the moves that produce unusual work in that field.
ANGLES = {
    "general": (
        "Start from the opposite of the obvious approach and see where it leads.",
        "Treat it as a problem from a completely different field, such as biology, music or cooking.",
        "Assume the usual solution is forbidden. What is left?",
        "Look for the version of this that would make an expert laugh, then find what is true in it.",
        "Imagine it must be done with a tenth of the usual resources.",
        "Imagine it must work for a child, and then for someone a hundred years from now.",
        "Find the hidden assumption everyone makes about this, and drop it.",
        "Combine it with something that seems unrelated and make the combination the point.",
        "Push one aspect to an absurd extreme and keep what survives.",
        "Ask what a rival who wanted this to fail would least expect.",
        "Tell it as a story first, with a character who wants something, and take the idea from the story.",
        "Work backwards from the most striking possible result.",
    ),
    "writing": (
        "Give the telling to someone or something that would normally have no voice in it.",
        "Choose a form that seems wrong for the subject, such as a recipe, a manual or a letter, and make it fit.",
        "Start at the end or in the middle, and let the order carry the meaning.",
        "Leave out the very thing the piece is about, and make the reader feel its absence.",
        "Set a strict rule for the language, such as words of one syllable or no adjectives, and see what it forces.",
        "Put the subject in a time or a place where it does not belong.",
        "Take the tone opposite to the one the subject invites.",
        "Tell it as a story first, with a character who wants something, and take the idea from the story.",
        "Find the detail everyone would cut as unimportant, and build the piece on it.",
    ),
    "art": (
        "Limit the means severely: one colour, one shape, one instrument or one material.",
        "Change the scale: make it vast, or small enough to hold in a hand.",
        "Borrow the structure of another art, such as the rhythm of a song or the cutting of a film.",
        "Make the part that is usually hidden or thrown away the subject.",
        "Let chance or the audience decide part of it, and design what stays fixed.",
        "Carry a tradition faithfully into a place it has never been.",
        "Aim for the feeling opposite to the one the subject invites.",
        "Make it change over time, so that it is different on the second look.",
        "Push one aspect to an absurd extreme and keep what survives.",
    ),
    "engineering": (
        "Remove a part everyone assumes is needed, and make the rest do its work.",
        "Move the work to a different time: do it ahead, do it only when asked, or never do it.",
        "Move the work to a different place: another layer, another machine, or the user.",
        "Imagine ten thousand times the load, then one ten-thousandth, and take the design that suits each.",
        "Start from how it fails, and design the failure first.",
        "Use a mechanism from another field, such as biology, markets or plumbing.",
        "Give up exactness: allow an approximate or probable answer and see what that buys.",
        "Turn the control around: let the data, the caller or the surroundings drive what the design now drives.",
        "Imagine it must be done with a tenth of the usual resources.",
        "Find the hidden assumption everyone makes about this, and drop it.",
    ),
    "science": (
        "Assume the accepted explanation is wrong. What would have to be true instead?",
        "Look for the measurement nobody takes because it seems pointless.",
        "Carry a method over from a distant field and ask what it would show here.",
        "Take the oddity usually discarded as noise and treat it as the signal.",
        "Go to an extreme of scale, speed, temperature or time, where the usual rules strain.",
        "Design the cheapest test that could prove the idea wrong.",
        "Ask what the simplest organism, machine or model showing the effect would be.",
        "Swap cause and effect, and see whether the evidence still fits.",
    ),
    "business": (
        "Serve the customer everyone else turns away.",
        "Charge for something other than what is usually charged for, or give the main thing away.",
        "Take away the feature every rival competes on.",
        "Do it the way a completely different trade would, such as a restaurant, a library or an airline.",
        "Make the costliest part of the usual way unnecessary.",
        "Let the customer do part of the work, and ask what would make them glad to.",
        "Start from the complaint people have stopped making because they assume nothing can be done.",
        "Ask what a rival who wanted this to fail would least expect.",
    ),
}

# What the sorting ranks by. Brainstorming is the same whatever is favoured: the passes
# spread out, and the favour decides what is kept, what a later round is pushed towards and
# what the answer must hold on to.
FAVORS = {
    "novelty": {
        "by": "originality",
        "order": "most original first",
        "ranked": "the most original",
        "rank": (
            "keep the {keep} most original. Original means that few people given the same "
            "request would think of it; a familiar thing under a new name is not original. "
            "Do not prefer an idea for being safe."
        ),
        "push": "push it much further, cross it with one of the others, or find something stranger than all of them.",
        "develop": "keep what makes the idea unusual and do not replace it with a more conventional one.",
    },
    "practical": {
        "by": "how well they would work",
        "order": "most workable first",
        "ranked": "the most workable",
        "rank": (
            "keep the {keep} most likely to work well in practice. Judge each by whether it "
            "could be carried out with ordinary means, what it would cost, and what could go "
            "wrong with it. Between two that would work equally well, prefer the one fewer "
            "people would think of."
        ),
        "push": "work out what would stop it and get round that, cross it with one of the others, or find something that would work better than all of them.",
        "develop": "keep the way the idea works and do not replace it with a different approach.",
    },
    "simple": {
        "by": "simplicity",
        "order": "simplest first",
        "ranked": "the simplest",
        "rank": (
            "keep the {keep} simplest. Simple means few parts, few special cases and nothing "
            "that could be taken away; an idea that is short to describe but hard to carry "
            "out is not simple. Between two equally simple, prefer the one fewer people "
            "would think of."
        ),
        "push": "take something away from it and see whether it still works, cross it with one of the others, or find something simpler than all of them.",
        "develop": "keep the idea as simple as it is and do not add parts it does not need.",
    },
    "balanced": {
        "by": "originality among those that would work",
        "order": "best first",
        "ranked": "the most original of those that would work",
        "rank": (
            "discard each one that could not be carried out with ordinary means, then keep "
            "the {keep} most original of the rest. Original means that few people given the "
            "same request would think of it; a familiar thing under a new name is not original."
        ),
        "push": "push it further without losing what makes it workable, cross it with one of the others, or find something both stranger and sounder than all of them.",
        "develop": "keep what makes the idea unusual and do not replace it with a more conventional one.",
    },
}

GO_FURTHER = (
    "These ideas were kept from the last round, {order}:\n\n{ideas}\n\n"
    "Do not repeat them. Start from idea {seed}: {push}"
)

SORT_SYSTEM = (
    "You are sorting brainstorm notes. The notes were written quickly and contain mistakes "
    "and some nonsense. Work in this order.\n"
    "1. Say what the request asks for and every limit it sets (length, number, format).\n"
    "2. Find the distinct ideas in the notes and discard each one that would not achieve "
    "that. An idea that turns the request into a different task is discarded however "
    "interesting it is. So is one too vague to carry out from its description alone.\n"
    "3. Of the ideas left, {rank}\n"
    "Reply in exactly this form and nothing else, {order}:\n"
    "GOAL: one sentence with what the request asks for and its limits.\n"
    "IDEA 1: a short name. Three or four sentences that say exactly how it works.\n"
    "(and so on, {keep} ideas in all)"
)

DEVELOP_NOTE = (
    "[The idea below was ranked {ranked} after {rounds} of brainstorming. Develop "
    "it into the answer to the request above. The answer must do what the request asks and "
    "stay within every limit it sets; that comes first.{goal} Within that, {develop} Fix "
    "whatever in it does not work.]"
)


@dataclass
class CreativeSpec:
    prompt: str
    passes: int
    temperature: float
    min_p: float
    rounds: int = 1
    keep: int = 3
    domain: str = "general"
    favor: str = "novelty"


USAGE = "/creative [N] [r=ROUNDS] [k=KEEP] [t=TEMP] [p=MIN_P] [domain=D] [favor=F] <prompt>"


def parse_command(
    line: str,
    *,
    passes: int,
    temperature: float,
    min_p: float,
    rounds: int = 1,
    keep: int = 3,
    domain: str = "general",
    favor: str = "novelty",
) -> Tuple[Optional[CreativeSpec], str]:
    """The text after ``/creative`` (see ``USAGE``) as a spec, or ``(None, problem)``.

    ``line`` is what follows the command name. The leading options may come in any order;
    the first word that is not one starts the prompt.
    """
    rest = (line or "").strip()
    while rest:
        word, _, after = rest.partition(" ")
        m = re.fullmatch(r"(?i)([tp])=(\d+(?:\.\d+)?)|([rk])=(\d+)", word)
        named = re.fullmatch(r"(?i)(domain|favor)=(\S*)", word)
        if named and named.group(1).lower() == "domain":
            domain = named.group(2)
        elif named:
            favor = named.group(2)
        elif word.isdigit():
            passes = int(word)
        elif m and (m.group(1) or "").lower() == "t":
            temperature = float(m.group(2))
        elif m and m.group(1):
            min_p = float(m.group(2))
        elif m and m.group(3).lower() == "r":
            rounds = int(m.group(4))
        elif m:
            keep = int(m.group(4))
        else:
            break
        rest = after.strip()
    if not rest:
        return None, "Usage: " + USAGE
    if not 1 <= rounds <= 6:
        return None, "/creative: the number of rounds must be from 1 to 6."
    if not 1 <= keep <= 8:
        return None, "/creative: the number of ideas kept must be from 1 to 8."
    if not 1 <= passes <= 12:
        return None, "/creative: the number of passes must be from 1 to 12."
    if not 0 <= temperature <= 5:
        return None, "/creative: the temperature must be from 0 to 5 (0 leaves sampling as the server has it)."
    if not 0 <= min_p < 1:
        return None, "/creative: min_p must be at least 0 and below 1."
    domain, favor = str(domain).strip().lower(), str(favor).strip().lower()
    if domain not in ANGLES:
        return None, f"/creative: the domain must be one of {', '.join(ANGLES)}."
    if favor not in FAVORS:
        return None, f"/creative: favor must be one of {', '.join(FAVORS)}."
    return CreativeSpec(rest, passes, temperature, min_p, rounds, keep, domain, favor), ""


def pass_messages(prompt: str, angle: str, kept: Optional[List[str]] = None, seed: int = 0, favor: str = "novelty") -> list:
    """What one hot pass is asked. ``kept`` are the ideas of the round before; ``seed``
    says which of them (from 0) this pass starts from."""
    text = prompt
    if kept:
        ideas = "\n\n".join(f"{i}. {idea}" for i, idea in enumerate(kept, 1))
        text += "\n\n" + GO_FURTHER.format(ideas=ideas, seed=seed % len(kept) + 1, order=FAVORS[favor]["order"], push=FAVORS[favor]["push"])
    return [
        {"role": "system", "content": BRAINSTORM_SYSTEM},
        {"role": "user", "content": f"{text}\n\nAngle for this pass: {angle}"},
    ]


def chat_once(
    profile, messages: list, *, temperature: float, min_p: float = 0.0, hot: bool, ollama_host: str, ollama_model: str
) -> Tuple[str, str]:
    """One request outside the conversation: ``(reasoning, reply)``. Raises when it fails.

    ``hot`` is a brainstorming pass: thinking on and the server's own sampling filters off.
    Otherwise it is a sorting pass: no thinking, and sampling left as the server has it.
    A hot pass with ``temperature`` 0 also leaves sampling to the server, temperature
    included: the same pass without the heat.
    """
    sampling: dict = {}
    if hot and temperature > 0:
        sampling = dict(_OPEN_SAMPLING)
        if min_p > 0:
            sampling["min_p"] = min_p
    if temperature > 0:
        sampling["temperature"] = temperature
    if getattr(profile, "backend", "") == "hosted":
        from agentlib.llm import openai_compat

        base = (profile.base_url or "").rstrip("/")
        body = {
            "model": profile.model,
            "messages": openai_compat.to_openai_messages(messages),
            "stream": False,
            "max_tokens": PASS_MAX_TOKENS,
            **sampling,
        }
        openai_compat.apply_thinking(body, base, hot)
        r = requests.post(f"{base}/chat/completions", json=body, headers=openai_compat.headers(base, profile.api_key), timeout=900)
        raise_for_status_with_reason(r)
        msg = ((r.json().get("choices") or [{}])[0]).get("message") or {}
        return str(msg.get("reasoning_content") or msg.get("thinking") or ""), str(msg.get("content") or "")
    options = {"num_predict": PASS_MAX_TOKENS, **sampling}
    body = {"model": ollama_model, "messages": messages, "stream": False, "think": hot, "options": options}
    r = requests.post(f"{ollama_host.rstrip('/')}/api/chat", json=body, timeout=900)
    if r.status_code == 400:  # a model without thinking: the reply alone is the material
        body.pop("think")
        r = requests.post(f"{ollama_host.rstrip('/')}/api/chat", json=body, timeout=900)
    raise_for_status_with_reason(r)
    msg = r.json().get("message") or {}
    return str(msg.get("thinking") or ""), str(msg.get("content") or "")


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "\n[... cut short]"


def notes_text(notes: List[dict]) -> str:
    parts = []
    for i, n in enumerate(notes, 1):
        parts.append(f"--- Pass {i} (angle: {n['angle']}) ---")
        if n["reasoning"]:
            parts.append("Thinking:\n" + n["reasoning"])
        if n["reply"]:
            parts.append("Ideas:\n" + n["reply"])
    return "\n".join(parts)


_IDEA_MARK = r"(?im)^[ \t>*#-]*IDEA\s*\d+\s*[:.)\u2014\u2013-]+[ \t*]*"
# What a model writes when it ignores the form: a numbered or bold title on a line of its own.
_TITLE_MARK = r"(?m)^[ \t]*(?=(?:#{1,4}[ \t]+|\d+[.)][ \t]+\S|\*\*[^*\n]+\*\*))"


def parse_ideas(text: str) -> List[str]:
    """The ideas in a sorting reply, in its order.

    Each ``IDEA n:`` runs to the next one. A reply without those marks is split at its
    titles instead (numbered, bold or heading lines), so three ideas stay three.
    """
    text = text or ""
    if re.search(_IDEA_MARK, text):
        parts = re.split(_IDEA_MARK, text)[1:]
    else:
        text = re.sub(r"(?im)^[ \t>*#-]*GOAL\s*:.*$", "", text)
        parts = [p for p in re.split(_TITLE_MARK, text) if len(p.split()) > 3]
        if len(parts) < 2:
            return []
    out = []
    for part in parts:
        flat = re.sub(r"^(?:#{1,4}|\d+[.)])\s+", "", " ".join(part.split()))
        flat = flat.replace("**", "").strip()
        if flat:
            out.append(flat)
    return out


def parse_goal(text: str) -> str:
    """The ``GOAL:`` line of a sorting reply, or ``""``."""
    m = re.search(r"(?im)^[ \t>*#-]*GOAL\s*:\s*\**\s*(.+)$", text or "")
    return " ".join(m.group(1).replace("**", "").split()) if m else ""


def sort_messages(prompt: str, notes: List[dict], kept: List[str], keep: int, favor: str = "novelty") -> list:
    body = f"The request:\n{prompt}\n\n"
    if kept:
        body += "Ideas kept from earlier rounds (they compete with the new ones):\n"
        body += "\n".join(f"- {idea}" for idea in kept) + "\n\n"
    body += "Brainstorm notes:\n" + notes_text(notes)
    system = SORT_SYSTEM.format(keep=keep, rank=FAVORS[favor]["rank"].format(keep=keep), order=FAVORS[favor]["order"])
    return [{"role": "system", "content": system}, {"role": "user", "content": body}]


def evolve(
    spec: CreativeSpec,
    hot: Callable[[list], Tuple[str, str]],
    cool: Callable[[list], Tuple[str, str]],
    *,
    progress: Callable[[str], None] = lambda _t: None,
    show: Callable[[str], None] = lambda _t: None,
    rng: Optional[random.Random] = None,
    log: Optional[List[List[str]]] = None,
) -> Tuple[List[str], str]:
    """Run the rounds. Returns the ideas kept at the end, best first by ``spec.favor``, and the
    request's goal and limits as the last sorting pass put them (``""`` if it did not).

    A round is ``spec.passes`` hot passes and one sorting pass. A failed hot pass is left
    out; a round in which none worked, or whose sorting failed, ends the run with what the
    rounds before it kept (nothing, if it was the first). ``log``, when given, receives
    each round's kept ideas in turn.
    """
    rng = rng or random.Random()
    kept: List[str] = []
    goal = ""
    heat = f"at temperature {spec.temperature:g}" if spec.temperature > 0 else "with the server's own sampling"
    for rnd in range(1, spec.rounds + 1):
        where = f"round {rnd} of {spec.rounds}, " if spec.rounds > 1 else ""
        pool = ANGLES[spec.domain]
        angles = rng.sample(pool, k=min(spec.passes, len(pool)))
        notes: List[dict] = []
        for i in range(spec.passes):
            angle = angles[i % len(angles)]
            progress(f"Brainstorming: {where}pass {i + 1} of {spec.passes} {heat}…")
            try:
                reasoning, reply = hot(pass_messages(spec.prompt, angle, kept, seed=i, favor=spec.favor))
            except Exception as e:
                progress(f"Brainstorming pass {i + 1} failed: {e}")
                continue
            if not (reasoning.strip() or reply.strip()):
                progress(f"Brainstorming pass {i + 1} returned nothing.")
                continue
            note = {"angle": angle, "reasoning": _clip(reasoning, PASS_NOTE_CHARS), "reply": _clip(reply, PASS_NOTE_CHARS)}
            notes.append(note)
            show(f"── {where}pass {i + 1}: {angle}\n{note['reasoning']}\n\n{note['reply']}\n\n")
        if not notes:
            break
        progress(f"Sorting the ideas by {FAVORS[spec.favor]['by']} ({where.rstrip(', ') or 'one round'})…")
        try:
            _, ranking = cool(sort_messages(spec.prompt, notes, kept, spec.keep, spec.favor))
        except Exception as e:
            progress(f"Sorting failed: {e}")
            break
        ideas = parse_ideas(ranking)[: spec.keep]
        if not ideas and ranking.strip():
            ideas = [_clip(ranking, PASS_NOTE_CHARS)]  # not in the form asked for: keep it whole
        if not ideas:
            break
        kept, goal = ideas, parse_goal(ranking) or goal
        if log is not None:
            log.append(list(kept))
        show(f"══ kept after {where.rstrip(', ') or 'sorting'}:\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(kept, 1)) + "\n\n")
    return kept, goal


def develop_request(spec: CreativeSpec, ideas: List[str], goal: str = "") -> str:
    """The request for the ordinary turn: the prompt, then the one idea to develop."""
    rounds = "one round" if spec.rounds == 1 else f"{spec.rounds} rounds"
    favor = FAVORS[spec.favor]
    note = DEVELOP_NOTE.format(
        rounds=rounds, goal=f" As the sorting put it: {goal}" if goal else "", ranked=favor["ranked"], develop=favor["develop"]
    )
    return f"{spec.prompt}\n\n{note}\n\n{ideas[0]}"


IDEA_NOTE_CHARS = 700
OTHERS_NOTE = (
    "(For later questions only: the brainstorming also kept the ideas below. They were not "
    "developed and are not part of this request.)"
)


def considered(log: List[List[str]]) -> List[str]:
    """Every idea a round kept, without repeats: the last round's first (the developed idea
    leads), then earlier rounds' ideas that did not survive."""
    out: List[str] = []
    seen = set()
    for kept in reversed(log):
        for idea in kept:
            key = " ".join(idea.split()).lower()
            if key and key not in seen:
                seen.add(key)
                out.append(idea)
    return out


def ideas_text(ideas: List[str], limit: Optional[int] = None) -> str:
    return "\n".join(f"{i}. {_clip(t, limit) if limit else t}" for i, t in enumerate(ideas, 1))


def remember_in_conversation(messages: list, request: str, ideas: List[str]) -> bool:
    """Add the ideas that were not developed to the stored request, so a later question about
    them can be answered. Done after the answer, so they cannot water the answer down."""
    others = ideas[1:]
    if not others:
        return False
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "user" and m.get("content") == request:
            m["content"] = f"{request}\n\n{OTHERS_NOTE}\n{ideas_text(others, IDEA_NOTE_CHARS)}"
            return True
    return False


_LAST_RUN = "_creative_last_ideas"

# --- the command ------------------------------------------------------------------------------


def _config(session) -> dict:
    vals = dict(_DEFAULTS)
    st = getattr(session, "settings", None)
    raw = st.get(("extensions", EXTENSION_SETTINGS_ID)) if st is not None else None
    if isinstance(raw, dict):
        for k, default in _DEFAULTS.items():
            try:
                vals[k] = type(default)(raw[k]) if k in raw else default
            except (TypeError, ValueError):
                vals[k] = default
    return vals


def _cmd_creative(session, rest: str) -> SessionLineResult:
    if rest.strip().lower() == "ideas":
        last = getattr(session, _LAST_RUN, None)
        if not last:
            return SessionLineResult(output="/creative ideas: no /creative request has been run in this session.")
        return SessionLineResult(
            output=f"Ideas kept while brainstorming {last['prompt']!r} (the first was developed):\n\n" + ideas_text(last["ideas"])
        )
    cfg = _config(session)
    spec, problem = parse_command(
        rest,
        passes=cfg["passes"],
        temperature=cfg["temperature"],
        min_p=cfg["min_p"],
        rounds=cfg["rounds"],
        keep=cfg["keep"],
        domain=cfg["domain"],
        favor=cfg["favor"],
    )
    if spec is None:
        return SessionLineResult(output=problem)
    if not callable(getattr(session, "execute_line", None)):
        return SessionLineResult(output="/creative: this host cannot run it (the session has no execute_line).")
    prof = session.primary_profile
    st = session.settings
    where = {
        "ollama_host": st.get_str(("ollama", "host"), "http://localhost:11434"),
        "ollama_model": effective_ollama_model_from_profile(prof, st.get_str(("ollama", "model"), "qwen3.6:latest")),
    }
    progress = getattr(session, "_agent_progress", None) or sink_print_compat

    def show(text: str) -> None:
        sink_emit({"type": "thinking", "text": text, "end": "", "partial": True})

    log: List[List[str]] = []
    ideas, goal = evolve(
        spec,
        lambda msgs: chat_once(prof, msgs, temperature=spec.temperature, min_p=spec.min_p, hot=True, **where),
        lambda msgs: chat_once(prof, msgs, temperature=0.3, hot=False, **where),
        progress=progress,
        show=show,
        log=log,
    )
    sink_emit({"type": "thinking_done"})
    if not ideas:
        return SessionLineResult(output="/creative: the brainstorming produced no idea to work from; nothing was asked.")
    progress(f"Developing the idea ranked {FAVORS[spec.favor]['ranked']}…")
    request = develop_request(spec, ideas, goal)
    res = session.execute_line(request)
    every = considered(log) or list(ideas)
    try:
        setattr(session, _LAST_RUN, {"prompt": spec.prompt, "ideas": every})
        remember_in_conversation(getattr(session, "messages", None), request, every)
    except Exception:  # noqa: BLE001 - the answer is already given; remembering is a courtesy
        pass
    answer = str(res.get("answer") or "") if isinstance(res, dict) else ""
    # A host that showed the answer as it was written has it already; otherwise hand it back.
    shown = isinstance(res, dict) and bool(res.get("answer_streamed"))
    return SessionLineResult(output="" if shown else answer)


def describe_repl_load_options() -> str:
    return "extensions/creative.py takes no load options. Settings: /show creative."


def register_repl(_session, registry: ReplExtensionRegistry):
    registry.register_help(
        USAGE + " — brainstorm in rounds, keep the best idea that answers the request "
        "(the most original, unless favor= says otherwise), then develop it."
    )
    registry.register_help("/creative ideas — list the ideas the last /creative request kept.")
    registry.register_command("creative", _cmd_creative)
    registry.register_settings(EXTENSION_SETTINGS_ID, _DEFAULTS, help=_SETTINGS_HELP)
    return None
