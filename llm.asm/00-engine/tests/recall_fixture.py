"""Seeded passkey-recall cases for long-context 00-engine benchmarks.

A case is one user turn: a long, generated record with three unique six-digit
passkeys near 10%, 50% and 90% of the prompt, followed by a request for the
three values in order.  The prompt is tokenized with the same tokenizer and
chat template the runtime uses (``lookatmyquant/runtime_mlx/runtime.py``
``encode_messages``), so its token count is the exact budget the engine sees.

``make_case`` returns ``(prompt_ids, passkeys)``.  ``score`` checks a model
reply: the three values must appear, in order, and no extra six-digit value
may appear.  Separators around a value (commas, spaces, dashes, Unicode
digits) are treated as formatting, not content.

Only tokenizer work happens here; no model is loaded and no GPU is used.
"""

from __future__ import annotations

import random
import re
from typing import Any

MIN_PROMPT_TOKENS = 256
MAX_PROMPT_TOKENS = 262_112
FAMILIES = ("qwen", "inkling")

_QUESTION = "Question: Reply with the three passkey values in order."
_PASSKEY_AT = (0.10, 0.50, 0.90)

# Filler vocabulary.  Records are assembled from several templates and these
# pools so long prompts do not collapse into one repeated sentence.
_PLACES = [
    "the north yard", "dock seven", "the east warehouse", "berth twelve",
    "the lower terrace", "the old pump house", "platform four", "the west annex",
    "shed nineteen", "the river gate", "the central corridor", "bay twenty-two",
    "the loading floor", "the cold store", "the south ramp",
]
_PEOPLE = [
    "Mira Holt", "Dev Rao", "Ines Park", "Tomas Vale", "Ada Nkem", "Rui Sato",
    "Leah Frost", "Omar Haddad", "June Alvi", "Piet Novak", "Nia Okoro",
    "Eli Marsh", "Sana Iqbal", "Bo Lind",
]
_OBJECTS = [
    "pressure gauge", "coolant line", "spare valve", "cable tray",
    "inspection hatch", "return pump", "filter housing", "sensor bracket",
    "seal ring", "access panel", "drain cover", "drive belt", "level float",
    "vent grille", "junction box",
]
_VERBS = [
    "checked", "logged", "inspected", "replaced", "marked", "measured",
    "tested", "cleared", "adjusted", "recorded", "reviewed", "sealed",
]
_ADJECTIVES = [
    "steady", "nominal", "slightly warm", "clear", "within tolerance",
    "unchanged", "clean", "loose", "damp", "intact", "quiet", "stable",
]
_TASKS = [
    "a routine inspection", "a pressure test", "a filter swap", "a leak check",
    "a calibration pass", "a visual survey", "a seal replacement",
    "a sensor reset",
]
_STATES = [
    "complete", "pending review", "within limits", "ready for service",
    "flagged for follow-up",
]
_SHIFTS = ["morning", "afternoon", "evening", "night"]
_GROUPS = [
    "the maintenance desk", "the shift lead", "the planning office",
    "the safety team", "the records clerk", "the duty engineer",
]

_TEMPLATES = [
    "Record {i:05d}: At {hh:02d}:{mm:02d}, {person} {verb} the {obj} near {place} after {task}; the reading was {adj}.",
    "Field note {i:05d}: {person} {verb} {place} during the {shift} shift and found the {obj} {adj}; no fault was raised.",
    "Maintenance log {i:05d}: {task} at {place} took {n} minutes, and {person} left the {obj} {state}.",
    "Observation {i:05d}: The {obj} in {place} was {adj} when {person} {verb} it; the {shift} crew noted no change.",
    "Archive entry {i:05d}: {person} recorded {n} cycles on the {obj} at {place} and sent the sheet to {group}.",
    "Shift summary {i:05d}: {person} {verb} {place} before the {shift} handover, then updated {group} about the {obj}.",
    "Inspection card {i:05d}: The {obj} near {place} looked {adj} after {task}, so {person} marked it {state}.",
]

_SHORT = [
    "The {obj} stayed {adj}.",
    "{person} {verb} the {obj}.",
    "Later, {task} followed.",
    "The {shift} crew saw no change.",
    "A note reached {group}.",
]

_MICRO = [
    "No change.",
    "Nothing moved.",
    "The log was closed.",
    "It stayed {adj}.",
    "{person} agreed.",
    "The note was filed.",
    "No fault was raised.",
    "The check passed.",
]

# Single-token words used to close the last few tokens of a budget.  They are
# filtered against the live tokenizer, so only genuinely one-token entries are
# used and the count stays exact across families.
_PAD_WORDS = """
alpha bravo cedar delta ember falcon granite harbor ivory jasper kettle lunar
meadow nectar onyx pepper quartz raven saffron timber umber violet willow xenon
yarrow zephyr amber birch cobalt dune elm fjord grove hazel iris juniper kelp
lily moss north oasis pine quill reed slate thistle upland vale wren yew zinc
acorn bramble cinder drift fern glade heath inlet junco knob ledge marsh nook
orchid plume ridge sage thorn vista wisp yoke able bold calm crisp eager fair
grand ideal keen light mild neat open plain quick rare soft tidy urban vast warm
young brisk clean dry firm gold hard iron jade lime mint navy olive pearl rose
ruby sand snow steel teal wax ash bay clay coal coral cream dusk dawn eve noon
tide wave wind rain hail mist frost dew sun moon star sky sea lake pond brook
creek river stone rock peak hill mesa cliff cave cove gulf isle reef shoal
plain field farm ranch barn shed mill forge anvil hammer chisel lathe drill saw
plane file rasp vise clamp bolt nut screw nail pin rod wire mesh coil spring
gear wheel axle crank lever pulley rope chain link hook latch hinge lock key
seal gasket valve pipe hose pump tank drum crate box cart tray rack shelf bin
tub pail jug flask vial spool reel bobbin thread needle cloth wool silk linen
cotton canvas burlap twine cord cable tape ribbon lace braid knot loop stitch
seam hem cuff collar sleeve pocket button zip clasp buckle strap belt sash
scarf glove mitten sock boot shoe sole heel toe cap brim visor crown band ring
stud bead gem opal topaz agate ebony teak oak elm ash birch maple beech willow
aspen cedar fir spruce larch holly hazel alder palm fern moss lichen ivy vine
rush sedge grass clover daisy rose lily iris violet pansy poppy aster phlox
lupin sage mint basil thyme dill fennel cumin clove nutmeg ginger pepper salt
sugar flour yeast honey syrup cocoa coffee tea water juice milk cream butter
cheese bread toast grain wheat oat rye barley corn rice bean pea lentil soy nut
seed pip fruit apple pear plum peach cherry berry grape melon lemon orange
mango guava fig date olive tomato potato carrot turnip radish beet onion leek
garlic chive shallot celery lettuce spinach kale cabbage sprout mushroom
""".split()


def load_tokenizer(model_dir: str) -> Any:
    """Load the tokenizer the MLX runtime would use for ``model_dir``."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_dir)


def _family_salt(family: str) -> int:
    return 0 if family == "qwen" else 1 << 20


def _seed(seed: int, family: str, salt: int) -> int:
    return (seed * 1_000_003) ^ (salt * 97) ^ _family_salt(family)


def _template_kwargs(tokenizer: Any) -> dict[str, Any]:
    """Keyword the runtime passes for thinking-off generation."""
    template = getattr(tokenizer, "chat_template", "") or ""
    if "reasoning_effort" in template:
        return {"reasoning_effort": "none"}
    return {"enable_thinking": False}


def _apply_chat(tokenizer: Any, content: str, *, tokenize: bool) -> Any:
    messages = [{"role": "user", "content": content}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=tokenize,
            add_generation_prompt=True,
            **_template_kwargs(tokenizer),
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=tokenize, add_generation_prompt=True
        )


def _unwrap_ids(encoded: Any) -> list[int]:
    if isinstance(encoded, str):
        raise TypeError("expected token ids, got a string")
    if isinstance(encoded, dict) and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    return [int(token) for token in encoded]


def _prompt_ids(tokenizer: Any, content: str) -> list[int]:
    return _unwrap_ids(_apply_chat(tokenizer, content, tokenize=True))


def _rendered(tokenizer: Any, content: str) -> str:
    text = _apply_chat(tokenizer, content, tokenize=False)
    assert isinstance(text, str)
    return text


def _unit(rng: random.Random) -> str:
    if rng.random() < 0.30:
        return rng.choice(_SHORT).format(
            obj=rng.choice(_OBJECTS),
            adj=rng.choice(_ADJECTIVES),
            person=rng.choice(_PEOPLE),
            verb=rng.choice(_VERBS),
            task=rng.choice(_TASKS),
            shift=rng.choice(_SHIFTS),
            group=rng.choice(_GROUPS),
        )
    return rng.choice(_TEMPLATES).format(
        i=rng.randint(1, 99_999),
        hh=rng.randint(0, 23),
        mm=rng.randint(0, 59),
        person=rng.choice(_PEOPLE),
        verb=rng.choice(_VERBS),
        obj=rng.choice(_OBJECTS),
        place=rng.choice(_PLACES),
        task=rng.choice(_TASKS),
        adj=rng.choice(_ADJECTIVES),
        state=rng.choice(_STATES),
        shift=rng.choice(_SHIFTS),
        group=rng.choice(_GROUPS),
        n=rng.randint(2, 240),
    )


def _micro(rng: random.Random) -> str:
    return rng.choice(_MICRO).format(
        adj=rng.choice(_ADJECTIVES),
        person=rng.choice(_PEOPLE),
    )


def _fill(tokenizer: Any, rng: random.Random, target: int) -> str:
    """Generate natural filler close to ``target`` tokens without overshooting.

    Segments are measured with a leading space because they are joined with
    spaces in the prompt; that keeps the estimate additive at boundaries.  A
    handful of short candidates close the last few tokens, so segments do not
    end in long artificial word lists.
    """
    if target <= 0:
        return ""
    parts: list[str] = []
    total = 0
    while total < target:
        remaining = target - total
        unit = _unit(rng)
        size = len(tokenizer.encode(" " + unit))
        if size > remaining:
            best: tuple[str, int] | None = None
            for _ in range(40):
                candidate = _micro(rng) if rng.random() < 0.7 else _unit(rng)
                candidate_size = len(tokenizer.encode(" " + candidate))
                if candidate_size <= remaining and (best is None or candidate_size > best[1]):
                    best = (candidate, candidate_size)
                    if candidate_size == remaining:
                        break
            if best is None:
                break
            unit, size = best
        parts.append(unit)
        total += size
    return " ".join(parts)


def _compose(
    segments: tuple[str, str, str, str],
    statements: list[str],
    pad: list[str],
    question: str,
) -> str:
    a, b, c, tail = segments
    parts = [a, statements[0], b, statements[1], c, statements[2], tail, " ".join(pad), question]
    return " ".join(part for part in parts if part)


def _code_positions(tokenizer: Any, content: str, codes: list[str]) -> tuple[list[int], int]:
    """Token index of each code and the total prompt length."""
    rendered = _rendered(tokenizer, content)
    encoded = tokenizer.backend_tokenizer.encode(rendered, add_special_tokens=False)
    ids = encoded.ids
    offsets = encoded.offsets
    positions = []
    for code in codes:
        char = rendered.index(code)
        positions.append(next(i for i, (start, end) in enumerate(offsets) if start <= char < end))
    return positions, len(ids)


def _prefix_tokens(tokenizer: Any, probe: str) -> int:
    """Number of template tokens before the user content starts."""
    rendered = _rendered(tokenizer, probe)
    if rendered.count(probe) != 1:
        raise ValueError("prefix probe is ambiguous in the chat template")
    offsets = tokenizer.backend_tokenizer.encode(rendered, add_special_tokens=False).offsets
    char = rendered.index(probe)
    return next(i for i, (start, end) in enumerate(offsets) if start <= char < end)


def make_case(tokenizer: Any, prompt_tokens: int, seed: int, family: str) -> tuple[list[int], list[str]]:
    """Build one recall case of exactly ``prompt_tokens`` prompt tokens.

    ``family`` selects the tokenizer/chat-template family ("qwen" or
    "inkling") and salts the generated record so the same seed is still
    deterministic per family.  Returns the chat-template prompt ids and the
    three passkeys, in order.
    """
    if family not in FAMILIES:
        raise ValueError(f"family must be one of {FAMILIES}, got {family!r}")
    if not MIN_PROMPT_TOKENS <= prompt_tokens <= MAX_PROMPT_TOKENS:
        raise ValueError(
            f"prompt_tokens must be in [{MIN_PROMPT_TOKENS}, {MAX_PROMPT_TOKENS}], "
            f"got {prompt_tokens}"
        )

    budget = int(prompt_tokens)
    rng = random.Random(_seed(seed, family, 0))
    pad_pool = [w for w in _PAD_WORDS if len(tokenizer.encode(" " + w)) == 1]
    pad_rng = random.Random(_seed(seed, family, 5))
    pad_rng.shuffle(pad_pool)

    codes: list[str] = []
    while len(codes) < 3:
        code = f"{rng.randint(100_000, 999_999)}"
        if code not in codes:
            codes.append(code)
    statements = [
        f"For reference, the first passkey is {codes[0]}.",
        f"For reference, the second passkey is {codes[1]}.",
        f"For reference, the third passkey is {codes[2]}.",
    ]

    base = len(_prompt_ids(tokenizer, ""))
    prefix = _prefix_tokens(tokenizer, pad_pool[0])
    suffix = base - prefix
    question_tokens = len(_prompt_ids(tokenizer, _QUESTION)) - base
    statement_tokens = [len(_prompt_ids(tokenizer, text)) - base for text in statements]

    p1 = round(_PASSKEY_AT[0] * budget)
    p2 = round(_PASSKEY_AT[1] * budget)
    # The closing question and template suffix have to fit after the last
    # passkey; keep 90% when the budget allows and move it earlier otherwise.
    p3 = min(
        round(_PASSKEY_AT[2] * budget),
        max(p1 + 64, budget - question_tokens - suffix - 4),
    )
    targets = [p1, p2, p3]

    a = max(0, p1 - prefix)
    b = max(0, p2 - p1 - statement_tokens[0])
    c = max(0, p3 - p2 - statement_tokens[1])
    tail = max(0, budget - p3 - statement_tokens[2] - question_tokens - suffix)

    segments = ("", "", "", "")
    pad: list[str] = []
    content = ""
    for attempt in range(8):
        segments = (
            _fill(tokenizer, random.Random(_seed(seed, family, 1)), a),
            _fill(tokenizer, random.Random(_seed(seed, family, 2)), b),
            _fill(tokenizer, random.Random(_seed(seed, family, 3)), c),
            _fill(tokenizer, random.Random(_seed(seed, family, 4)), tail),
        )
        content = _compose(segments, statements, pad, _QUESTION)
        positions, length = _code_positions(tokenizer, content, codes)
        tolerance = max(4, int(0.003 * budget))
        if all(abs(positions[i] - targets[i]) <= tolerance for i in range(3)):
            break
        d1 = targets[0] - positions[0]
        d2 = targets[1] - positions[1] - d1
        d3 = targets[2] - positions[2] - (targets[1] - positions[1])
        a, b, c = max(0, a + d1), max(0, b + d2), max(0, c + d3)
        tail = max(0, tail + (budget - length) - (targets[2] - positions[2]))
    else:
        raise RuntimeError("could not place passkeys near the requested fractions")

    # Close the exact budget.  Short natural units get within a few tokens;
    # the last token or two come from distinct single-token words at the very
    # end of the tail, never in the middle of a record.
    for _ in range(12):
        content = _compose(segments, statements, pad, _QUESTION)
        length = len(_prompt_ids(tokenizer, content))
        delta = budget - length
        if delta == 0:
            break
        pad = []
        if delta > 0:
            if delta <= 8:
                pad = pad_pool[:delta]
            else:
                tail += delta
                segments = (
                    segments[0], segments[1], segments[2],
                    _fill(tokenizer, random.Random(_seed(seed, family, 4)), tail),
                )
        else:
            if tail + delta >= 0:
                tail += delta
                segments = (
                    segments[0], segments[1], segments[2],
                    _fill(tokenizer, random.Random(_seed(seed, family, 4)), tail),
                )
            else:
                shrink = -delta + tail
                c = max(0, c - shrink)
                tail = 0
                segments = (
                    segments[0], segments[1],
                    _fill(tokenizer, random.Random(_seed(seed, family, 3)), c),
                    "",
                )
    content = _compose(segments, statements, pad, _QUESTION)
    ids = _prompt_ids(tokenizer, content)
    if len(ids) != budget:
        raise RuntimeError(f"token budget mismatch: built {len(ids)}, wanted {budget}")
    return ids, codes


_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
_GROUPED = re.compile(r"(?<!\d)(\d{3})[, _\-\u2013\u2014](\d{3})(?!\d)")


def score(text: str, expected: list[str]) -> bool:
    """True when ``text`` gives exactly ``expected`` in order.

    Formatting around a value is ignored: Unicode digits are folded, and a
    six-digit value split by a comma, space, dash or underscore is joined.
    Numbers of other lengths are ignored (counts, record ids, years), while an
    extra value of the same length makes the answer wrong.
    """
    wanted = [str(value).strip() for value in expected]
    if not wanted or not all(value.isdigit() for value in wanted):
        return False
    normalized = text.translate(_DIGITS)
    normalized = _GROUPED.sub(lambda match: match.group(1) + match.group(2), normalized)
    lengths = {len(value) for value in wanted}
    found = [run for run in re.findall(r"\d+", normalized) if len(run) in lengths]
    return found == wanted
