"""The text interface: what the model reads (render) and how its reply becomes a tile (parse).

Every call sends one user message. It is rendered from a template file,
`prompts/<version>.txt`, which has two parts separated by a line `=====`:

    fixed part   instructions, goal and example grids. Identical for every call of a
                 participant and sent first, so that providers can cache it.
    state part   the round in play: the revealed tiles in click order, the status lines the
                 human participants saw, and the question.

A template contains named slots such as `{goal_task}`. A slot whose value is empty renders as
nothing: the blank lines around it collapse, so a template can leave out a paragraph by
leaving out its slot. The first version, `standard`, is the instruction text of Experiment 2
of Wu et al. (2018) adapted to text: tiles are named by coordinates instead of being clicked
with a mouse, colour is dropped, and money amounts are dropped.

What varies, and where it lives
    prompt version      a template file; a different wording is a new file, never an edit.
                        `standard` is the instruction text of the study; `board` also shows
                        the round as a drawn board (two dimensions only)
    memory              `memory_text`: the record of earlier grids that a memory arm puts
                        between the fixed part and the state (not part of a template)
    goal                `GOALS`: four strings per goal, the participants' own wording
    structure hint      the slot `{structure_hint}`: the sentence telling participants that
                        rewards are spatially clustered; a version without the slot omits it
    reply instruction   `REPLIES`: named variants chosen by the caller, not by the template
    everything else     `TEXT`: the sentences that depend on the shape of the grid

Coordinates. Inside the pipeline a tile is a flat 0-based index (`pipeline.task`). In the text
a tile is a tuple of integers counted from 1, one per axis: `(row, column)` on a
two-dimensional grid, `(c1, c2, ..., cd)` otherwise. `to_text` and `parse_reply` (and
`parse_probe` for belief probes) are the only places where the two are converted.

No concrete coordinate appears in the instructions as an example of an answer, because models
copy such examples.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .task import Example, ParticipantPlan, Round, TaskSpec, coords, tile_of

PROMPTS = Path(__file__).parent / "prompts"
SEPARATOR = "====="
DEFAULT_VERSION = "standard"
MAX_EXAMPLE_CELLS = 1000  # example grids are shown only if all of them together have at most this many tiles
THINK_WORDS = 100  # default word limit of the `think-aloud` reply instruction

GOALS: dict[str, dict[str, str]] = {
    "accumulation": {
        "task": "It is your task to gain as many points as possible across all {n_rounds} grids. "
                "You will be assigned a bonus based on your total score across all grids.",
        "header": "Goal: Gain as many points as possible.",
        "status": "Current Score: {score}",
        "reward": "Your reward will be based on the total points you earn, by revealing new "
                  "tiles and also by reclicking previously revealed tiles.",
    },
    "maximization": {
        "task": "It is your task to learn where the largest reward is in each of the {n_rounds} "
                "grids. You will be assigned a bonus based on the largest value you reveal in "
                "each grid.",
        "header": "Goal: Learn where the largest reward is.",
        "status": "Largest Reward Found: {best}",
        "reward": "Your reward will be based on the largest point value that is revealed in "
                  "each grid.",
    },
}
"""Per goal: the instruction paragraph, the header and status line above the grid, and the
reminder of what is rewarded. A goal changes these four strings and nothing else."""

REPLIES: dict[str, str] = {
    "answer-only": "Reply with exactly one line and nothing else, in this form, with numbers "
                   "in place of the names:",
    "think-aloud": "First think aloud in at most {words} words. Then end your reply with one "
                   "line in this form, with numbers in place of the names:",
}
"""Reply instructions by name. Each is followed by the line `ANSWER: (<axis names>)`."""

TEXT: dict[str, str] = {
    "structure_hint": "Important! Points are clustered along the grid, such that areas with "
                      "high-value points tend to appear close to each other and areas of "
                      "low-value points tend to appear close to each other.",
    "grid": "Each grid has {n_tiles} tiles, arranged as {sizes}. A tile is named by its "
            "coordinates {form}, one whole number for each position:",
    "axis": "{name}: from 1 to {size}",
    "nearby": "Two tiles are next to each other when their coordinates differ by 1 in one "
              "position and are equal in every other position. The smaller the differences "
              "between the coordinates of two tiles, the closer the tiles are to each other.",
    "examples": "Below, we show some examples of what the distribution of points are like, "
                "with higher numbers indicating higher point values. Each example is a fully "
                "revealed grid, not one of the grids you will explore.",
    "examples_table": "Each example is written as a table: one line for each {first}, and in "
                      "a line one number for each {second}.",
    "examples_list": "Each example is written as a list with one line for each tile: its "
                     "coordinates {form}, then its points.",
    "example_title": "Example {number}:",
    "history_start": "start (revealed for you): {tile} -> {points} points",
    "history_click": "click {click}: {tile} -> {points} points",
    "decision": "Which tile do you click next?",
    "answer_line": "ANSWER: {form}",
    "probe": "Do not click a tile now. Instead, for each tile listed below, estimate how many "
             "points a click on it would give. Give your best estimate, and a low and a high "
             "value such that you are 80% sure that the points lie between them. Reply with "
             "exactly one line for each listed tile and nothing else, in this form, with "
             "numbers in place of the names:",
    "probe_line": "{form}: estimate, low, high",
    "probe_tiles": "Tiles:",
}
"""Every other sentence that code puts into a prompt. Part of the prompt hash."""

BOARD: dict[str, str] = {"hidden": "."}
"""Strings of the drawn board (slot `{board}`): how a tile that is not revealed is shown. Part
of the prompt hash of the versions that draw a board, and of no other."""

MEMORY: dict[str, str] = {
    "intro_one": "You have already finished grid 1. This is everything that was revealed on it, "
                 "in the order of your clicks.",
    "intro_many": "You have already finished grids 1 to {n}. This is everything that was revealed "
                  "on each of them, in the order of your clicks.",
    "title": "Grid {number} ({horizon} clicks):",
}
"""Strings of the record of earlier grids that a memory arm puts between the instructions and
the current grid (`memory_text`). Part of the settings of memory arms (`memory_hash`), not of
the prompt hash, so that a prompt version means the same with and without memory."""

AXIS_NAMES: dict[int, tuple[str, ...]] = {2: ("row", "column")}
"""Axis names by number of dimensions; any other dimension uses `c1, c2, ...`."""

_SLOT = re.compile(r"\{([a-z_]+)\}")


# --------------------------------------------------------------------------------------
# Templates and the prompt hash
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=None)
def load_template(version: str = DEFAULT_VERSION) -> tuple[str, str]:
    """The fixed part and the state part of a prompt version, with `\\n` line ends."""
    path = PROMPTS / f"{version}.txt"
    if not path.is_file():
        raise ValueError(f"unknown prompt version {version!r}: no file {path.name} in pipeline/prompts")
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    parts = text.split(f"\n{SEPARATOR}\n")
    if len(parts) != 2:
        raise ValueError(f"{path.name} must contain exactly one line {SEPARATOR!r}")
    return parts[0], parts[1]


def prompt_hash(version: str = DEFAULT_VERSION) -> str:
    """SHA-256 of everything that words a prompt: the template and the named strings."""
    parts = [version, *load_template(version), GOALS, REPLIES, TEXT,
             {str(k): v for k, v in AXIS_NAMES.items()}, MAX_EXAMPLE_CELLS]
    if draws_board(version):
        parts.append(BOARD)
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def draws_board(version: str = DEFAULT_VERSION) -> bool:
    """True if the prompt version shows the round as a drawn board besides the list of clicks."""
    return "{board}" in load_template(version)[1]


def _fill(template: str, values: Mapping[str, object]) -> str:
    """Put the values into the slots; empty slots leave no blank lines behind."""

    def value(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in values:
            raise KeyError(f"the template has a slot {{{name}}} that the prompt module does not fill")
        return str(values[name])

    return re.sub(r"\n{3,}", "\n\n", _SLOT.sub(value, template)).strip("\n")


# --------------------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------------------


def axis_names(n_dims: int) -> tuple[str, ...]:
    """Names of the axes in the text: `("row", "column")` in two dimensions, else `c1..cd`."""
    return AXIS_NAMES.get(n_dims, tuple(f"c{i + 1}" for i in range(n_dims)))


def answer_form(shape: Sequence[int]) -> str:
    """The coordinate tuple with names in place of numbers, e.g. `(row, column)`."""
    return "(" + ", ".join(axis_names(len(shape))) + ")"


def to_text(tile: int, shape: Sequence[int]) -> str:
    """A tile as it is written in the prompt: 1-based coordinates, e.g. `(3, 11)`."""
    return "(" + ", ".join(str(c + 1) for c in coords(tile, shape)) + ")"


def grid_text(shape: Sequence[int]) -> str:
    """The paragraph that describes the grid, its coordinates and what "close" means."""
    names = axis_names(len(shape))
    n_tiles = 1
    for size in shape:
        n_tiles *= int(size)
    lines = [TEXT["grid"].format(n_tiles=n_tiles, sizes=" x ".join(str(int(n)) for n in shape),
                                 form=answer_form(shape))]
    lines += [TEXT["axis"].format(name=name, size=int(size)) for name, size in zip(names, shape)]
    lines.append(TEXT["nearby"])
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Example grids
# --------------------------------------------------------------------------------------


def _table(example: Example, names: Sequence[str]) -> str:
    """A two-dimensional grid as a table with labelled lines and numbered columns."""
    points = example.points
    n_first, n_second = points.shape
    width = max(len(str(int(points.max()))), len(str(n_second)))
    labels = [f"{names[0]} {i + 1}:" for i in range(n_first)]
    pad = max(len(label) for label in [*labels, f"{names[1]}:"]) + 1
    lines = [f"{names[1]}:".ljust(pad) + " ".join(str(j + 1).rjust(width) for j in range(n_second))]
    for label, row in zip(labels, points):
        lines.append(label.ljust(pad) + " ".join(str(int(v)).rjust(width) for v in row))
    return "\n".join(lines)


def _listing(example: Example, shape: Sequence[int]) -> str:
    """A grid of any dimension as one line `coordinates -> points` per tile."""
    return "\n".join(f"{to_text(tile, shape)} -> {int(v)}" for tile, v in enumerate(example.points.flat))


def examples_text(plan: ParticipantPlan) -> str:
    """The example grids of a participant, or nothing if they exceed `MAX_EXAMPLE_CELLS`."""
    shape = plan.spec.shape
    if not plan.examples or plan.spec.n_tiles * len(plan.examples) > MAX_EXAMPLE_CELLS:
        return ""
    names = axis_names(len(shape))
    if len(shape) == 2:
        how = TEXT["examples_table"].format(first=names[0], second=names[1])
        bodies = [_table(example, names) for example in plan.examples]
    else:
        how = TEXT["examples_list"].format(form=answer_form(shape))
        bodies = [_listing(example, shape) for example in plan.examples]
    blocks = [TEXT["example_title"].format(number=i + 1) + "\n" + body for i, body in enumerate(bodies)]
    return "\n\n".join([TEXT["examples"] + " " + how, *blocks])


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------


def _check_goal(goal: str) -> dict[str, str]:
    if goal not in GOALS:
        raise ValueError(f"unknown goal {goal!r}; available: {', '.join(GOALS)}")
    return GOALS[goal]


def _clicks_text(spec: TaskSpec) -> str:
    horizons = sorted(set(spec.horizons))
    return str(horizons[0]) if len(horizons) == 1 else "either " + " or ".join(map(str, horizons))


def render_prefix(plan: ParticipantPlan, goal: str, version: str = DEFAULT_VERSION) -> str:
    """The fixed part of every message of this participant: instructions, goal, examples.

    Ends with a blank line, so that the state part can follow it directly.
    """
    spec = plan.spec
    values = {
        "n_rounds": spec.rounds,
        "clicks_text": _clicks_text(spec),
        "grid_text": grid_text(spec.shape),
        "goal_task": _check_goal(goal)["task"].format(n_rounds=spec.rounds),
        "structure_hint": TEXT["structure_hint"],
        "examples": examples_text(plan),
    }
    return _fill(load_template(version)[0], values) + "\n\n"


def history_text(round_state: Round) -> str:
    """The revealed tiles in click order, one per line; a tile clicked again appears again."""
    shape = round_state.spec.shape
    lines = []
    for click, observation in enumerate(round_state.history):
        key = "history_start" if click == 0 else "history_click"
        lines.append(TEXT[key].format(click=click, tile=to_text(observation.tile, shape),
                                      points=observation.shown))
    return "\n".join(lines)


def board_text(round_state: Round) -> str:
    """The round as a drawn board: one line per row, one entry per column, with the points of
    the most recent click on a revealed tile and a dot for a tile that is not revealed.

    Only a grid of two dimensions can be drawn; `ValueError` otherwise. The layout is that of
    the example tables.
    """
    shape = round_state.spec.shape
    if len(shape) != 2:
        raise ValueError(f"a board can be drawn in two dimensions only, not for a grid of shape {tuple(shape)}")
    names = axis_names(2)
    latest: dict[int, int] = {}
    for observation in round_state.history:
        latest[observation.tile] = observation.shown
    n_first, n_second = shape
    width = max(len(str(max(latest.values()))), len(str(n_second)))
    labels = [f"{names[0]} {i + 1}:" for i in range(n_first)]
    pad = max(len(label) for label in [*labels, f"{names[1]}:"]) + 1
    lines = [f"{names[1]}:".ljust(pad) + " ".join(str(j + 1).rjust(width) for j in range(n_second))]
    for i, label in enumerate(labels):
        cells = [str(latest[tile]) if (tile := tile_of((i, j), shape)) in latest else BOARD["hidden"]
                 for j in range(n_second)]
        lines.append(label.ljust(pad) + " ".join(cell.rjust(width) for cell in cells))
    return "\n".join(lines)


def _state(round_state: Round, goal: str, version: str, question: str) -> str:
    spec = round_state.spec
    wording = _check_goal(goal)
    shown = [observation.shown for observation in round_state.history]
    values = {
        "round_number": round_state.plan.index + 1,
        "n_rounds": spec.rounds,
        "horizon": round_state.plan.horizon,
        "history": history_text(round_state),
        "goal_header": wording["header"],
        "goal_status": wording["status"].format(score=sum(shown), best=max(shown)),
        "grids_left": spec.rounds - round_state.plan.index,
        "clicks_left": round_state.clicks_left,
        "goal_reward": wording["reward"],
        "question": question,
    }
    if draws_board(version):
        values["board"] = board_text(round_state)
    return _fill(load_template(version)[1], values)


# --------------------------------------------------------------------------------------
# Memory: the record of earlier grids
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FinishedRound:
    """What a participant saw on a grid that is over: its number of clicks and, in click
    order, every revealed tile with the points shown (the start tile first)."""

    horizon: int
    history: tuple[tuple[int, int], ...]  # (tile, points shown)


def finished(round_state: Round) -> FinishedRound:
    """The record of a round as it stands (complete if the round is over)."""
    return FinishedRound(round_state.plan.horizon,
                         tuple((observation.tile, observation.shown) for observation in round_state.history))


def memory_text(rounds: Sequence[FinishedRound], shape: Sequence[int]) -> str:
    """The record of earlier grids, numbered from 1 in the order given, or nothing if there
    is none. Each grid is listed like the current grid: its tiles in click order with their
    points. Ends with a blank line, so that the state part can follow it directly.
    """
    if not rounds:
        return ""
    intro = MEMORY["intro_one"] if len(rounds) == 1 else MEMORY["intro_many"].format(n=len(rounds))
    blocks = [intro]
    for number, record in enumerate(rounds, start=1):
        lines = [MEMORY["title"].format(number=number, horizon=record.horizon)]
        for click, (tile, points) in enumerate(record.history):
            key = "history_start" if click == 0 else "history_click"
            lines.append(TEXT[key].format(click=click, tile=to_text(tile, shape), points=points))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n\n"


def memory_hash() -> str:
    """SHA-256 of the wording of the record of earlier grids; part of a memory arm's settings."""
    blob = json.dumps([MEMORY, TEXT["history_start"], TEXT["history_click"]], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def reply_instruction(reply: str, think_words: int = THINK_WORDS) -> str:
    """The named reply instruction as text."""
    if reply not in REPLIES:
        raise ValueError(f"unknown reply instruction {reply!r}; available: {', '.join(REPLIES)}")
    return REPLIES[reply].format(words=int(think_words))


def render_state(round_state: Round, goal: str, version: str = DEFAULT_VERSION,
                 reply: str = "answer-only", think_words: int = THINK_WORDS) -> str:
    """The state part of a decision: the round so far, the status lines and the question.

    `reply` names the reply instruction; `think_words` is the word limit of `think-aloud`.
    """
    form = answer_form(round_state.spec.shape)
    question = "\n".join([TEXT["decision"] + " " + reply_instruction(reply, think_words),
                          TEXT["answer_line"].format(form=form)])
    return _state(round_state, goal, version, question)


def render_question(round_state: Round, goal: str, question: str,
                    version: str = DEFAULT_VERSION) -> str:
    """The state part with any other question in place of the decision question (used by the
    comprehension checks, which word their own questions)."""
    return _state(round_state, goal, version, question)


def has_structure_hint(version: str = DEFAULT_VERSION) -> bool:
    """True if the prompt version tells participants that rewards are spatially clustered."""
    return "{structure_hint}" in load_template(version)[0]


def render_probe(round_state: Round, tiles: Sequence[int], goal: str,
                 version: str = DEFAULT_VERSION) -> str:
    """The state part of a belief probe: the same round description, then instead of the
    decision question a list of tiles to estimate, one reply line per tile."""
    shape = round_state.spec.shape
    question = "\n".join([TEXT["probe"], TEXT["probe_line"].format(form=answer_form(shape)), "",
                          TEXT["probe_tiles"], *[to_text(tile, shape) for tile in tiles]])
    return _state(round_state, goal, version, question)


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Parsed:
    """A decision reply. `tile` is a flat index, or None if the reply names no valid tile."""

    tile: int | None
    reason: str  # "ok" | "no_answer" | "malformed" | "wrong_arity" | "out_of_range"
    strict: bool  # the reply was exactly the one requested line and nothing else


_INTEGERS = r"\(\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\)"
_OUT_OF_ANY_GRID = 10**18  # stands for an integer too long to convert; outside every grid


def _whole(written: str) -> int:
    """An integer as written in a reply. One with more than 18 significant digits lies outside
    every grid and becomes +-`_OUT_OF_ANY_GRID` instead of being converted (Python refuses to
    convert integers of thousands of digits), so that no reply can make a parser fail. Leading
    zeros are dropped before converting: Python counts them towards its limit too."""
    written = written.strip()
    negative, digits = written.startswith("-"), written.lstrip("-").lstrip("0") or "0"
    if len(digits) > 18:
        return -_OUT_OF_ANY_GRID if negative else _OUT_OF_ANY_GRID
    return -int(digits) if negative else int(digits)
_ANSWER = re.compile(r"ANSWER:\s*" + _INTEGERS + r"\W*$")
_STRICT = re.compile(r"ANSWER: \(\d+(?:, \d+)*\)")


def parse_reply(text: str | None, shape: Sequence[int]) -> Parsed:
    """Read the chosen tile from a reply.

    The last line that contains `ANSWER:` decides. After `ANSWER:` it must hold a
    parenthesised list of integers and no further words; there must be exactly one integer
    per axis, each within the grid. Nothing is repaired: a reply with swapped, shifted or
    0-based coordinates is read as written, and an invalid reply stays invalid.
    """
    text = text or ""
    strict = _STRICT.fullmatch(text.strip()) is not None
    lines = [line for line in text.splitlines() if "ANSWER:" in line]
    if not lines:
        return Parsed(None, "no_answer", False)
    match = _ANSWER.search(lines[-1].rstrip())
    if match is None:
        return Parsed(None, "malformed", False)
    numbers = [_whole(n) for n in match.group(1).split(",")]
    if len(numbers) != len(shape):
        return Parsed(None, "wrong_arity", strict)
    if not all(1 <= n <= size for n, size in zip(numbers, shape)):
        return Parsed(None, "out_of_range", strict)
    return Parsed(tile_of([n - 1 for n in numbers], shape), "ok", strict)


@dataclass(frozen=True)
class ProbeEstimate:
    """What a probe reply says about one tile, in shown points."""

    estimate: float
    low: float
    high: float


@dataclass(frozen=True)
class ProbeParsed:
    """A probe reply: the estimates that could be read, by tile, and what was not usable."""

    estimates: dict[int, ProbeEstimate]
    missing: tuple[int, ...]  # asked tiles without a readable line
    strict: bool  # exactly one readable line per asked tile, in the order asked, nothing else


_NUMBER = r"(-?\d+(?:\.\d+)?)"
_PROBE_LINE = re.compile(r"\s*" + _INTEGERS + r"\s*:\s*" + r"\s*,\s*".join([_NUMBER] * 3) + r"\s*")


def parse_probe(text: str | None, shape: Sequence[int], tiles: Sequence[int]) -> ProbeParsed:
    """Read a probe reply and return what was parseable.

    A line counts if it is exactly `(c1, ..., cd): estimate, low, high` for one of the asked
    tiles. Other lines are ignored; if a tile has several lines the last one counts. Values
    are not checked against each other (a low above the estimate is kept as written).
    """
    asked = [int(tile) for tile in tiles]
    estimates: dict[int, ProbeEstimate] = {}
    order: list[int] = []
    n_lines = 0
    for line in (text or "").splitlines():
        if not line.strip():
            continue
        n_lines += 1
        match = _PROBE_LINE.fullmatch(line)
        if match is None:
            continue
        numbers = [_whole(n) for n in match.group(1).split(",")]
        if len(numbers) != len(shape) or not all(1 <= n <= size for n, size in zip(numbers, shape)):
            continue
        tile = tile_of([n - 1 for n in numbers], shape)
        if tile in asked:
            estimates[tile] = ProbeEstimate(*(float(match.group(i)) for i in (2, 3, 4)))
            order.append(tile)
    missing = tuple(tile for tile in dict.fromkeys(asked) if tile not in estimates)
    return ProbeParsed(estimates, missing, strict=order == asked and n_lines == len(asked))
