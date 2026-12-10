"""The experiment as declared in `experiment/`: model configurations and arms.

    models.toml      how each model is asked (backend, provider, reasoning, output limit,
                     caching)
    plan.toml        arms: which configuration plays which task, with which prompt, for which
                     participants, and how many dollars it may spend

The two files are the only place where a run of a model is specified. This module reads them
into typed records and refuses anything inconsistent, with a message that names the table and
the field. `plan_hash()` identifies the content of the files; every run folder records it (the
published run folders record the hash of the plan they were played under, which held more
arms than this repository's plan; the value is never checked).

Vocabulary
    configuration   a model together with its request settings; has a name of its own
    arm             one configuration under one condition: playing the task (`play`),
                    judging unrevealed tiles of given states (`probe`) or
                    choosing again in given states (`replay`)
    cell            an environment class and a goal, written "<class>/<goal>"
    seed            the number of a participant; participant k of a class meets the same
                    rounds in every arm
"""
from __future__ import annotations

import hashlib
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from . import prompt
from .task import STRUCTURES, TASKS, TaskSpec

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = ROOT / "experiment"
FILES = ("models.toml", "plan.toml")
ARM_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")  # an arm's name is part of file names
PROJECT_LIMIT = 50.0  # dollars, all arms together

KINDS = ("play", "probe", "replay")
PLAY_KINDS = ("play",)  # kinds whose units are participants who play the task
ROUNDS = ("generated", "human")
REPLAY_MODES = ("repeat", "transplant", "horizon")
PROBE_MODES = ("plain", "horizon")
DISTANCE_BINS = 5  # distance bins of a belief probe (`pipeline.probes.BINS`)
ATTENTION_TILES = 2  # revealed tiles added to every probe as an attention check
PROBE_TOKENS_PER_TILE = 20  # output limit required per judged tile of a probe
EFFORTS = ("minimal", "low", "medium", "high", "xhigh", "max")
BACKENDS = ("openrouter", "claude-cli", "codex-cli")
CLI_BACKENDS = ("claude-cli", "codex-cli")  # subscription backends, see `pipeline.cli`
CLI_EFFORTS = ("low", "medium", "high", "xhigh", "max")  # efforts the command-line programs accept
REASONING_OFF = ("effort-none", "disabled")
CACHE_MODES = ("marker", "implicit", "none")
SAMPLING_STATUSES = ("sent", "default", "not-settable", "unchecked")
SAMPLING_PARAMETERS = ("temperature", "top_p", "top_k", "min_p", "top_a", "seed", "frequency_penalty",
                       "presence_penalty", "repetition_penalty")  # nothing else may be set under `sampling`
MAX_WORKERS = 32  # units played in parallel
THINK_TOKENS_PER_WORD = 3  # output limit required per word of thinking aloud


class PlanError(ValueError):
    """The files in `experiment/` are inconsistent or incomplete."""


@dataclass(frozen=True)
class Model:
    """A configuration: a model and the settings of every request to it."""

    name: str
    slug: str  # OpenRouter model id; for a subscription backend the vendor's own model id
    provider: str  # the pinned provider
    reasoning: str  # "none" or an effort
    reasoning_off: str  # the form in which "none" is requested
    max_tokens: int
    cache: str  # "marker" | "implicit" | "none"
    cache_key: bool
    sampling: Mapping[str, float]  # parameters sent with every request
    sampling_status: Mapping[str, str]  # every listed parameter -> its status
    backend: str = "openrouter"  # how the model is reached: OpenRouter or a vendor's program

    @property
    def reasons(self) -> bool:
        """True if the model is asked to think before it answers."""
        return self.reasoning != "none"

    @property
    def subscription(self) -> bool:
        """True if calls go through a vendor's command-line program on a subscription."""
        return self.backend in CLI_BACKENDS


@dataclass(frozen=True)
class Arm:
    """One configuration under one condition, with its budget.

    The fields after `workers` belong to particular kinds and keep their empty default
    elsewhere: `rounds` to play arms; `states`, `n_states`, `asks`, `tiles_per_bin` to probe
    arms; `states`, `n_states`, `mode`, `repeat` to replay arms.
    """

    name: str
    kind: str
    model: str  # configuration name
    task: str
    prompt: str  # prompt version
    reply: str  # reply instruction
    think_words: int
    structure: str
    cells: tuple[tuple[str, str], ...]  # (class, goal)
    first_participant: int
    participants: int  # per cell; with human rounds, the number of human participants
    budget: float  # dollars
    pilot_counts: bool
    workers: int
    rounds: str = "generated"  # or "human": the recorded rounds of human participants
    memory: str = "none"  # play arms: "none", "own" or "play:<arm>" (record of earlier grids)
    states: str = ""  # "standard", "human", "own-play:<arm>" or "play:<arm>"
    n_states: int = 0  # states per cell
    asks: int = 0  # probe calls per state
    tiles_per_bin: int = 0  # unrevealed tiles judged per distance bin
    mode: str = ""  # replay: "repeat", "transplant" or "horizon"; probe: "plain" or "horizon"
    repeat: int = 0  # replay: asks per state and condition
    cut: int = 0  # probe, replay: clicks of every state taken from play or human rounds (0: 4, 9, 14 in turn)

    @property
    def spec(self) -> TaskSpec:
        return TASKS[self.task]

    @property
    def seeds(self) -> range:
        return range(self.first_participant, self.first_participant + self.participants)

    @property
    def units(self) -> list[tuple[str, str, int]]:
        """Every (class, goal, participant) of a play arm with generated rounds, in order."""
        return [(env_class, goal, k) for env_class, goal in self.cells for k in self.seeds]

    @property
    def memory_arm(self) -> str | None:
        """The play arm whose rounds a memory arm shows, for `memory = "play:<arm>"`."""
        return self.memory.partition(":")[2] if self.memory.startswith("play:") else None

    @property
    def source_arm(self) -> str | None:
        """The play arm whose rounds supply the states, for `states = "own-play:<arm>"` (an
        arm of the same configuration) and `states = "play:<arm>"` (of any configuration)."""
        return self.states.partition(":")[2] if self.states.startswith(("own-play:", "play:")) else None


@dataclass(frozen=True)
class Plan:
    """Everything declared in `experiment/`. `warnings` lists what a reader should confirm."""

    models: Mapping[str, Model]
    arms: Mapping[str, Arm]
    warnings: tuple[str, ...]

    def arm(self, name: str) -> Arm:
        if name not in self.arms:
            known = ", ".join(self.arms) or "none"
            raise PlanError(f"no arm {name!r} in plan.toml (declared arms: {known})")
        return self.arms[name]


# --------------------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------------------


def _read(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise PlanError(f"{path.name}: {error}") from error


def _fields(where: str, table: object, required: Mapping[str, type | tuple[type, ...]],
            optional: Mapping[str, type | tuple[type, ...]]) -> dict:
    """Check a table's keys and value types; `where` names it in error messages."""
    if not isinstance(table, dict):
        raise PlanError(f"{where}: must be a table")
    unknown = sorted(set(table) - set(required) - set(optional))
    if unknown:
        raise PlanError(f"{where}: unknown field {unknown[0]!r}")
    for key in required:
        if key not in table:
            raise PlanError(f"{where}: missing {key}")
    for key, value in table.items():
        kinds = {**required, **optional}[key]
        wrong_bool = isinstance(value, bool) and kinds is not bool
        if wrong_bool or not isinstance(value, kinds):
            raise PlanError(f"{where}: {key} has the wrong type ({value!r})")
    return table


def _choice(where: str, key: str, value: str, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise PlanError(f"{where}: {key} must be one of {', '.join(allowed)}, not {value!r}")
    return value


def _model(name: str, table: object) -> Model:
    where = f"models.toml [{name}]"
    t = _fields(where, table,
                {"slug": str, "provider": str, "reasoning": str, "max_tokens": int, "cache": str,
                 "cache_key": bool},
                {"reasoning_off": str, "sampling": dict, "backend": str})
    sent: dict[str, float] = {}
    status: dict[str, str] = {}
    for parameter, entry in t.get("sampling", {}).items():
        if parameter not in SAMPLING_PARAMETERS:
            raise PlanError(f"{where}: sampling.{parameter} is not a sampling parameter (allowed: "
                            f"{', '.join(SAMPLING_PARAMETERS)}); it would replace a field of the request")
        if isinstance(entry, dict) and isinstance(entry.get("sent"), bool):
            raise PlanError(f"{where}: sampling.{parameter} must be sent as a number")
        if isinstance(entry, dict) and set(entry) == {"sent"} and isinstance(entry["sent"], (int, float)):
            sent[parameter] = entry["sent"]
            status[parameter] = "sent"
        elif entry in SAMPLING_STATUSES and entry != "sent":
            status[parameter] = entry
        else:
            raise PlanError(f"{where}: sampling.{parameter} must be {{ sent = <value> }}, "
                            f"\"default\", \"not-settable\" or \"unchecked\"")
    if t["max_tokens"] < 1:
        raise PlanError(f"{where}: max_tokens must be positive")
    for key in ("slug", "provider"):
        if not t[key].strip() or t[key] != t[key].strip():
            raise PlanError(f"{where}: {key} must be a name without surrounding spaces, not {t[key]!r}")
    backend = _choice(where, "backend", t.get("backend", "openrouter"), BACKENDS)
    if backend in CLI_BACKENDS:
        # A command-line program offers fewer settings than the API; refuse what it cannot do.
        if backend == "claude-cli" and t["reasoning"] == "none":
            raise PlanError(f"{where}: Claude Code cannot switch hidden reasoning off (the models reason "
                            f"anyway); give an effort ({', '.join(CLI_EFFORTS)}). The reasoning tokens of "
                            f"every call are logged")
        _choice(where, "reasoning", t["reasoning"], ("none", *CLI_EFFORTS))
        if t["cache"] != "none" or t["cache_key"]:
            raise PlanError(f"{where}: backend {backend} cannot control prompt caching; "
                            f"set cache = \"none\" and cache_key = false")
        if sent:
            raise PlanError(f"{where}: backend {backend} cannot send sampling parameters "
                            f"({sorted(sent)[0]}); record them as \"not-settable\"")
    return Model(
        name=name,
        slug=t["slug"],
        provider=t["provider"],
        reasoning=_choice(where, "reasoning", t["reasoning"], ("none", *EFFORTS)),
        reasoning_off=_choice(where, "reasoning_off", t.get("reasoning_off", "effort-none"), REASONING_OFF),
        max_tokens=t["max_tokens"],
        cache=_choice(where, "cache", t["cache"], CACHE_MODES),
        cache_key=t["cache_key"],
        sampling=sent,
        sampling_status=status,
        backend=backend,
    )


def load_models(path: Path = EXPERIMENT / "models.toml") -> dict[str, Model]:
    """The configurations of `models.toml` by name."""
    return {name: _model(name, table) for name, table in _read(path).items()}


def _cells(where: str, cells: list, spec: TaskSpec) -> tuple[tuple[str, str], ...]:
    out = []
    for cell in cells:
        env_class, _, goal = cell.partition("/") if isinstance(cell, str) else ("", "", "")
        if env_class not in spec.classes or goal not in spec.goals:
            raise PlanError(
                f"{where}: cell {cell!r} is not in task {spec.name} (cells are \"<class>/<goal>\" with "
                f"class in {', '.join(spec.classes)} and goal in {', '.join(spec.goals)})")
        if (env_class, goal) in out:
            raise PlanError(f"{where}: cell {cell!r} is listed twice")
        out.append((env_class, goal))
    if not out:
        raise PlanError(f"{where}: cells is empty")
    return tuple(out)


_COMMON = {"kind": str, "model": str, "task": str, "prompt": str, "structure": str, "cells": list,
           "budget": (int, float)}
_REQUIRED = {
    "play": {"reply": str, "first_participant": int, "participants": int, "pilot_counts": bool},
    "probe": {"states": str, "n_states": int, "asks": int, "tiles_per_bin": int, "pilot_counts": bool},
    "replay": {"reply": str, "states": str, "n_states": int, "mode": str, "repeat": int, "pilot_counts": bool},
}
_OPTIONAL = {
    "play": {"think_words": int, "workers": int, "rounds": str, "memory": str},
    "probe": {"workers": int, "mode": str, "cut": int},
    "replay": {"think_words": int, "workers": int, "cut": int},
}


def _arm(name: str, table: object, models: Mapping[str, Model]) -> Arm:
    where = f"plan.toml [arm.{name}]"
    if not ARM_NAME.fullmatch(name):
        raise PlanError(f"{where}: the arm name must be letters, digits, '_', '.' and '-', starting with "
                        f"a letter or digit (it is part of file names)")
    if not isinstance(table, dict):
        raise PlanError(f"{where}: must be a table")
    if "kind" not in table:
        raise PlanError(f"{where}: missing kind")
    kind = _choice(where, "kind", table["kind"], KINDS)
    family = "play" if kind in PLAY_KINDS else kind
    t = _fields(where, table, {**_COMMON, **_REQUIRED[family]}, _OPTIONAL[family])
    if t["model"] not in models:
        raise PlanError(f"{where}: unknown model {t['model']!r} (models.toml has: {', '.join(models)})")
    model = models[t["model"]]
    unchecked = sorted(p for p, status in model.sampling_status.items() if status == "unchecked")
    if unchecked:
        raise PlanError(f"{where}: configuration {model.name} has an unchecked sampling parameter "
                        f"({unchecked[0]}); settle it in models.toml before the arm is declared")
    if t["task"] not in TASKS:
        raise PlanError(f"{where}: unknown task {t['task']!r} (presets: {', '.join(TASKS)})")
    try:
        prompt.load_template(t["prompt"])
    except ValueError as error:
        raise PlanError(f"{where}: {error}") from error
    reply = _choice(where, "reply", t["reply"], tuple(prompt.REPLIES)) if "reply" in t else ""
    think_words = t.get("think_words", prompt.THINK_WORDS)
    if reply == "think-aloud" and model.max_tokens < THINK_TOKENS_PER_WORD * think_words:
        raise PlanError(f"{where}: think-aloud with {think_words} words needs an output limit of at "
                        f"least {THINK_TOKENS_PER_WORD * think_words} tokens; {model.name} has {model.max_tokens}")
    counts = ("participants", "n_states", "asks", "tiles_per_bin", "repeat", "think_words", "workers", "cut")
    low = [key for key in counts if key in t and t[key] < 1]
    if low or t.get("first_participant", 0) < 0:
        raise PlanError(f"{where}: {low[0] if low else 'first_participant'} must be at least "
                        f"{1 if low else 0}")
    if t.get("workers", 1) > MAX_WORKERS:
        raise PlanError(f"{where}: workers must be at most {MAX_WORKERS}")
    if not 0 < t["budget"] <= PROJECT_LIMIT:
        raise PlanError(f"{where}: budget must be above 0 and at most the project limit of ${PROJECT_LIMIT:.0f}")
    structure = _choice(where, "structure", t["structure"], STRUCTURES)
    rounds = _choice(where, "rounds", t.get("rounds", "generated"), ROUNDS)
    if rounds == "human" and (t["task"] != "wu2018" or structure != "structured"):
        raise PlanError(f"{where}: rounds = \"human\" needs task wu2018 and structure structured")
    memory = t.get("memory", "none")
    if memory not in ("none", "own") and not (memory.startswith("play:") and memory.partition(":")[2]):
        raise PlanError(f"{where}: memory must be \"none\", \"own\" or \"play:<arm>\", not {memory!r}")
    states = t.get("states", "")
    if kind in ("probe", "replay") and states not in ("standard", "human") and not (
            states.startswith(("own-play:", "play:")) and states.partition(":")[2]):
        raise PlanError(f"{where}: states must be \"standard\", \"human\", \"own-play:<arm>\" or "
                        f"\"play:<arm>\", not {states!r}")
    if states == "human" and (t["task"] != "wu2018" or structure != "structured"):
        raise PlanError(f"{where}: states = \"human\" needs task wu2018 and structure structured")
    spec = TASKS[t["task"]]
    cut = t.get("cut", 0)
    if cut and states == "standard":
        raise PlanError(f"{where}: cut does not apply to standard states, whose sizes are fixed")
    if cut >= min(spec.horizons):
        raise PlanError(f"{where}: cut = {cut} leaves no click in a round of {min(spec.horizons)} clicks")
    mode = t.get("mode", "plain" if kind == "probe" else "")
    if kind == "probe":
        _choice(where, "mode", mode, PROBE_MODES)
    elif kind == "replay":
        _choice(where, "mode", mode, REPLAY_MODES)
    if mode == "horizon" and len(set(spec.horizons)) < 2:
        raise PlanError(f"{where}: mode = \"horizon\" needs a task with two round lengths")
    if kind == "probe":
        tiles = DISTANCE_BINS * t["tiles_per_bin"] + ATTENTION_TILES
        if model.max_tokens < PROBE_TOKENS_PER_TILE * tiles:
            raise PlanError(f"{where}: a probe of up to {tiles} tiles needs an output limit of at least "
                            f"{PROBE_TOKENS_PER_TILE * tiles} tokens; {model.name} has {model.max_tokens}")
    return Arm(
        name=name,
        kind=kind,
        model=model.name,
        task=t["task"],
        prompt=t["prompt"],
        reply=reply,
        think_words=think_words,
        structure=structure,
        cells=_cells(where, t["cells"], TASKS[t["task"]]),
        first_participant=t.get("first_participant", 0),
        participants=t.get("participants", 0),
        budget=float(t["budget"]),
        pilot_counts=t.get("pilot_counts", False),
        workers=t.get("workers", 8),
        rounds=rounds,
        memory=memory,
        states=states,
        n_states=t.get("n_states", 0),
        asks=t.get("asks", 0),
        tiles_per_bin=t.get("tiles_per_bin", 0),
        mode=("" if mode == "plain" else mode) if kind in ("probe", "replay") else "",
        repeat=t.get("repeat", 0),
        cut=cut,
    )


def arm_from_record(record: Mapping) -> Arm:
    """An arm from its `dataclasses.asdict` form, as stored in a run's `config.json`."""
    return Arm(**{**record, "cells": tuple((c, g) for c, g in record["cells"])})


def model_from_record(record: Mapping) -> Model:
    """A configuration from its `dataclasses.asdict` form, as stored in `config.json`."""
    return Model(**record)


def load_arms(models: Mapping[str, Model], path: Path = EXPERIMENT / "plan.toml") -> dict[str, Arm]:
    """The arms of `plan.toml` by name, each checked against the models and its task."""
    data = _fields("plan.toml", _read(path), {}, {"arm": dict})
    arms = {name: _arm(name, table, models) for name, table in data.get("arm", {}).items()}
    for arm in arms.values():
        source = arms.get(arm.source_arm) if arm.source_arm else None
        own = arm.states.startswith("own-play:")
        if arm.source_arm and (source is None or source.kind != "play" or source.task != arm.task
                               or (own and source.model != arm.model)):
            raise PlanError(f"plan.toml [arm.{arm.name}]: states = {arm.states!r} needs a play arm "
                            f"{arm.source_arm!r} of the same task{' and configuration' if own else ''}")
        if source is not None and (source.structure, source.prompt) != (arm.structure, arm.prompt):
            # A state is rebuilt from the clicks; under another structure the same clicks reveal
            # other points, and under another prompt the model did not make them in this text.
            raise PlanError(f"plan.toml [arm.{arm.name}]: states = {arm.states!r} are states the model was "
                            f"in under structure {source.structure!r} and prompt {source.prompt!r}; the arm "
                            f"must have the same structure and prompt, not {arm.structure!r} and {arm.prompt!r}")
    for arm in arms.values():
        if arm.memory_arm is None:
            continue
        source = arms.get(arm.memory_arm)
        # Another task: its landscapes are not the participant's, so the record cannot show
        # a grid the participant is on or will meet.
        if (source is None or source.kind not in PLAY_KINDS or source.model != arm.model
                or source.spec.shape != arm.spec.shape or source.task == arm.task):
            raise PlanError(f"plan.toml [arm.{arm.name}]: memory = {arm.memory!r} needs a play arm "
                            f"{arm.memory_arm!r} of the same configuration on another task with a grid of "
                            f"the same shape")
    total = sum(arm.budget for arm in arms.values())
    if total > PROJECT_LIMIT:
        raise PlanError(f"plan.toml: the budgets add up to ${total:.2f}, above the project limit "
                        f"of ${PROJECT_LIMIT:.0f}")
    return arms


def seed_overlaps(arms: Mapping[str, Arm]) -> tuple[str, ...]:
    """Pairs of arms of the same configuration and task that share a cell and a seed.

    Such arms put the same participants through the same rounds. That is the point of a
    paired comparison and a duplication otherwise, so it is reported, not refused.
    """
    notes = []
    names = list(arms)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            a, b = arms[first], arms[second]
            cells = [cell for cell in a.cells if cell in b.cells]
            seeds = sorted(set(a.seeds) & set(b.seeds))
            played = a.kind in PLAY_KINDS and b.kind in PLAY_KINDS and a.rounds == b.rounds
            if played and (a.model, a.task) == (b.model, b.task) and cells and seeds:
                notes.append(
                    f"arms {first} and {second} ({a.model}, {a.task}) share seeds {seeds[0]}..{seeds[-1]} "
                    f"in {', '.join('/'.join(cell) for cell in cells)}")
    return tuple(notes)


def load_plan(directory: Path = EXPERIMENT) -> Plan:
    """Read and check the two files of `directory`."""
    models = load_models(directory / "models.toml")
    arms = load_arms(models, directory / "plan.toml")
    return Plan(models, arms, seed_overlaps(arms))


def plan_hash(directory: Path = EXPERIMENT) -> str:
    """SHA-256 of the files (line ends normalised), in the order of `FILES`."""
    digest = hashlib.sha256()
    for name in FILES:
        text = (directory / name).read_text(encoding="utf-8").replace("\r\n", "\n")
        digest.update(name.encode("utf-8") + b"\0" + text.encode("utf-8") + b"\0")
    return digest.hexdigest()
