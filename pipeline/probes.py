"""Belief probes and state replays: what a model predicts for tiles it has not seen, and what
it chooses when the same state is put to it again.

    python -m pipeline.probes --runs runs/<id> [runs/<id> ...] --out results/<name>

writes the analysis tables of finished probe and replay runs (see `main`); the runs
themselves are paid arms and are played with `pipeline.pilot` and `pipeline.run`.

Both work on states. A state is a round stopped after some clicks: a participant plan, a
round of it, and the tiles clicked so far. It is rebuilt by replaying those clicks through
`task.Round`, so the points shown come from the task's own reward pipeline. A probe or a
replay is a separate stateless call and cannot influence play.

Standard states (`standard_state`) are the same for every configuration and never change:
they are drawn from the task's seeded streams and do not depend on any value of the
landscape, so the structured and the shuffled condition share them.

    state `s` of a class   block `b = s // (3 R)` and position `j = s % (3 R)`, with R the
                           number of rounds of the task
    participant            `b`; all states of a block share its example grids, so the fixed
                           part of the prompt is the same
    round                  `j % R` of that participant
    revealed tiles `n`     5, 10 or 15 (start tile included), cycling so that the 3 R states
                           of a block combine every round with every size; sizes that the
                           shortest round or half the grid cannot hold are left out
    which tiles            the round's start tile, then a cluster of `n // 2` tiles (a tile
                           drawn uniformly, grown by adding uniformly drawn unrevealed tiles
                           next to the cluster), then single tiles drawn uniformly from the
                           tiles not next to any revealed tile (from any unrevealed tile if
                           none is left). No tile twice. The clicks are put in a random order.

States can also be taken from a play arm: of the same configuration (`own-play:<arm>`) or of
any configuration (`play:<arm>`, so that several configurations are asked about the same
boards). They are rounds of that arm that did not end early, in a seeded order, cut after 4,
9 or 14 clicks, or after `cut` clicks if the arm sets it. And they can be taken from the
recorded rounds of the human participants of Wu et al. (2018) (`human`): rounds of the
participants of the cell's class and goal in a seeded order, cut the same way, with the
payoffs the participant saw (`State.observed`), not payoffs drawn anew.

A probe (`Probe`) lists tiles and asks for an estimate and an 80% range for each:
    unrevealed tiles in bins of Manhattan distance to the nearest revealed tile, 1, 2, 3, 4-5
    and 6+, `tiles_per_bin` drawn per bin (all of a smaller bin; a bin that does not exist on
    the grid is skipped), plus two revealed tiles as an attention check. The tiles of a state
    are the same in every ask; their order is shuffled per ask.

A replay (`Replay`) asks the decision question again:
    repeat       the state as it is, `repeat` times: the model's own choice distribution
    transplant   five conditions per state, each asked `repeat` times: `base`, and the state
                 with the points of one revealed tile replaced, `high-near`, `low-near`,
                 `high-far`, `low-far`. The tile (`transplant_target`) is chosen among the
                 revealed tiles other than the one clicked last that have an unrevealed
                 neighbour: `near` is the one closest to the tile clicked last, `far` the one
                 farthest from it (Manhattan distance, ties to the lowest tile index). `high`
                 sets every observation of it to the top of the round's scale (hidden payoff
                 `reward_max`, shown `scale + 5`), `low` to the bottom (0, shown 5). The
                 status lines are computed from the changed history.
    horizon      two conditions per state, each asked `repeat` times: the same clicks and
                 payoffs presented as a round of the task's shortest length (`short`) and of
                 its longest (`long`). With `cut` one below the shortest length, one click is
                 left in `short` (nothing found can be used again) and many in `long`. Only
                 the two lines that state the round's length and the clicks left differ.

A probe arm can have the same two conditions (`mode = "horizon"`): the same tiles are judged
under both, which shows whether the stated beliefs move with the clicks that are left.

States from the recorded rounds of human participants (`states = "human"`) show the person's
own clicks and the payoffs the person saw; what the person clicked next is read from the
human data by the analysis (`human_next_click`), which also gives the probability the human
model assigns to that click.

Tables. `probes.csv` and `probe_states.csv` (probe arms), `replays.csv` (replay arms), and for
transplant replays also `replay_states.csv`, the observations of every state in its base
condition, which the transplant analysis needs.

The analysis functions at the end are pure functions of the tables. Estimates, ranges and
the reference predictions are in shown points, the scale the model reads and answers in.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import cogmodels, prompt, run
from .plan import Arm
from .task import SHOWN_OFFSET, ParticipantPlan, Round, TaskSpec, coords, js_round, make_participant, stream

SIZES = (5, 10, 15)  # revealed tiles of a state, start tile included
BINS = ((1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"), (6, None, "6+"))
BIN_LABELS = tuple(label for _, _, label in BINS)
ATTENTION_TILES = 2
ATTENTION_TOLERANCE = 2.0  # shown points an attention-check estimate may be off
CONDITIONS = ("base", "high-near", "low-near", "high-far", "low-far")
HORIZON_CONDITIONS = ("short", "long")
PROBE_TOKENS_PER_TILE = 12  # assumed output tokens per judged tile, for cost estimates
Z80 = 1.2816  # half-width of a central 80% interval in standard deviations

PROBE_COLUMNS = ["state", "env_class", "goal", "structure", "source", "n_revealed", "condition", "clicks_left",
                 "ask", "tile", "shape",
                 "distance", "bin", "nearest_value", "state_mean", "true_value", "true_shown", "scale",
                 "gp_value", "estimate", "low", "high", "is_attention_check"]
FLAGS = ("ok", "missing", "negative", "inverted")  # see `flag_of`; computed by the analysis, not stored
STATE_COLUMNS = ["state", "env_class", "condition", "click", "tile", "z", "shown", "scale"]
REPLAY_COLUMNS = ["state", "env_class", "goal", "structure", "source", "n_revealed", "condition", "clicks_left",
                  "ask", "tile", "valid", "reason", "is_new", "shape", "last_tile", "target", "distance_to_last",
                  "distance_to_target"]


# --------------------------------------------------------------------------------------
# Distances
# --------------------------------------------------------------------------------------


@lru_cache(maxsize=8)
def distances(shape: tuple[int, ...]) -> np.ndarray:
    """Manhattan distance between every pair of tiles of a grid, `[n_tiles, n_tiles]`."""
    points = np.array([coords(tile, shape) for tile in range(int(np.prod(shape)))])
    matrix = np.abs(points[:, None, :] - points[None, :, :]).sum(axis=2)
    matrix.setflags(write=False)
    return matrix


def bin_of(distance: int) -> str:
    """The label of the distance bin: "1", "2", "3", "4-5", "6+" ("0" for a revealed tile)."""
    for low, high, label in BINS:
        if distance >= low and (high is None or distance <= high):
            return label
    return "0"


# --------------------------------------------------------------------------------------
# States
# --------------------------------------------------------------------------------------


def state_sizes(spec: TaskSpec) -> tuple[int, ...]:
    """The numbers of revealed tiles a state of this task can have."""
    sizes = tuple(n for n in SIZES if n - 1 <= min(spec.horizons) and n <= spec.n_tiles // 2)
    if not sizes:
        raise ValueError(f"task {spec.name} is too small for states of {SIZES[0]} revealed tiles")
    return sizes


def standard_state(spec: TaskSpec, env_class: str, s: int) -> dict:
    """Standard state `s` of a class: participant, round and the tiles clicked, in order.

    See the module text for the definition. Uses the stream keyed by
    (class, "standard-state", s).
    """
    sizes = state_sizes(spec)
    block, j = divmod(int(s), len(sizes) * spec.rounds)
    round_index = j % spec.rounds
    n = sizes[(round_index + j // spec.rounds) % len(sizes)]
    start = make_participant(spec, env_class, block).rounds[round_index].start
    rng = stream(spec, env_class, "standard-state", int(s))
    distance = distances(spec.shape)
    everything = np.arange(spec.n_tiles)

    cluster = [int(rng.choice(everything[everything != start]))]
    while len(cluster) < n // 2:
        taken = [start, *cluster]
        beside = everything[(distance[:, cluster].min(axis=1) == 1) & ~np.isin(everything, taken)]
        if len(beside) == 0:
            break
        cluster.append(int(rng.choice(beside)))
    singles: list[int] = []
    while len(cluster) + len(singles) < n - 1:
        taken = [start, *cluster, *singles]
        free = everything[~np.isin(everything, taken)]
        apart = free[distance[np.ix_(free, taken)].min(axis=1) >= 2]
        singles.append(int(rng.choice(apart if len(apart) else free)))
    tiles = [int(tile) for tile in rng.permutation(cluster + singles)]
    return {"source": "standard", "key": f"standard/{env_class}/{int(s)}", "env_class": env_class,
            "participant": block, "round": round_index, "rounds": "generated", "tiles": tiles}


def own_play_states(arm: Arm, env_class: str, goal: str, runs_dir: Path) -> list[dict]:
    """`arm.n_states` states of a cell taken from the play arm named in `arm.states`.

    Candidates are the rounds of that arm in this cell that did not end early, ordered by
    participant and round, then permuted with the stream keyed by (class, "own-play", goal).
    State `s` is the `s`-th of them, cut so that 5, 10 or 15 tiles are revealed (cycling), or
    after `arm.cut` clicks if that is set.
    """
    spec = arm.spec
    source = arm.source_arm
    trials = run.load_arm_trials(source, runs_dir)
    rounds_kind = run.arm_folders(runs_dir, source)[0][1]["arm"]["rounds"]
    cell = trials[(trials["env_class"] == env_class) & (trials["goal"] == goal) & ~trials["round_ended_early"]]
    candidates = sorted({(int(k), int(r)) for k, r in zip(cell["participant"], cell["round"])})
    if len(candidates) < arm.n_states:
        raise ValueError(f"arm {arm.name}: {source} has {len(candidates)} complete rounds in "
                         f"{env_class}/{goal}, fewer than the {arm.n_states} states asked for")
    order = stream(spec, env_class, "own-play", goal).permutation(len(candidates))
    sizes = state_sizes(spec)
    states = []
    for s in range(arm.n_states):
        k, r = candidates[int(order[s])]
        clicks = cell[(cell["participant"] == k) & (cell["round"] == r) & (cell["click"] > 0)].sort_values("click")
        tiles = [int(tile) for tile in clicks["tile"].tolist()[: arm.cut or sizes[s % len(sizes)] - 1]]
        states.append({"source": arm.states, "key": f"{arm.states}/{env_class}/{goal}/{s}", "env_class": env_class,
                       "participant": k, "round": r, "rounds": rounds_kind, "tiles": tiles})
    return states


def human_states(arm: Arm, env_class: str, goal: str) -> list[dict]:
    """`arm.n_states` states of a cell taken from the recorded rounds of the human
    participants of Wu et al. (2018) who had this class and this goal.

    Candidates are all rounds of those participants, ordered by participant and round, then
    permuted with the stream keyed by (class, "human-states", goal). State `s` is the `s`-th
    of them, cut like a state from play. The record holds the participant's clicks and, under
    `observed`, the payoffs the participant got (start tile first), so that the state shows
    what the participant saw.
    """
    from .human import load_wu2018

    spec = arm.spec
    trials = load_wu2018()
    cell = trials[(trials["env_class"] == env_class) & (trials["goal"] == goal)]
    candidates = sorted({(int(k), int(r)) for k, r in zip(cell["participant"], cell["round"])})
    if len(candidates) < arm.n_states:
        raise ValueError(f"arm {arm.name}: the human data has {len(candidates)} rounds in {env_class}/{goal}, "
                         f"fewer than the {arm.n_states} states asked for")
    order = stream(spec, env_class, "human-states", goal).permutation(len(candidates))
    sizes = state_sizes(spec)
    states = []
    for s in range(arm.n_states):
        k, r = candidates[int(order[s])]
        rows = cell[(cell["participant"] == k) & (cell["round"] == r)].sort_values("click")
        clicks = arm.cut or sizes[s % len(sizes)] - 1
        states.append({"source": "human", "key": f"human/{env_class}/{goal}/{s}", "env_class": env_class,
                       "participant": k, "round": r, "rounds": "human",
                       "tiles": [int(tile) for tile in rows["tile"].tolist()[1 : 1 + clicks]],
                       "observed": [int(z) for z in rows["z"].tolist()[: 1 + clicks]]})
    return states


def arm_states(arm: Arm, runs_dir: Path) -> list[dict]:
    """The state records of a probe or replay arm: `n_states` per cell, each with an
    `id` (`<class>_<goal>_s<number>`) and its goal."""
    records = []
    for env_class, goal in arm.cells:
        if arm.states == "standard":
            states = [standard_state(arm.spec, env_class, s) for s in range(arm.n_states)]
        elif arm.states == "human":
            states = human_states(arm, env_class, goal)
        else:
            states = own_play_states(arm, env_class, goal, runs_dir)
        for s, state in enumerate(states):
            records.append({"id": f"{env_class}_{goal}_s{s:03d}", "goal": goal, **state})
    return records


def transplant_target(shape: Sequence[int], revealed: Sequence[int], where: str) -> int:
    """The revealed tile whose points a transplant replaces; `where` is "near" or "far".

    Candidates are the revealed tiles other than the one clicked last that have at least one
    unrevealed tile at Manhattan distance 1. `near` is the candidate closest to the tile
    clicked last, `far` the farthest; ties go to the lowest tile index.
    """
    distance = distances(tuple(shape))
    last = int(revealed[-1])
    seen = sorted(set(int(tile) for tile in revealed))
    hidden = np.setdiff1d(np.arange(distance.shape[0]), seen)
    candidates = [tile for tile in seen if tile != last and (distance[tile, hidden] == 1).any()]
    if not candidates:
        raise ValueError("the state has no revealed tile with an unrevealed neighbour besides the last one")
    sign = {"near": 1, "far": -1}[where]
    return min(candidates, key=lambda tile: (sign * int(distance[tile, last]), tile))


@dataclasses.dataclass(frozen=True)
class State:
    """A state ready to be asked about: the plan, the round, the clicks and the condition."""

    id: str
    key: str  # addresses the state's random streams; the same for every goal of standard states
    source: str
    goal: str
    plan: ParticipantPlan
    round_index: int
    tiles: tuple[int, ...]
    condition: str = "base"
    observed: tuple[int, ...] | None = None  # recorded payoffs `z` to show (start tile first), if given
    base: str = ""  # the id of the state without its condition (empty: the id itself)

    @property
    def spec(self) -> TaskSpec:
        return self.plan.spec

    @property
    def name(self) -> str:
        """The state's id as it appears in the tables: the same for all its conditions."""
        return self.base or self.id

    def target(self) -> int | None:
        """The tile whose points the condition replaces (None unless it is a transplant)."""
        if self.condition == "base" or self.condition in HORIZON_CONDITIONS:
            return None
        start = self.plan.rounds[self.round_index].start
        return transplant_target(self.spec.shape, [start, *self.tiles], self.condition.split("-")[1])

    def round(self) -> Round:
        """The round replayed up to this state, with the condition applied: a replaced
        payoff (transplant) or another length of the round (horizon). If the state carries
        recorded payoffs, they take the place of the replayed ones."""
        round_plan = self.plan.rounds[self.round_index]
        if self.condition in HORIZON_CONDITIONS:
            horizons = sorted(set(self.spec.horizons))
            horizon = horizons[0] if self.condition == "short" else horizons[-1]
            if len(self.tiles) >= horizon:
                raise ValueError(f"{self.id}: {len(self.tiles)} clicks do not fit a round of {horizon}")
            # The clicks of the state use the first noise values only; the length is what changes.
            round_plan = dataclasses.replace(round_plan, horizon=horizon)
        round_state = Round(self.spec, round_plan)
        for tile in self.tiles:
            round_state.choose(tile)
        if self.observed is not None:
            if len(self.observed) != len(round_state.history):
                raise ValueError(f"{self.id}: {len(self.observed)} recorded payoffs for {len(round_state.history)} tiles")
            round_state.history[:] = [
                dataclasses.replace(o, z=int(z), shown=max(js_round(z / self.spec.reward_max * round_plan.scale
                                                                    + SHOWN_OFFSET), 0))
                for o, z in zip(round_state.history, self.observed)]
        target = self.target()
        if target is not None:
            z = self.spec.reward_max if self.condition.startswith("high") else 0
            shown = max(js_round(z / self.spec.reward_max * round_plan.scale + SHOWN_OFFSET), 0)
            round_state.history[:] = [
                dataclasses.replace(o, z_true=float(z), z=z, shown=shown) if o.tile == target else o
                for o in round_state.history]
        return round_state


def state_of(arm: Arm, record: Mapping) -> State:
    """The state of a record from `arm_states` (or from a run's `config.json`)."""
    plan = run.participant_plan(dataclasses.replace(arm, rounds=record["rounds"]),
                                record["env_class"], record["participant"])
    if record["source"] == "standard":
        index = int(record["key"].rsplit("/", 1)[1])
        if standard_state(arm.spec, record["env_class"], index)["tiles"] != list(record["tiles"]):
            raise run.ResumeMismatch(f"{record['id']}: not the standard state of the current code")
    observed = record.get("observed")
    if record["source"] == "human":
        from .human import load_wu2018

        trials = load_wu2018()
        recorded = trials[(trials["participant"] == record["participant"]) & (trials["round"] == record["round"])]
        recorded = recorded.sort_values("click")["tile"].astype(int).tolist()
        start = plan.rounds[record["round"]].start
        if [start, *record["tiles"]] != recorded[: len(record["tiles"]) + 1]:
            raise run.ResumeMismatch(f"{record['id']}: not the recorded history of human participant "
                                     f"{record['participant']}")
    return State(record["id"], record["key"], record["source"], record["goal"], plan, record["round"],
                 tuple(record["tiles"]), record.get("condition", "base"),
                 None if observed is None else tuple(int(z) for z in observed), record.get("state", ""))


# --------------------------------------------------------------------------------------
# Probe tiles and rows
# --------------------------------------------------------------------------------------


def probe_tiles(state: State, tiles_per_bin: int) -> tuple[list[int], list[int]]:
    """The tiles of a probe of this state: (unrevealed tiles by distance bin, attention-check
    tiles). Drawn with the stream keyed by ("probe-tiles", state key); the same in every ask."""
    spec = state.spec
    revealed = sorted({state.plan.rounds[state.round_index].start, *state.tiles})
    nearest = distances(spec.shape)[:, revealed].min(axis=1)
    rng = stream(spec, "probe-tiles", state.key)
    judged: list[int] = []
    for low, high, _ in BINS:
        members = np.flatnonzero((nearest >= low) & (nearest <= (high if high is not None else nearest.max())))
        if len(members):
            judged += sorted(int(t) for t in rng.choice(members, size=min(tiles_per_bin, len(members)), replace=False))
    attention = sorted(int(t) for t in rng.choice(revealed, size=min(ATTENTION_TILES, len(revealed)), replace=False))
    return judged, attention


def ask_order(state: State, tiles: Sequence[int], ask: int) -> list[int]:
    """The tiles of ask number `ask` (1-based) in the order they are listed in the prompt."""
    rng = stream(state.spec, "probe-order", state.key, int(ask))
    return [int(tile) for tile in rng.permutation(list(tiles))]


def gp_shown(spec: TaskSpec, round_state: Round, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """GP prediction for every tile in shown points: (mean, standard deviation).

    The published GP (`cogmodels.gp_posterior`, prior mean in the middle of the payoff scale)
    on the recorded payoffs `z` of the state, converted with the round's scale.
    """
    tiles = [observation.tile for observation in round_state.history]
    z = [observation.z for observation in round_state.history]
    mean, var = cogmodels.gp_posterior(spec.shape, tiles, cogmodels.normalise(z, spec.reward_max), lam)
    scale = round_state.plan.scale
    return (mean + 0.5) * scale + SHOWN_OFFSET, np.sqrt(np.clip(var, 0.0, None)) * scale


def nearest_values(spec: TaskSpec, round_state: Round) -> np.ndarray:
    """For every tile, the mean shown value of the revealed tiles nearest to it (a revealed
    tile: its own mean; several at the same distance: the mean of their means)."""
    shown: dict[int, list[int]] = {}
    for observation in round_state.history:
        shown.setdefault(observation.tile, []).append(observation.shown)
    revealed = sorted(shown)
    means = np.array([np.mean(shown[tile]) for tile in revealed])
    distance = distances(spec.shape)[:, revealed]
    nearest = distance == distance.min(axis=1, keepdims=True)
    return (nearest * means).sum(axis=1) / nearest.sum(axis=1)


def with_flags(probes: pd.DataFrame) -> pd.DataFrame:
    """The probe table with the column `flag` (`flag_of`) of every row. A row with an estimate
    and no range (possible only in a table not written by a run) has no range to flag: "ok"."""
    def flag(estimate: float, low: float, high: float) -> str:
        if not pd.isna(estimate) and (pd.isna(low) or pd.isna(high)):
            return "ok"
        return flag_of(None if pd.isna(estimate) else estimate, None if pd.isna(low) else low,
                       None if pd.isna(high) else high)

    return probes.assign(flag=[flag(*values) for values in zip(probes["estimate"], probes["low"], probes["high"])])


def flag_of(estimate: float | None, low: float | None, high: float | None) -> str:
    """What is odd about a tile's answer: `missing` (no estimate), `negative` (an estimate
    below 0, although every payoff is above 0), `inverted` (low above high), else `ok`. A low
    below 0 alone is not flagged: a wide range around a small estimate reaches there.
    Nothing is repaired: the values stay in the table as written."""
    if estimate is None:
        return "missing"
    if estimate < 0:
        return "negative"
    return "inverted" if low > high else "ok"


def probe_rows(state: State, round_state: Round, ask: int, tiles: Sequence[int], attention: Sequence[int],
               estimates: Mapping[int, Sequence[float]]) -> list[dict]:
    """The rows of one ask in `probes.csv`: one per listed tile, with its estimate if any (the
    analysis flags the answers, `with_flags`)."""
    spec = state.spec
    round_plan = round_state.plan
    revealed = sorted({observation.tile for observation in round_state.history})
    nearest_distance = distances(spec.shape)[:, revealed].min(axis=1)
    nearest_value = nearest_values(spec, round_state)
    gp, _ = gp_shown(spec, round_state, spec.classes[state.plan.env_class])
    state_mean = float(np.mean([observation.shown for observation in round_state.history]))
    rows = []
    for tile in tiles:
        estimate, low, high = estimates.get(tile, (None, None, None))
        landscape = float(round_plan.landscape.flat[tile])
        rows.append({
            "_table": "probes.csv", "state": state.name, "env_class": state.plan.env_class, "goal": state.goal,
            "structure": state.plan.structure, "source": state.source, "n_revealed": len(round_state.history),
            "condition": state.condition, "clicks_left": round_state.clicks_left, "ask": ask, "tile": int(tile), "shape": run.shape_text(spec.shape),
            "distance": int(nearest_distance[tile]), "bin": bin_of(int(nearest_distance[tile])),
            "nearest_value": round(float(nearest_value[tile]), 4), "state_mean": round(state_mean, 4),
            "true_value": round(spec.reward_max * landscape, 4),
            "true_shown": round(landscape * round_plan.scale + SHOWN_OFFSET, 4), "scale": round_plan.scale,
            "gp_value": round(float(gp[tile]), 4), "estimate": estimate, "low": low, "high": high,
            "is_attention_check": tile in attention,
        })
    return rows


def state_rows(state: State, round_state: Round, table: str = "probe_states.csv") -> list[dict]:
    """The observations of a state as rows of a state table (`STATE_COLUMNS`)."""
    return [{"_table": table, "state": state.name, "env_class": state.plan.env_class,
             "condition": state.condition, "click": click,
             "tile": observation.tile, "z": observation.z, "shown": observation.shown,
             "scale": round_state.plan.scale}
            for click, observation in enumerate(round_state.history)]


def probe_record(text: str, shape: Sequence[int], tiles: Sequence[int]) -> dict:
    """The parse record of a probe reply."""
    parsed = prompt.parse_probe(text, shape, tiles)
    return {"estimates": {str(tile): [e.estimate, e.low, e.high] for tile, e in parsed.estimates.items()},
            "missing": list(parsed.missing), "strict": parsed.strict}


def _table(rows: list[dict], name: str, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([row for row in rows if row["_table"] == name], columns=columns)


# --------------------------------------------------------------------------------------
# The two kinds of arm (same functions as `run.Play`)
# --------------------------------------------------------------------------------------


class Probe:
    """Arms of kind `probe`: a unit is a state (with `mode = "horizon"`: a state in one of
    the two conditions); every ask is one call of kind `probe`."""

    @staticmethod
    def units(arm: Arm, runs_dir: Path) -> list:
        if arm.mode != "horizon":
            return arm_states(arm, runs_dir)
        return [{**record, "id": f"{record['id']}_{condition}", "state": record["id"], "condition": condition}
                for record in arm_states(arm, runs_dir) for condition in HORIZON_CONDITIONS]

    @staticmethod
    def label(unit: Mapping) -> str:
        return unit["id"]

    @staticmethod
    def n_calls(arm: Arm, unit: Mapping) -> int:
        return arm.asks

    @staticmethod
    def _asks(arm: Arm, state: State, round_state: Round) -> list[tuple[int, list[int], list[int], str]]:
        judged, attention = probe_tiles(state, arm.tiles_per_bin)
        asks = []
        for ask in range(1, arm.asks + 1):
            tiles = ask_order(state, judged + attention, ask)
            asks.append((ask, tiles, attention, prompt.render_probe(round_state, tiles, state.goal, arm.prompt)))
        return asks

    @staticmethod
    def dry_prompts(arm: Arm, unit: Mapping, runs_dir: Path | None = None) -> tuple[str, list[str]]:
        state = state_of(arm, unit)
        texts = [text for _, _, _, text in Probe._asks(arm, state, state.round())]
        return prompt.render_prefix(state.plan, state.goal, arm.prompt), texts

    @staticmethod
    def answer_tokens(arm: Arm) -> int:
        return PROBE_TOKENS_PER_TILE * (len(BINS) * arm.tiles_per_bin + ATTENTION_TILES)

    @staticmethod
    def settings(arm: Arm) -> list:
        extra = ([arm.mode] if arm.mode else []) + ([{"cut": arm.cut}] if arm.cut else [])
        return [arm.states, arm.n_states, arm.asks, arm.tiles_per_bin, list(SIZES), [list(b) for b in BINS], *extra]

    @staticmethod
    def play(session: run.ArmRun, unit: Mapping) -> list[dict]:
        arm = session.arm
        state = state_of(arm, unit)
        round_state = state.round()
        shape = state.spec.shape
        log = session.unit(state.id, prompt.render_prefix(state.plan, state.goal, arm.prompt))
        rows = state_rows(state, round_state)
        for ask, tiles, attention, text in Probe._asks(arm, state, round_state):
            line = log.ask("probe", text, round_index=state.round_index, click=len(round_state.history),
                           attempt=ask, parse=lambda reply, tiles=tiles: probe_record(reply, shape, tiles))
            estimates = {int(tile): values for tile, values in line["parse"]["estimates"].items()}
            rows += probe_rows(state, round_state, ask, tiles, attention, estimates)
        return rows

    @staticmethod
    def tables(arm: Arm, rows: list[dict]) -> dict[str, pd.DataFrame]:
        return {"probes.csv": _table(rows, "probes.csv", PROBE_COLUMNS),
                "probe_states.csv": _table(rows, "probe_states.csv", STATE_COLUMNS)}


class Replay:
    """Arms of kind `replay`: a unit is a state in one condition; every ask is one call of
    kind `replay` with the decision question. An invalid reply is a row, not asked again."""

    @staticmethod
    def units(arm: Arm, runs_dir: Path) -> list:
        conditions = {"transplant": CONDITIONS, "horizon": HORIZON_CONDITIONS}.get(arm.mode, ("base",))
        return [{**record, "id": f"{record['id']}_{condition}", "state": record["id"], "condition": condition}
                for record in arm_states(arm, runs_dir) for condition in conditions]

    @staticmethod
    def label(unit: Mapping) -> str:
        return unit["id"]

    @staticmethod
    def n_calls(arm: Arm, unit: Mapping) -> int:
        return arm.repeat

    @staticmethod
    def _text(arm: Arm, state: State, round_state: Round) -> str:
        return prompt.render_state(round_state, state.goal, arm.prompt, arm.reply, arm.think_words)

    @staticmethod
    def dry_prompts(arm: Arm, unit: Mapping, runs_dir: Path | None = None) -> tuple[str, list[str]]:
        state = state_of(arm, unit)
        text = Replay._text(arm, state, state.round())
        return prompt.render_prefix(state.plan, state.goal, arm.prompt), [text] * arm.repeat

    @staticmethod
    def answer_tokens(arm: Arm) -> int:
        return run.Play.answer_tokens(arm)

    @staticmethod
    def settings(arm: Arm) -> list:
        extra = [{"cut": arm.cut}] if arm.cut else []
        return [arm.states, arm.n_states, arm.mode, arm.repeat, arm.reply, arm.think_words, list(SIZES), *extra]

    @staticmethod
    def play(session: run.ArmRun, unit: Mapping) -> list[dict]:
        arm = session.arm
        state = state_of(arm, unit)
        round_state = state.round()
        shape = state.spec.shape
        distance = distances(shape)
        log = session.unit(state.id, prompt.render_prefix(state.plan, state.goal, arm.prompt))
        text = Replay._text(arm, state, round_state)
        last, target = round_state.history[-1].tile, state.target()
        revealed = {observation.tile for observation in round_state.history}
        # The transplant analysis needs the observations of each state as asked in its base condition.
        rows = state_rows(state, round_state, "replay_states.csv") if (
            arm.mode == "transplant" and state.condition == "base") else []
        for ask in range(1, arm.repeat + 1):
            line = log.ask("replay", text, round_index=state.round_index, click=len(round_state.history),
                           attempt=ask, parse=lambda reply: run.decision_record(reply, shape))
            tile = line["parse"]["tile"]
            rows.append({
                "_table": "replays.csv",
                "state": unit["state"], "env_class": state.plan.env_class, "goal": state.goal,
                "structure": state.plan.structure, "source": state.source,
                "n_revealed": len(round_state.history), "condition": state.condition,
                "clicks_left": round_state.clicks_left, "ask": ask,
                "tile": tile, "valid": tile is not None, "reason": line["parse"]["reason"],
                "is_new": None if tile is None else tile not in revealed,
                "shape": run.shape_text(shape), "last_tile": last, "target": target,
                "distance_to_last": None if tile is None else int(distance[tile, last]),
                "distance_to_target": None if tile is None or target is None else int(distance[tile, target]),
            })
        return rows

    @staticmethod
    def tables(arm: Arm, rows: list[dict]) -> dict[str, pd.DataFrame]:
        frame = _table(rows, "replays.csv", REPLAY_COLUMNS)
        for column in ("tile", "target", "distance_to_last", "distance_to_target"):
            frame[column] = frame[column].astype("Int64")
        tables = {"replays.csv": frame}
        if arm.mode == "transplant":
            tables["replay_states.csv"] = _table(rows, "replay_states.csv", STATE_COLUMNS)
        return tables


# --------------------------------------------------------------------------------------
# Synthetic responders: known beliefs in the reply format, to test the analysis
# --------------------------------------------------------------------------------------

RESPONDERS = ("gp", "nearest", "mean")


def synthetic_reply(responder: str, state: State, round_state: Round, tiles: Sequence[int],
                    lam: float | None = None) -> str:
    """The reply of a responder with a known belief, in the probe's reply format.

    `gp`       the GP prediction with length-scale `lam` (default: the class's own), range
               the central 80% interval of its posterior
    `nearest`  copies the value of the nearest revealed tile, range of plus or minus 10
    `mean`     answers the mean of the state for every tile, range of plus or minus 15
    """
    spec = state.spec
    if responder == "gp":
        estimate, sd = gp_shown(spec, round_state, spec.classes[state.plan.env_class] if lam is None else lam)
        half = Z80 * sd
    elif responder == "nearest":
        estimate, half = nearest_values(spec, round_state), np.full(spec.n_tiles, 10.0)
    elif responder == "mean":
        mean = np.mean([observation.shown for observation in round_state.history])
        estimate, half = np.full(spec.n_tiles, mean), np.full(spec.n_tiles, 15.0)
    else:
        raise ValueError(f"unknown responder {responder!r}; available: {', '.join(RESPONDERS)}")
    return "\n".join(f"{prompt.to_text(tile, spec.shape)}: {estimate[tile]:.2f}, "
                     f"{estimate[tile] - half[tile]:.2f}, {estimate[tile] + half[tile]:.2f}" for tile in tiles)


def synthetic_tables(arm: Arm, reply: Callable[[State, Round, Sequence[int]], str],
                     runs_dir: Path = run.RUNS) -> dict[str, pd.DataFrame]:
    """The tables a probe arm would give if `reply(state, round_state, tiles)` answered
    every ask: the same states, tiles, parser and rows as a paid run, without any call."""
    rows: list[dict] = []
    for unit in Probe.units(arm, runs_dir):
        state = state_of(arm, unit)
        round_state = state.round()
        rows += state_rows(state, round_state)
        for ask, tiles, attention, _ in Probe._asks(arm, state, round_state):
            record = probe_record(reply(state, round_state, tiles), state.spec.shape, tiles)
            estimates = {int(tile): values for tile, values in record["estimates"].items()}
            rows += probe_rows(state, round_state, ask, tiles, attention, estimates)
    return Probe.tables(arm, rows)


# --------------------------------------------------------------------------------------
# Analysis: pure functions of the tables
# --------------------------------------------------------------------------------------


def judged(probes: pd.DataFrame) -> pd.DataFrame:
    """The rows that carry a belief: unrevealed tiles with an estimate."""
    return probes[~probes["is_attention_check"].astype(bool) & probes["estimate"].notna()]


def _slope(frame: pd.DataFrame) -> float:
    x = (frame["nearest_value"] - frame["state_mean"]).to_numpy(dtype=float)
    y = (frame["estimate"] - frame["state_mean"]).to_numpy(dtype=float)
    return _slope_xy(x, y)


def _slope_xy(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def gradient(probes: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """The generalisation gradient `b(d)` per distance bin.

    `b` is the least-squares slope (with intercept) of `estimate - state mean` on
    `nearest observed value - state mean` over the judged tiles of the bin. Copying the
    nearest observation gives 1 and answering the state mean gives 0. A GP declines with
    distance, roughly as `exp(-d^2 / (2 lambda^2))`, but not to 0: far from every revealed
    tile it answers its prior mean (the middle of the round's scale), and an answer that is
    constant within a round has a positive slope here, because answer and nearest value are
    both taken relative to the same state mean. Reference curves are therefore computed by
    putting a reference responder's answers through this function on the same rows, never
    taken from a formula. `low` and `high` bound a 95% percentile interval from `n_boot`
    resamples of whole states.

    Returns one row per bin present: `bin`, `n` (tiles), `n_states`, `slope`, `low`, `high`.
    """
    data = judged(probes)
    rng = np.random.default_rng(seed)
    rows = []
    for label in BIN_LABELS:
        in_bin = data[data["bin"].astype(str) == label]
        if in_bin.empty:
            continue
        by_state = [frame for _, frame in in_bin.groupby("state")]
        # The x and y of each state, computed once: concatenating them per resample gives the
        # same numbers as concatenating the frames, much faster.
        xs = [(frame["nearest_value"] - frame["state_mean"]).to_numpy(dtype=float) for frame in by_state]
        ys = [(frame["estimate"] - frame["state_mean"]).to_numpy(dtype=float) for frame in by_state]
        boot = []
        for _ in range(n_boot):
            picks = rng.integers(len(by_state), size=len(by_state))
            boot.append(_slope_xy(np.concatenate([xs[i] for i in picks]), np.concatenate([ys[i] for i in picks])))
        boot = np.array(boot)[~np.isnan(boot)]
        low, high = (np.percentile(boot, [2.5, 97.5]) if len(boot) else (np.nan, np.nan))
        rows.append({"bin": label, "n": len(in_bin), "n_states": len(by_state), "slope": _slope(in_bin),
                     "low": float(low), "high": float(high)})
    return pd.DataFrame(rows, columns=["bin", "n", "n_states", "slope", "low", "high"])


REFERENCES = {"gp": "gp_value", "nearest": "nearest_value", "mean": "state_mean"}


def errors(probes: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute error against the true landscape (noise-free shown points) per distance
    bin: of the estimates (`model`) and of three reference predictors on the same tiles, the
    GP at the true length-scale (`gp`), the nearest observation (`nearest`) and the state
    mean (`mean`). One row per bin present, plus a row `all`."""
    data = judged(probes)
    rows = []
    for label in (*BIN_LABELS, "all"):
        in_bin = data if label == "all" else data[data["bin"].astype(str) == label]
        if in_bin.empty:
            continue
        row = {"bin": label, "n": len(in_bin),
               "model": float((in_bin["estimate"] - in_bin["true_shown"]).abs().mean())}
        for name, column in REFERENCES.items():
            row[name] = float((in_bin[column] - in_bin["true_shown"]).abs().mean())
        rows.append(row)
    return pd.DataFrame(rows, columns=["bin", "n", "model", *REFERENCES])


def reference_distances(probes: pd.DataFrame) -> dict[str, float]:
    """Mean absolute difference between the estimates and each reference predictor
    (`gp`, `nearest`, `mean`) over the judged tiles: which simple belief the answers are
    closest to."""
    data = judged(probes)
    return {name: float((data["estimate"] - data[column]).abs().mean()) for name, column in REFERENCES.items()}


def fit_length_scale(probes: pd.DataFrame, states: pd.DataFrame, spec: TaskSpec,
                     lambdas: Sequence[float] | None = None) -> tuple[float, pd.DataFrame]:
    """The length-scale whose GP predictions are closest to the estimates.

    For each length-scale of the grid (default: 41 values from 0.25 to 8, geometric), the GP
    is conditioned on each state's observations (`states`, the table `probe_states.csv`) and
    its predictions for the judged tiles are compared with the estimates. Returns the
    length-scale with the smallest sum of squared differences and the whole curve
    (`lambda`, `sse`).
    """
    lambdas = np.round(np.geomspace(0.25, 8.0, 41), 4) if lambdas is None else np.asarray(lambdas, dtype=float)
    data = judged(probes)
    sse = np.zeros(len(lambdas))
    for state, rows in data.groupby("state"):
        # one row per click: a horizon-mode run lists a state once per condition
        observed = states[states["state"] == state].drop_duplicates("click").sort_values("click")
        y = cogmodels.normalise(observed["z"].to_numpy(dtype=float), spec.reward_max)
        tiles = rows["tile"].to_numpy(dtype=int)
        scale = float(observed["scale"].iloc[0])
        for i, lam in enumerate(lambdas):
            mean, _ = cogmodels.gp_posterior(spec.shape, observed["tile"].to_numpy(dtype=int), y, float(lam))
            predicted = (mean[tiles] + 0.5) * scale + SHOWN_OFFSET
            sse[i] += float(((rows["estimate"].to_numpy(dtype=float) - predicted) ** 2).sum())
    return float(lambdas[int(np.argmin(sse))]), pd.DataFrame({"lambda": lambdas, "sse": sse})


def ranges(probes: pd.DataFrame) -> pd.DataFrame:
    """Coverage and width of the stated 80% ranges per distance bin: the share of judged
    tiles whose noise-free shown value lies within `[low, high]`, and the mean of
    `high - low`. Answers flagged `negative` or `inverted` are not ranges of points and are
    left out; `n_flagged` counts them. One row per bin present, plus a row `all`."""
    data = with_flags(judged(probes))
    data = data[data["low"].notna() & data["high"].notna()]
    rows = []
    for label in (*BIN_LABELS, "all"):
        in_bin = data if label == "all" else data[data["bin"].astype(str) == label]
        if in_bin.empty:
            continue
        sound = in_bin[in_bin["flag"].astype(str) == "ok"]
        inside = (sound["low"] <= sound["true_shown"]) & (sound["true_shown"] <= sound["high"])
        rows.append({"bin": label, "n": len(sound), "n_flagged": len(in_bin) - len(sound),
                     "coverage": float(inside.mean()) if len(sound) else float("nan"),
                     "width": float((sound["high"] - sound["low"]).mean()) if len(sound) else float("nan")})
    return pd.DataFrame(rows, columns=["bin", "n", "n_flagged", "coverage", "width"])


def flags(probes: pd.DataFrame) -> dict[str, int]:
    """How many listed tiles carry each flag (`FLAGS`), over all asks."""
    counts = with_flags(probes)["flag"].astype(str).value_counts()
    return {flag: int(counts.get(flag, 0)) for flag in FLAGS}


def attention(probes: pd.DataFrame, tolerance: float = ATTENTION_TOLERANCE) -> dict[str, Any]:
    """Accuracy on the attention check: the share of listed revealed tiles whose estimate is
    within `tolerance` shown points of the value that tile showed (its mean if it was
    clicked more than once). A missing estimate counts as wrong."""
    checks = probes[probes["is_attention_check"].astype(bool)]
    correct = (checks["estimate"] - checks["nearest_value"]).abs() <= tolerance
    return {"n": int(len(checks)), "accuracy": float(correct.mean()) if len(checks) else float("nan")}


# --------------------------------------------------------------------------------------
# Analysis of replays: pure functions of `replays.csv` and `replay_states.csv`
# --------------------------------------------------------------------------------------


def n_tiles_of(replays: pd.DataFrame) -> int:
    """The number of tiles of the grid the replays were asked on (from the `shape` column)."""
    return math.prod(int(n) for n in str(replays["shape"].iloc[0]).split("x"))


def choice_distribution(replays: pd.DataFrame) -> pd.DataFrame:
    """The configuration's own choice distribution in every state and condition.

    One row per state, condition and tile chosen at least once: `n` (valid asks that chose
    it), `share` (of the valid asks of that state and condition), and with it `asks` (all
    asks) and `invalid` (asks without a valid tile). Sorted by state, condition and falling
    share.
    """
    rows = []
    for (state, condition), frame in replays.groupby(["state", "condition"], sort=True):
        valid = frame[frame["valid"].astype(bool)]
        counts = valid["tile"].astype(int).value_counts()
        for tile, n in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
            rows.append({"state": state, "condition": condition, "tile": int(tile), "n": int(n),
                         "share": n / len(valid), "asks": len(frame), "invalid": len(frame) - len(valid)})
    return pd.DataFrame(rows, columns=["state", "condition", "tile", "n", "share", "asks", "invalid"])


def _entropy(counts: np.ndarray) -> float:
    """The entropy (in nats) of the frequencies of a vector of counts."""
    counts = counts[counts > 0]
    return float(-(counts / counts.sum() * np.log(counts / counts.sum())).sum())


def _jackknife_entropy(counts: np.ndarray) -> float:
    """The jackknife estimate of the entropy behind a vector of counts (at least 2 in all)."""
    n = counts.sum()
    left_out = 0.0
    for i, count in enumerate(counts):  # leaving out any of the `count` asks of tile i gives the same
        fewer = counts.copy()
        fewer[i] -= 1
        left_out += count * _entropy(fewer)
    return n * _entropy(counts) - (n - 1) * left_out / n


def replay_ceiling(replays: pd.DataFrame, alpha: float = 0.5) -> pd.DataFrame:
    """How predictable the configuration's choices are from its own choice distribution: the
    ceiling next to which a model's predictive accuracy is read.

    For every state (base condition, valid asks only, at least two of them) with `n` asks on
    `k` distinct tiles, three estimates of the expected log-likelihood per choice of the best
    possible predictor, the state's true choice distribution (which is minus its entropy):

        ll_plugin     the log-likelihood of the asks under their own frequencies. It uses
                      every ask twice, to estimate the distribution and to score it, and is
                      therefore too high; it is reported only to show the size of that bias
        ll_corrected  minus the jackknifed entropy, `n H - (n - 1) mean_i H(-i)`, where H
                      is the entropy of the frequencies and `H(-i)` the same with ask `i`
                      left out (`_jackknife_entropy`). The jackknife removes the leading
                      term of the small-sample bias and is exactly 0 when every ask chose
                      the same tile. What is left depends on how many tiles the choices
                      spread over: in simulation with 8 asks, about 0.02 nats when the
                      choices fall on 3 or 6 tiles, but 0.28 nats too high when they fall
                      on 20, most of which are never seen in 8 asks. It is the upper end of the interval, not the ceiling
        ll_held_out   every ask scored under the frequencies of the other `n - 1` asks, with
                      `alpha` pseudo-counts spread evenly over all tiles so that a tile
                      chosen once has a probability. No ask is used twice, so this is what a
                      predictor built from `n - 1` asks achieves; it lies well below the
                      ceiling when asks are few. It is the lower end of the interval

    The ceiling is reported as the interval from `ll_held_out` to `ll_corrected`, with `k`,
    the number of distinct tiles chosen: the interval is narrow, and the upper end to be
    trusted, when `n` is several times `k`. `r2_*` is `1 + ll / ln(number of tiles)`, the
    scale of the model fits (0 = uniform choice, 1 = perfect prediction). One row per state;
    `summarise_ceiling` averages them.
    """
    tiles = n_tiles_of(replays)
    rows = []
    base = replays[(replays["condition"] == "base") & replays["valid"].astype(bool)]
    for state, frame in base.groupby("state", sort=True):
        counts = frame["tile"].astype(int).value_counts().to_numpy(dtype=float)
        n, k = counts.sum(), len(counts)
        if n < 2:
            continue
        plugin = float((counts * np.log(counts / n)).sum() / n)
        corrected = min(0.0, -_jackknife_entropy(counts))
        held_out = float((counts * np.log((counts - 1 + alpha / tiles) / (n - 1 + alpha))).sum() / n)
        rows.append({"state": state, "n": int(n), "k": k, "ll_plugin": plugin, "ll_corrected": corrected,
                     "ll_held_out": held_out})
    out = pd.DataFrame(rows, columns=["state", "n", "k", "ll_plugin", "ll_corrected", "ll_held_out"])
    for name in ("plugin", "corrected", "held_out"):
        out[f"r2_{name}"] = 1 + out[f"ll_{name}"] / math.log(tiles)
    return out


def summarise_ceiling(ceiling: pd.DataFrame) -> dict[str, float]:
    """The replay ceiling over states: the number of states, the mean number of asks (`n`)
    and of distinct tiles chosen (`k`) per state, the mean of every estimate of
    `replay_ceiling`, and the interval they give, `ll_low`..`ll_high` and `r2_low`..`r2_high`
    (held-out to corrected)."""
    means = {name: float(ceiling[name].mean()) for name in ceiling.columns if name.startswith(("ll_", "r2_"))}
    return {"n_states": int(len(ceiling)), "n": float(ceiling["n"].mean()), "k": float(ceiling["k"].mean()), **means,
            "ll_low": means["ll_held_out"], "ll_high": means["ll_corrected"],
            "r2_low": means["r2_held_out"], "r2_high": means["r2_corrected"]}


def transplant_effects(replays: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    """What a changed observation does to the choices (replay mode `transplant`).

    For every state and both changed tiles (`where` = near to or far from the tile clicked
    last), per condition `base`, `high` and `low` (the tile showing the top or the bottom of
    the scale): the share of valid asks that click an unrevealed tile next to the changed
    tile (`neighbour_*`, Manhattan distance 1) and the share that click the changed tile
    again (`target_*`). `neighbour_high - neighbour_low` above 0 means the model moves towards
    the neighbours of a tile it believes to be good: generalisation in choice. `states` is
    `replay_states.csv`. One row per state and `where`; `summarise_transplants` averages.
    """
    shape = tuple(int(n) for n in str(replays["shape"].iloc[0]).split("x"))
    distance = distances(shape)
    rows = []
    for state, frame in replays.groupby("state", sort=True):
        revealed = sorted(set(states[states["state"] == state]["tile"].astype(int)))
        valid = frame[frame["valid"].astype(bool)]
        for where in ("near", "far"):
            changed = frame[frame["condition"] == f"high-{where}"]["target"].dropna()
            if changed.empty:
                continue
            target = int(changed.iloc[0])
            beside = [tile for tile in np.flatnonzero(distance[target] == 1) if tile not in revealed]
            row: dict[str, Any] = {"state": state, "where": where, "target": target, "n_neighbours": len(beside)}
            for label, condition in (("base", "base"), ("high", f"high-{where}"), ("low", f"low-{where}")):
                asks = valid[valid["condition"] == condition]["tile"].astype(int)
                row[f"n_{label}"] = len(asks)
                row[f"neighbour_{label}"] = float(asks.isin(beside).mean()) if len(asks) else float("nan")
                row[f"target_{label}"] = float((asks == target).mean()) if len(asks) else float("nan")
            rows.append(row)
    columns = ["state", "where", "target", "n_neighbours"] + [
        f"{measure}_{label}" for label in ("base", "high", "low") for measure in ("n", "neighbour", "target")]
    return pd.DataFrame(rows, columns=columns)


def summarise_transplants(effects: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Per `where` and measure (`neighbour`, `target`): the mean over states of high minus
    low, of high minus base and of low minus base, each with a 95% percentile interval from
    `n_boot` resamples of states."""
    rng = np.random.default_rng(seed)
    rows = []
    for where, frame in effects.groupby("where", sort=False):
        for measure in ("neighbour", "target"):
            for first, second in (("high", "low"), ("high", "base"), ("low", "base")):
                gaps = (frame[f"{measure}_{first}"] - frame[f"{measure}_{second}"]).dropna().to_numpy()
                if len(gaps) == 0:
                    continue
                boot = gaps[rng.integers(len(gaps), size=(n_boot, len(gaps)))].mean(axis=1)
                low, high = np.percentile(boot, [2.5, 97.5])
                rows.append({"where": where, "measure": measure, "contrast": f"{first}-{second}",
                             "n_states": len(gaps), "mean": float(gaps.mean()), "low": float(low), "high": float(high)})
    return pd.DataFrame(rows, columns=["where", "measure", "contrast", "n_states", "mean", "low", "high"])


# --------------------------------------------------------------------------------------
# Do choices follow beliefs? A choice rule whose only input is the elicited beliefs
# --------------------------------------------------------------------------------------

BELIEF_BOUND = 50.0  # bound on both weights of the belief rule


def belief_table(probes: pd.DataFrame, by_condition: bool = False) -> pd.DataFrame:
    """Per state and listed tile, the elicited belief in units of the round's scale:
    `estimate` (mean over asks of estimate / scale) and `width` (mean of (high - low) /
    scale; 0 where no range was given). Tiles without any estimate are left out; revealed
    tiles listed as attention checks are kept, since they can be chosen too.

    With `by_condition` the asks are averaged per state, condition and tile, and the table
    keeps the column `condition`. Without it, a table that holds more than one condition
    (a horizon probe) raises: averaging beliefs stated under different round lengths would
    mix the conditions."""
    if not by_condition and "condition" in probes.columns and probes["condition"].nunique() > 1:
        raise ValueError("the probe table holds several conditions "
                         f"({', '.join(sorted(map(str, probes['condition'].unique())))}); "
                         "average per condition (by_condition=True) and pair each with its own choices")
    data = with_flags(probes[probes["estimate"].notna()])
    data["estimate"] = data["estimate"] / data["scale"]
    data["width"] = ((data["high"] - data["low"]) / data["scale"]).fillna(0.0)
    data.loc[data["flag"].astype(str) != "ok", "width"] = 0.0  # a flagged answer states no usable range
    keys = ["state", "condition", "tile"] if by_condition else ["state", "tile"]
    return data.groupby(keys, as_index=False)[["estimate", "width"]].mean()


def belief_choice_probabilities(estimates: Sequence[float], widths: Sequence[float],
                                weights: Sequence[float]) -> np.ndarray:
    """Choice probabilities over the judged tiles of one state under the belief rule:
    softmax of `weights[0] * estimate + weights[1] * width`.

    The first weight says how strongly choices go to tiles believed to be good (0: beliefs
    do not matter); the second is a bonus (or, if negative, a penalty) for tiles whose stated
    range is wide, the stated-uncertainty counterpart of an exploration bonus.
    """
    utility = weights[0] * np.asarray(estimates, dtype=float) + weights[1] * np.asarray(widths, dtype=float)
    utility -= utility.max()
    p = np.exp(utility)
    return p / p.sum()


def _belief_states(beliefs: pd.DataFrame, replays: pd.DataFrame, condition: str = "base") -> dict[str, dict]:
    """Per state with beliefs and replayed choices: the judged tiles with their beliefs, how
    often each was chosen, and the number of valid choices on and off the judged tiles.
    Choices are taken from `condition` only; beliefs with a column `condition` must all be
    of that condition."""
    if "condition" in beliefs.columns and set(beliefs["condition"].astype(str)) - {condition}:
        raise ValueError(f"beliefs of condition(s) {sorted(set(beliefs['condition'].astype(str)) - {condition})} "
                         f"cannot be paired with choices of condition {condition}")
    out = {}
    base = replays[(replays["condition"] == condition) & replays["valid"].astype(bool)]
    for state, frame in beliefs.groupby("state", sort=True):
        chosen = base[base["state"] == state]["tile"].astype(int)
        if chosen.empty:
            continue
        tiles = frame["tile"].to_numpy(dtype=int)
        counts = np.array([(chosen == tile).sum() for tile in tiles], dtype=float)
        out[state] = {"estimate": frame["estimate"].to_numpy(dtype=float), "width": frame["width"].to_numpy(dtype=float),
                      "counts": counts, "n": len(chosen), "tiles": tiles, "chosen": chosen.to_numpy(dtype=int)}
    return out


def _belief_nll(weights: Sequence[float], states: Sequence[dict]) -> float:
    total = 0.0
    for state in states:
        p = belief_choice_probabilities(state["estimate"], state["width"], weights)
        total -= float((state["counts"] * np.log(np.clip(p, 1e-12, None))).sum())
    return total


def fit_belief_rule(states: Sequence[dict]) -> np.ndarray:
    """The two weights that maximise the likelihood of the choices on judged tiles in the
    given states (L-BFGS-B from several starts, both weights within +-`BELIEF_BOUND`)."""
    from scipy.optimize import minimize

    best = None
    for start in ((0.0, 0.0), (5.0, 0.0), (20.0, 5.0), (5.0, -5.0)):
        found = minimize(_belief_nll, start, args=(states,), method="L-BFGS-B", bounds=[(-BELIEF_BOUND, BELIEF_BOUND)] * 2)
        if best is None or found.fun < best.fun:
            best = found
    return np.asarray(best.x, dtype=float)


def same_boards(probe_arm: Arm | Mapping[str, Any], replay_arm: Arm | Mapping[str, Any]) -> bool:
    """True if the beliefs of a probe arm and the choices of a replay arm can be paired state
    by state for the belief rule: the same model, task, prompt version and structure
    condition, states from the same source cut after the same number of clicks, beliefs
    asked without stated round lengths (not horizon mode) and choices replayed as they were
    (repeat mode).

    State ids number the states of a cell (`<class>_<goal>_s<k>`) whatever the cut, so arms
    that differ only in `cut` share ids for boards with different clicks, and a horizon probe
    judges each board under two round lengths. Either an arm record (`config.json`) or a
    plan arm is accepted.
    """
    if _arm_field(probe_arm, "mode") == "horizon" or _arm_field(replay_arm, "mode") != "repeat":
        return False
    return all(_arm_field(probe_arm, name) == _arm_field(replay_arm, name) for name in BOARD_FIELDS)


BOARD_FIELDS = ("model", "task", "prompt", "structure", "states", "cut")
"""The settings two arms must share to ask on the same boards."""


def _arm_field(arm: Arm | Mapping[str, Any], name: str) -> Any:
    return arm.get(name, 0 if name == "cut" else "") if isinstance(arm, Mapping) else getattr(arm, name)


def same_boards_horizon(probe_arm: Arm | Mapping[str, Any], replay_arm: Arm | Mapping[str, Any]) -> bool:
    """The pairing of a forecast (probe) arm with a choice (replay) arm: a probe
    arm and a replay arm both of horizon mode, with the same model, task, prompt version,
    structure condition, source of states and cut. Their beliefs and choices are paired per
    condition (`horizon_belief_rule`), never across conditions. Whether the boards behind the
    shared state ids are the same is checked on the arms' units (`check_same_records`)."""
    if _arm_field(probe_arm, "mode") != "horizon" or _arm_field(replay_arm, "mode") != "horizon":
        return False
    return all(_arm_field(probe_arm, name) == _arm_field(replay_arm, name) for name in BOARD_FIELDS)


BOARD_RECORD_FIELDS = ("env_class", "goal", "source", "participant", "round", "tiles", "observed")


def check_same_records(probe_units: Sequence[Mapping], replay_units: Sequence[Mapping]) -> list[str]:
    """The states (by their id without the condition) that two arms' units share, after
    checking that each names the same board in both: the same class, goal, source, person,
    round, clicks and recorded payoffs. Raises if a shared state differs in any of these, or
    if no state is shared."""
    def boards(units: Sequence[Mapping]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for unit in units:
            name = unit.get("state") or unit["id"]
            board = {field: unit.get(field) for field in BOARD_RECORD_FIELDS}
            if out.setdefault(name, board) != board:
                raise ValueError(f"state {name} names two different boards within one arm")
        return out

    probe_boards, replay_boards = boards(probe_units), boards(replay_units)
    shared = sorted(set(probe_boards) & set(replay_boards))
    if not shared:
        raise ValueError("the two arms share no state")
    for name in shared:
        if probe_boards[name] != replay_boards[name]:
            differ = [field for field in BOARD_RECORD_FIELDS if probe_boards[name][field] != replay_boards[name][field]]
            raise ValueError(f"state {name} is a different board in the two arms (differs in {', '.join(differ)})")
    return shared


def belief_rule(probes: pd.DataFrame, replays: pd.DataFrame) -> pd.DataFrame:
    """Score the belief rule on the replayed choices of the states the beliefs were elicited
    on, out of sample.

    `probes` and `replays` are the tables of a probe arm and of a replay arm (mode `repeat`)
    of one configuration on the same states (matched by the `state` column). For each state
    the two weights are fitted on all other states (`fit_belief_rule`) and the state's own
    replayed choices are scored. A probe judges only some tiles, so the rule can speak only
    about choices that fall on judged tiles: the score is their mean log-likelihood given
    that the choice is a judged tile, and `covered` says what share of the state's choices
    that is.

    One row per state: `n` (valid choices), `covered`, `n_judged`, `ll_rule`, `ll_uniform`
    (uniform over the judged tiles, the rule with both weights 0), `gain` (their difference;
    above 0: the stated beliefs predict where the choices go), and the weights used
    (`w_estimate`, `w_width`). States with no choice on a judged tile have no score. Other
    models are compared on the same footing by renormalising their probabilities over the
    judged tiles of each state.
    """
    return _score_belief_states(_belief_states(belief_table(probes), replays))


def horizon_belief_rule(probes: pd.DataFrame, replays: pd.DataFrame, condition: str) -> pd.DataFrame:
    """The belief rule of `belief_rule` for a horizon probe and a horizon replay on the same
    boards, in one condition (`short` or `long`): the beliefs of a board in
    that condition (asks averaged per board, condition and tile) against the choices on the
    same board in the same condition, the weights fitted leaving that board out.

    Raises if `condition` is not a horizon condition, if either table holds a condition that
    is not one, if no board has both beliefs and choices in the condition, or if a board is
    shown differently in the two tables (class, revealed tiles or clicks left differ): such a
    pair is on different boards or mixes conditions. The result has the column `condition`.
    """
    if condition not in HORIZON_CONDITIONS:
        raise ValueError(f"condition must be one of {HORIZON_CONDITIONS}, not {condition!r}")
    for name, table in (("probe", probes), ("replay", replays)):
        other = set(table["condition"].astype(str)) - set(HORIZON_CONDITIONS)
        if other:
            raise ValueError(f"the {name} table holds conditions {sorted(other)}, which are not horizon conditions")
    beliefs_in = probes[probes["condition"] == condition]
    choices_in = replays[replays["condition"] == condition]
    shown = ["env_class", "n_revealed", "clicks_left"]
    left = beliefs_in.drop_duplicates(["state", *shown])
    right = choices_in.drop_duplicates(["state", *shown])
    for name, table in (("probe", left), ("replay", right)):
        if table["state"].duplicated().any():
            raise ValueError(f"the {name} table shows a board in more than one way in condition {condition}")
    both = left[["state", *shown]].merge(right[["state", *shown]], on="state", suffixes=("_probe", "_replay"))
    if both.empty:
        raise ValueError(f"no board has both beliefs and choices in condition {condition}")
    for column in shown:
        differs = both[both[f"{column}_probe"] != both[f"{column}_replay"]]
        if len(differs):
            raise ValueError(f"board {differs['state'].iloc[0]} differs in {column} between the probe and the replay "
                             f"in condition {condition}: different boards or mixed conditions")
    beliefs = belief_table(beliefs_in, by_condition=True)
    return _score_belief_states(_belief_states(beliefs, choices_in, condition)).assign(condition=condition)


def _score_belief_states(states: Mapping[str, dict]) -> pd.DataFrame:
    """Leave-one-state-out scores of the belief rule (see `belief_rule`)."""
    rows = []
    for name, state in states.items():
        on_judged = state["counts"].sum()
        row = {"state": name, "n": state["n"], "covered": on_judged / state["n"], "n_judged": len(state["counts"]),
               "ll_rule": float("nan"), "ll_uniform": float("nan"), "gain": float("nan"),
               "w_estimate": float("nan"), "w_width": float("nan")}
        others = [other for other_name, other in states.items() if other_name != name and other["counts"].sum() > 0]
        if on_judged > 0 and others:
            weights = fit_belief_rule(others)
            row["ll_rule"] = -_belief_nll(weights, [state]) / on_judged
            row["ll_uniform"] = -math.log(len(state["counts"]))
            row["gain"] = row["ll_rule"] - row["ll_uniform"]
            row["w_estimate"], row["w_width"] = float(weights[0]), float(weights[1])
        rows.append(row)
    return pd.DataFrame(rows, columns=["state", "n", "covered", "n_judged", "ll_rule", "ll_uniform", "gain",
                                       "w_estimate", "w_width"])


# --------------------------------------------------------------------------------------
# Command line: the analysis tables of finished probe and replay runs
# --------------------------------------------------------------------------------------


def arm_units(arm: str, runs_dir: Path, name: str) -> list[dict]:
    """The units of all run folders that hold the data of an arm (`run.data_folders`), in
    folder order: the records the states were built from."""
    return [unit for folder in run.data_folders(arm, runs_dir, name) for unit in run.read_config(folder)["units"]]


def arm_table(arm: str, runs_dir: Path, name: str, keys: Sequence[str]) -> pd.DataFrame:
    """The table `name` of an arm, from all the run folders that hold its data: its finished
    main run folders and, where the plan declared that the pilot unit counts as data, the
    pilot folder they rely on (`run.data_folders`, the rule of `run.load_arm_trials`).
    Raises if the arm has no finished run or if a row (identified by `keys`) is in more
    than one folder."""
    folders = run.data_folders(arm, runs_dir, name)
    if not folders:
        raise FileNotFoundError(f"arm {arm} has no finished run in {runs_dir.name}/")
    table = pd.concat([pd.read_csv(folder / name) for folder in folders], ignore_index=True)
    if table.duplicated(list(keys)).any():
        raise ValueError(f"arm {arm}: {name} holds a state in more than one run folder")
    return table


def analyse(run_dirs: Sequence[Path], out: Path) -> dict[str, pd.DataFrame]:
    """Write the analysis tables of the probe and replay arms that the given run folders
    belong to into `out`, and return them by file name.

    Each folder names its arm; an arm is analysed once, on all the folders that hold its data
    (`arm_table`), whichever of them were given. Probe arms give `gradient.csv`, `errors.csv`,
    `ranges.csv` and `length_scale.csv`; replay arms give `choice_distribution.csv` and
    `ceiling.csv`, with `transplant.csv` and `transplant_summary.csv` (transplant mode) or
    `horizon.csv` (horizon mode); replay arms of repeat mode on the boards of human
    participants also give `next_click.csv` and `next_click_summary.csv` (`human_next_click`;
    not for transplant or horizon mode, whose conditions change the board the person saw),
    and probe arms of horizon mode `horizon_beliefs.csv`. Each file name is prefixed with the arm's name.

    The belief rule is scored for every pair of a probe arm and a repeat-replay arm that
    asked the same model on the same boards (`same_boards`): equal configuration, task,
    prompt version, structure condition, source of states and cut, and a probe not of
    horizon mode. The file is
    `<probe arm>_<replay arm>_belief_rule.csv`. A pair that matches but shares no state with
    both beliefs and choices is an error, not an empty table. A probe arm and a replay arm both
    of horizon mode on the same boards (`same_boards_horizon`, the boards checked on the arms'
    units by `check_same_records`) give one table per condition,
    `<probe arm>_<replay arm>_belief_rule_<condition>.csv` (`horizon_belief_rule`). Nothing is
    called.
    """
    arms: dict[str, tuple[dict, Path]] = {}
    for run_dir in run_dirs:
        arm = run.read_config(run_dir)["arm"] or {}
        if arm.get("kind") not in ("probe", "replay"):
            raise ValueError(f"{run_dir.name} is not a run folder of a probe or replay arm")
        arms.setdefault(arm["name"], (arm, run_dir.parent))
    tables: dict[str, pd.DataFrame] = {}
    probed: dict[str, pd.DataFrame] = {}
    replayed: dict[str, pd.DataFrame] = {}
    horizon_replayed: dict[str, pd.DataFrame] = {}
    for name, (arm, runs_dir) in arms.items():
        if arm["kind"] == "probe":
            table = arm_table(name, runs_dir, "probes.csv", ["state", "condition", "ask", "tile"])
            states = arm_table(name, runs_dir, "probe_states.csv", ["state", "condition", "click"])
            best, curve = fit_length_scale(table, states, run.TASKS[arm["task"]])
            tables[f"{name}_gradient.csv"] = gradient(table)
            tables[f"{name}_errors.csv"] = errors(table)
            tables[f"{name}_ranges.csv"] = ranges(table)
            tables[f"{name}_length_scale.csv"] = curve.assign(best=best)
            if arm.get("mode") == "horizon":
                tables[f"{name}_horizon_beliefs.csv"] = horizon_belief_shift(table)
            probed[name] = table
        else:
            table = arm_table(name, runs_dir, "replays.csv", ["state", "condition", "ask"])
            tables[f"{name}_choice_distribution.csv"] = choice_distribution(table)
            tables[f"{name}_ceiling.csv"] = replay_ceiling(table)
            if arm["states"] == "human" and arm["mode"] == "repeat":
                # The person's next click is compared only with replies to the board as the
                # person had it. A transplant changes a payoff and horizon conditions state a
                # round length (one click left, or many) that the person may not have had, so
                # neither asks what the person was asked; no next-click table is written.
                clicks = human_next_click(table, arm_units(name, runs_dir, "replays.csv"))
                tables[f"{name}_next_click.csv"] = clicks
                tables[f"{name}_next_click_summary.csv"] = next_click_summary(clicks)
            if arm["mode"] == "transplant":
                states = arm_table(name, runs_dir, "replay_states.csv", ["state", "click"])
                effects = transplant_effects(table, states)
                tables[f"{name}_transplant.csv"] = effects
                tables[f"{name}_transplant_summary.csv"] = summarise_transplants(effects)
            elif arm["mode"] == "horizon":
                tables[f"{name}_horizon.csv"] = horizon_effect(table)
                horizon_replayed[name] = table
            else:
                replayed[name] = table

    for probe_arm in probed:
        for replay_arm in replayed:
            if not same_boards(arms[probe_arm][0], arms[replay_arm][0]):
                continue
            rule = belief_rule(probed[probe_arm], replayed[replay_arm])
            if rule.empty:
                raise ValueError(f"arms {probe_arm} and {replay_arm} asked under the same conditions but share "
                                 f"no state with both elicited beliefs and replayed choices")
            tables[f"{probe_arm}_{replay_arm}_belief_rule.csv"] = rule
    for probe_arm in probed:
        for replay_arm in horizon_replayed:
            if not same_boards_horizon(arms[probe_arm][0], arms[replay_arm][0]):
                continue
            check_same_records(arm_units(probe_arm, arms[probe_arm][1], "probes.csv"),
                               arm_units(replay_arm, arms[replay_arm][1], "replays.csv"))
            for condition in HORIZON_CONDITIONS:
                tables[f"{probe_arm}_{replay_arm}_belief_rule_{condition}.csv"] = horizon_belief_rule(
                    probed[probe_arm], horizon_replayed[replay_arm], condition)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        run.write_atomic(out / name, table.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    return tables


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Analysis tables of finished probe and replay runs.")
    parser.add_argument("--runs", nargs="+", required=True, help="run folders of probe and replay arms")
    parser.add_argument("--out", required=True, help="folder for the tables, e.g. results/<name>")
    args = parser.parse_args(argv)
    for name, table in analyse([Path(folder) for folder in args.runs], Path(args.out)).items():
        print(f"{name}: {len(table)} rows")


# --------------------------------------------------------------------------------------
# Horizon conditions: the same clicks with few or many clicks left
# --------------------------------------------------------------------------------------


def _interval(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    """95% bootstrap interval of the mean of `values` (resampling the values)."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = values[rng.integers(len(values), size=(n_boot, len(values)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def horizon_effect(replays: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Does the model open more new tiles when more clicks are left? From a replay table of
    `mode = "horizon"`.

    Per state and condition: the share of valid replies that name a tile not yet revealed.
    Per cell (class, goal, source of the states): the mean share in `short` and in `long`
    over states, their difference `long_minus_short` with a 95% bootstrap interval over
    states, and the counts. The state is the unit; a state without a valid reply in one of
    the conditions is left out and counted under `states_dropped` (a cell in which that
    leaves no state still has its row, with empty results). `clicks_left_short` and
    `clicks_left_long` are means over the states of the cell; they are whole numbers when
    the arm fixes `cut`.
    """
    asked = replays[replays["condition"].isin(HORIZON_CONDITIONS)]
    rows = []
    nan = float("nan")
    for (env_class, goal, source), cell in asked.groupby(["env_class", "goal", "source"], sort=True):
        valid = cell[cell["valid"].astype(bool)]
        share = valid.assign(new=valid["is_new"].astype(float)).pivot_table(
            index="state", columns="condition", values="new", aggfunc="mean").reindex(columns=list(HORIZON_CONDITIONS))
        both = share.dropna()
        left = cell.drop_duplicates(["state", "condition"]).groupby("condition")["clicks_left"].mean()
        difference = (both["long"] - both["short"]).to_numpy()
        low, high = _interval(difference, n_boot, seed) if len(both) else (nan, nan)
        rows.append({"env_class": env_class, "goal": goal, "source": source, "states": len(both),
                     "states_dropped": int(cell["state"].nunique() - len(both)),
                     "clicks_left_short": float(left.get("short", nan)), "clicks_left_long": float(left.get("long", nan)),
                     "new_tile_short": float(both["short"].mean()) if len(both) else nan,
                     "new_tile_long": float(both["long"].mean()) if len(both) else nan,
                     "long_minus_short": float(difference.mean()) if len(both) else nan, "low": low, "high": high})
    return pd.DataFrame(rows, columns=["env_class", "goal", "source", "states", "states_dropped", "clicks_left_short",
                                       "clicks_left_long", "new_tile_short", "new_tile_long", "long_minus_short",
                                       "low", "high"])


def horizon_belief_shift(probes: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Do the stated estimates move with the clicks that are left? From a probe table of
    `mode = "horizon"`.

    Per state and unrevealed tile the estimate is averaged over asks in each condition; the
    state's shift is the mean over its tiles of `long` minus `short` (in shown points), and
    likewise for the width of the stated range. Per cell: the mean shift over states with a
    95% bootstrap interval over states.
    """
    judged_tiles = probes[~probes["is_attention_check"].astype(bool) & probes["estimate"].notna()
                          & probes["condition"].isin(HORIZON_CONDITIONS)]
    judged_tiles = judged_tiles.assign(width=judged_tiles["high"] - judged_tiles["low"])
    rows = []
    for (env_class, goal, source), cell in judged_tiles.groupby(["env_class", "goal", "source"], sort=True):
        record = {"env_class": env_class, "goal": goal, "source": source}
        for value in ("estimate", "width"):
            table = cell.pivot_table(index=["state", "tile"], columns="condition", values=value, aggfunc="mean")
            if not set(HORIZON_CONDITIONS) <= set(table.columns):
                break
            table = table.dropna(subset=list(HORIZON_CONDITIONS))
            shift = (table["long"] - table["short"]).groupby("state").mean().to_numpy()
            low, high = _interval(shift, n_boot, seed)
            record.update({"states": len(shift), f"{value}_long_minus_short": float(shift.mean()) if len(shift) else
                           float("nan"), f"{value}_low": low, f"{value}_high": high})
        else:
            rows.append(record)
    return pd.DataFrame(rows, columns=["env_class", "goal", "source", "states", "estimate_long_minus_short",
                                       "estimate_low", "estimate_high", "width_long_minus_short", "width_low",
                                       "width_high"])


# --------------------------------------------------------------------------------------
# People's boards: does the model pick what the person picked next?
# --------------------------------------------------------------------------------------

MOVE_KINDS = ("revealed", "next-to-last", "elsewhere")
"""Kinds of next click on a board: a tile already revealed (a repeat), an unrevealed tile next
to the tile clicked last (grid distance 1), and any other unrevealed tile."""
NEXT_CLICK_COLUMNS = ["state", "env_class", "goal", "participant", "round", "n_revealed", "person_tile",
                      "person_kind", "asks", "invalid", "model_hit", *[f"model_{k}" for k in MOVE_KINDS],
                      "human_model_hit", *[f"human_model_{k}" for k in MOVE_KINDS]]


def move_kind(tile: int, revealed: Sequence[int], last: int, shape: Sequence[int]) -> str:
    """The kind of a click on a board (`MOVE_KINDS`)."""
    if int(tile) in {int(t) for t in revealed}:
        return "revealed"
    return "next-to-last" if int(distances(tuple(shape))[int(tile), int(last)]) == 1 else "elsewhere"


def human_next_click(replays: pd.DataFrame, units: Sequence[Mapping]) -> pd.DataFrame:
    """One row per human state of a replay arm (`states = "human"`): what the person clicked
    next, how often the model named that tile, and what the human model expected.

    `units` are the units of the run (`config.json`); every state is a person's round cut
    after some clicks, shown with the payoffs the person saw. The person's next click is read
    from the human data. The model's replies to the state's `base` condition are counted
    (invalid replies are left out and counted under `invalid`): `model_hit` is the share that
    names the person's tile, `model_<kind>` the shares by kind of move. The human model is
    the localized GP-UCB at the person's own published parameters, from the fold that left
    this round out (so the round it is asked about was not used to fit it): `human_model_hit`
    is the probability it gives the person's tile, `human_model_<kind>` the probability of
    each kind of move. Both are measures of the same thing, the chance of naming the tile
    the person chose.
    """
    from . import cogmodels
    from .human import load_wu2018, published_fits

    trials = load_wu2018().set_index(["participant", "round", "click"]).sort_index()
    fits = published_fits()
    fits = fits[fits["model"] == "GP*-ucb"].set_index(["participant", "round"])
    asked = replays[replays["condition"] == "base"]
    rows = []
    for unit in units:
        if unit.get("source") != "human" or unit.get("condition", "base") != "base":
            continue
        k, r, clicks = int(unit["participant"]), int(unit["round"]), [int(t) for t in unit["tiles"]]
        start = int(trials.loc[(k, r, 0), "tile"])
        revealed = [start, *clicks]
        z = [int(v) for v in unit["observed"]]
        shape = tuple(int(n) for n in str(trials.loc[(k, r, 0), "shape"]).split("x"))
        person = int(trials.loc[(k, r, len(clicks) + 1), "tile"])
        last = revealed[-1]
        replies = asked[asked["state"] == unit["state"]]
        valid = replies[replies["valid"].astype(bool)]
        tiles = valid["tile"].astype(int).tolist()
        kinds = [move_kind(t, revealed, last, shape) for t in tiles]
        params = {name: float(fits.loc[(k, r), name]) for name in ("lambda", "beta", "tau")}
        p = cogmodels.next_choice_probabilities("GP*-ucb", params, shape, revealed, z)
        by_kind = {kind: 0.0 for kind in MOVE_KINDS}
        for tile in range(len(p)):
            by_kind[move_kind(tile, revealed, last, shape)] += float(p[tile])
        n = len(tiles)
        rows.append({
            "state": unit["state"], "env_class": unit["env_class"], "goal": unit["goal"], "participant": k,
            "round": r, "n_revealed": len(revealed), "person_tile": person,
            "person_kind": move_kind(person, revealed, last, shape), "asks": n,
            "invalid": int(len(replies) - n),
            "model_hit": float(np.mean([t == person for t in tiles])) if n else float("nan"),
            **{f"model_{kind}": (kinds.count(kind) / n if n else float("nan")) for kind in MOVE_KINDS},
            "human_model_hit": float(p[person]),
            **{f"human_model_{kind}": by_kind[kind] for kind in MOVE_KINDS},
        })
    return pd.DataFrame(rows, columns=NEXT_CLICK_COLUMNS)


NEXT_CLICK_SUMMARY_COLUMNS = ["env_class", "goal", "states", "people", "model_hit", "human_model_hit",
                              "model_minus_human_model", "low", "high",
                              *[f"{who}_{kind}" for kind in MOVE_KINDS for who in ("person", "model", "human_model")]]


def next_click_summary(table: pd.DataFrame, n_boot: int = 10000, seed: int = 0) -> pd.DataFrame:
    """Per cell (class and goal) and over all cells: the mean of `model_hit` and of
    `human_model_hit` over states, their difference with a 95% bootstrap interval that
    resamples people (a person's states stay together), and the shares of each kind of move:
    the person's, the model's and the human model's. States without a valid reply are left
    out."""
    usable = table[table["asks"] > 0]
    groups = [((env_class, goal), cell) for (env_class, goal), cell in usable.groupby(["env_class", "goal"], sort=True)]
    groups.append((("all", "all"), usable))
    rng = np.random.default_rng(seed)
    rows = []
    for (env_class, goal), cell in groups:
        if cell.empty:
            continue
        per_person = cell.assign(d=cell["model_hit"] - cell["human_model_hit"]).groupby("participant")["d"]
        sums, counts = per_person.sum().to_numpy(), per_person.count().to_numpy()
        picks = rng.integers(len(sums), size=(n_boot, len(sums)))
        boots = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
        low, high = np.percentile(boots, [2.5, 97.5]) if len(sums) > 1 else (float("nan"), float("nan"))
        row = {"env_class": env_class, "goal": goal, "states": len(cell), "people": int(cell["participant"].nunique()),
               "model_hit": float(cell["model_hit"].mean()), "human_model_hit": float(cell["human_model_hit"].mean()),
               "model_minus_human_model": float(cell["model_hit"].mean() - cell["human_model_hit"].mean()),
               "low": float(low), "high": float(high)}
        for kind in MOVE_KINDS:
            row[f"person_{kind}"] = float((cell["person_kind"] == kind).mean())
            row[f"model_{kind}"] = float(cell[f"model_{kind}"].mean())
            row[f"human_model_{kind}"] = float(cell[f"human_model_{kind}"].mean())
        rows.append(row)
    return pd.DataFrame(rows, columns=NEXT_CLICK_SUMMARY_COLUMNS)


if __name__ == "__main__":
    main()
