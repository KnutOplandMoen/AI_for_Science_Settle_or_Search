"""The task: presets, seeding, the rounds of a participant and the state of a round in play.

The task is the spatially correlated bandit of Wu et al. (2018). A participant plays a number
of rounds. Each round has its own grid of tiles with hidden payoffs (a landscape from
`envs.py`), one tile revealed for free, and a fixed number of clicks (the horizon). A click
reveals a noisy payoff of the chosen tile; tiles may be clicked again.

Vocabulary
    landscape   array of shape `spec.shape` with values in [0, 1], the noise-free payoffs
    env_class   kind of landscape, named by smoothness ("rough", "smooth") or, in the
                single-peak tasks, by the width of the peak ("peak", "narrow"); a participant
                meets one class only
    pool        the fixed set of landscapes of a class that participants draw their rounds from
    tile        a flat index into the grid (`numpy.ravel_multi_index` order); `coords` and
                `tile_of` are the only conversions to and from grid coordinates
    z_true      noise-free payoff on the hidden scale: `reward_max * landscape[tile]`
    z           the recorded payoff, which models are fitted to: `round(z_true + N(0, 1))`
    shown       what the participant sees: `max(round(z / reward_max * scale + 5), 0)`, with
                `scale` drawn once per round, so the best value differs between rounds
    structure   "structured" (landscapes as drawn) or "shuffled" (the same values in a random
                arrangement, a control without spatial structure)

Rounding is half-up, as JavaScript's `Math.round` in the original experiment.
"""
from __future__ import annotations

import math
import operator
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .envs import GENERATORS, shuffle_landscape

BASE_SEED = 20261125
SHOWN_OFFSET = 5  # added to every value shown to the participant
NOISE_SD = 1.0  # standard deviation of the payoff noise on the hidden scale
STRUCTURES = ("structured", "shuffled")


# --------------------------------------------------------------------------------------
# Task specification and presets
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TaskSpec:
    """What defines a task. Two specs are the same task only if they are the same object."""

    name: str
    shape: tuple[int, ...]  # tiles per axis; any number of axes
    classes: Mapping[str, float]  # class name -> length-scale of its landscapes (peak width for "peak")
    rounds: int
    horizons: tuple[int, ...]  # clicks per round, cycled over rounds
    reward_max: int  # hidden payoffs run from 0 to reward_max
    scale_range: tuple[int, int]  # per-round integer scale of the shown values, inclusive
    pool_size: int  # landscapes per class
    n_examples: int  # fully revealed example grids shown with the instructions
    goals: tuple[str, ...]
    generator: str = "gp"  # how landscapes are drawn: a name of `envs.GENERATORS`

    def __post_init__(self) -> None:
        if self.pool_size < self.rounds + self.n_examples:
            raise ValueError("the pool must hold a landscape for every round and example")
        if self.generator not in GENERATORS:
            raise ValueError(f"unknown landscape generator {self.generator!r}; available: {', '.join(GENERATORS)}")

    @property
    def n_tiles(self) -> int:
        return math.prod(self.shape)


def grid_task(
    shape: Sequence[int],
    horizons: Sequence[int] = (20, 40),
    pool_size: int = 20,
    name: str | None = None,
    classes: Mapping[str, float] | None = None,
    n_examples: int = 4,
    generator: str = "gp",
) -> TaskSpec:
    """The task of Wu et al. (2018) on a grid of another shape or dimension.

    Everything but the arguments is as in the original: 8 rounds, payoffs 0..100, scales
    60..80, and by default 4 example grids and the rough (length-scale 1) and smooth
    (length-scale 2) classes of Gaussian-process landscapes. The default name is derived from
    the shape, e.g. `grid-6x6x6`. `generator="peak"` gives single-peak landscapes; the value
    of a class is then the width of the peak in tiles.
    """
    shape = tuple(int(n) for n in shape)
    return TaskSpec(
        name=name or "grid-" + "x".join(map(str, shape)),
        shape=shape,
        classes=dict(classes or {"rough": 1.0, "smooth": 2.0}),
        rounds=8,
        horizons=tuple(int(h) for h in horizons),
        reward_max=100,
        scale_range=(60, 80),
        pool_size=pool_size,
        n_examples=int(n_examples),
        goals=("accumulation", "maximization"),
        generator=generator,
    )


WU2018 = grid_task((11, 11), name="wu2018")

WU2018_NEW = grid_task((11, 11), name="wu2018-new", n_examples=0)
"""The study's task on newly drawn landscapes and without example grids. When the model plays
the recorded rounds of human participants it sees no example grids (which ones a person saw
was not recorded); this preset differs from those rounds in the landscapes only, which is
what a check for landscapes remembered from training needs. Its landscapes are drawn like
the study's (same length-scales, grid and pool size) from streams of its own name."""

PEAK_CLASSES = {"peak": 3.0, "narrow": 1.5}
"""Classes of the single-peak tasks: the width of the peak in tiles. A participant of these
tasks sees no example grids, because a fully revealed example would show the peak."""
PEAK = grid_task((11, 11), name="peak", classes=PEAK_CLASSES, n_examples=0, generator="peak")
PEAK_20 = grid_task((20, 20), name="peak-20x20", classes=PEAK_CLASSES, n_examples=0, generator="peak")

TASKS: dict[str, TaskSpec] = {spec.name: spec for spec in (WU2018, WU2018_NEW, PEAK, PEAK_20)}


# --------------------------------------------------------------------------------------
# Rounding and tile coordinates
# --------------------------------------------------------------------------------------


def js_round(value: float) -> int:
    """JavaScript's `Math.round`: to the nearest integer, halves towards plus infinity.

    So 2.5 -> 3, -2.5 -> -2 and -0.5 -> 0. Python's `round` sends halves to the even
    neighbour instead.
    """
    below = math.floor(value)
    return below + 1 if value - below >= 0.5 else below


def coords(tile: int, shape: Sequence[int]) -> tuple[int, ...]:
    """Grid coordinates (0-based, one per axis) of a flat tile index."""
    return tuple(int(c) for c in np.unravel_index(int(tile), tuple(shape)))


def tile_of(coords: Sequence[int], shape: Sequence[int]) -> int:
    """Flat tile index of 0-based grid coordinates; `ValueError` outside the grid."""
    if len(coords) != len(shape):
        raise ValueError(f"{len(coords)} coordinates for a grid with {len(shape)} axes")
    return int(np.ravel_multi_index(tuple(int(c) for c in coords), tuple(shape)))


# --------------------------------------------------------------------------------------
# Seeding. Every random quantity has its own stream, addressed by a key, so adding
# participants, rounds, tasks or conditions never changes a value that already exists.
# --------------------------------------------------------------------------------------


def stream(spec: TaskSpec, *keys: int | str) -> np.random.Generator:
    """Random generator addressed by the task (name and shape) and a tuple of keys.

    Keys are non-negative integers or strings. Strings enter through CRC-32, which is the
    same in every process and on every machine (Python's `hash` is not). The seed is the base
    seed, the CRC-32 of the task name, the tiles per axis and then the keys, one word each.
    The key tuples in use:

        (class, "pool", i)                          landscape `i` of the class
        (class, "shuffle", i)                       its arrangement in the shuffled condition
        (class, k, "order")                         participant `k`: which landscapes, in which order
        (class, k, "scale" | "start" | "noise", r)  participant `k`, round `r`
        (class, k, "example-scale")                 scales of the participant's example grids
        (*noise_key, "noise", r)                    payoff noise of given rounds (`plan_from_rounds`)
        (class, k, "agent", agent name, r)          an agent's own random numbers (`pipeline.agents`)
        (class, k, "memory", horizon)               the order of borrowed rounds in a memory arm

    Landscapes belong to the class, not to a participant. The agent, the goal, the prompt and
    the structure condition are in no key of a round, so all of them meet identical rounds.
    """
    words = [BASE_SEED, zlib.crc32(spec.name.encode()), *spec.shape]
    words += [zlib.crc32(key.encode()) if isinstance(key, str) else int(key) for key in keys]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))


@lru_cache(maxsize=None)
def pool(spec: TaskSpec, env_class: str, structure: str = "structured") -> np.ndarray:
    """All landscapes of one class, stacked: shape `(pool_size, *spec.shape)`, read-only.

    Landscape `i` comes from a stream keyed by `i`, so it does not depend on the pool size.
    In the shuffled condition each landscape is permuted with a stream keyed by its id: the
    same landscape is shuffled the same way wherever it appears.
    """
    if structure not in STRUCTURES:
        raise ValueError(f"structure must be one of {STRUCTURES}, not {structure!r}")
    if structure == "shuffled":
        landscapes = [
            shuffle_landscape(f, stream(spec, env_class, "shuffle", i))
            for i, f in enumerate(pool(spec, env_class))
        ]
    else:
        parameter = spec.classes[env_class]
        sample = GENERATORS[spec.generator]
        landscapes = [
            sample(spec.shape, parameter, stream(spec, env_class, "pool", i))
            for i in range(spec.pool_size)
        ]
    stacked = np.stack(landscapes)
    stacked.setflags(write=False)
    return stacked


# --------------------------------------------------------------------------------------
# The plan of a participant: everything that is fixed before the first click
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundPlan:
    """One round before it is played."""

    index: int  # 0-based round number
    horizon: int  # number of clicks
    env_id: int  # id of the landscape (its position in the pool)
    landscape: np.ndarray
    scale: int
    start: int  # tile revealed for free
    start_noise: float  # payoff noise of the start tile
    noise: np.ndarray  # payoff noise of each click, length `horizon`


@dataclass(frozen=True)
class Example:
    """A fully revealed grid shown with the instructions, without noise and with its own scale."""

    env_id: int
    landscape: np.ndarray
    scale: int

    @property
    def points(self) -> np.ndarray:
        """The integer value shown on every tile: `round(landscape * scale) + 5`."""
        return np.floor(self.landscape * self.scale + 0.5).astype(int) + SHOWN_OFFSET


@dataclass(frozen=True)
class ParticipantPlan:
    """The rounds and example grids of one participant."""

    spec: TaskSpec
    env_class: str
    participant: int
    structure: str
    rounds: tuple[RoundPlan, ...]
    examples: tuple[Example, ...]
    # Set only when the rounds are the ones a human participant of the original study played
    # (`pipeline.human.human_plan`): that participant's number there. Round `r` of the plan is
    # then that participant's round `r`. None for every plan generated from the seeds.
    human_participant: int | None = None


def make_participant(
    spec: TaskSpec, env_class: str, k: int, structure: str = "structured"
) -> ParticipantPlan:
    """The plan of participant `k` of one class.

    The participant plays `spec.rounds` landscapes drawn from the pool without repeats; the
    example grids are further pool members, so no example is played. Horizons cycle over the
    rounds and the cycle starts one step later for each next participant (with two horizons:
    even `k` starts with the first, odd `k` with the second).

    Landscape ids, scales, start tiles and noise depend only on the task, the class and `k`.
    `structure` changes one thing: which arrangement of each landscape's values is used.
    """
    landscapes = pool(spec, env_class, structure)
    low, high = spec.scale_range
    order = [int(i) for i in stream(spec, env_class, k, "order").permutation(spec.pool_size)]
    rounds = []
    for r, env_id in enumerate(order[: spec.rounds]):
        horizon = spec.horizons[(r + k) % len(spec.horizons)]
        # Noise is drawn for the longest horizon, so it does not depend on the horizon.
        noise = NOISE_SD * stream(spec, env_class, k, "noise", r).standard_normal(1 + max(spec.horizons))
        rounds.append(
            RoundPlan(
                index=r,
                horizon=horizon,
                env_id=env_id,
                landscape=landscapes[env_id],
                scale=int(stream(spec, env_class, k, "scale", r).integers(low, high + 1)),
                start=int(stream(spec, env_class, k, "start", r).integers(spec.n_tiles)),
                start_noise=float(noise[0]),
                noise=noise[1 : 1 + horizon],
            )
        )
    scales = stream(spec, env_class, k, "example-scale").integers(low, high + 1, spec.n_examples)
    examples = tuple(
        Example(env_id, landscapes[env_id], int(scale))
        for env_id, scale in zip(order[spec.rounds : spec.rounds + spec.n_examples], scales)
    )
    return ParticipantPlan(spec, env_class, k, structure, tuple(rounds), examples)


@dataclass(frozen=True)
class GivenRound:
    """A round specified from outside, e.g. as a human participant met it."""

    env_id: int
    landscape: np.ndarray
    scale: int
    start: int
    horizon: int


def plan_from_rounds(
    spec: TaskSpec,
    env_class: str,
    participant: int,
    rounds: Sequence[GivenRound],
    noise_key: Sequence[int | str],
    examples: Sequence[Example] = (),
    human_participant: int | None = None,
) -> ParticipantPlan:
    """A plan made of explicitly given rounds, in the given order.

    Lets an agent play exactly the rounds someone else played: their landscapes, scales,
    start tiles and horizons. Only the payoff noise is new; round `r` takes it from
    `stream(spec, *noise_key, "noise", r)`, so the caller's key decides which plans share
    their noise. `human_participant` marks the plan as the recorded rounds of that human
    participant (see `ParticipantPlan`).
    """
    plans = []
    for r, given in enumerate(rounds):
        landscape = np.asarray(given.landscape, dtype=float)
        if landscape.shape != spec.shape:
            raise ValueError(f"round {r}: landscape of shape {landscape.shape}, task has {spec.shape}")
        if not 0 <= given.start < spec.n_tiles:
            raise ValueError(f"round {r}: start tile {given.start} is outside the grid")
        noise = NOISE_SD * stream(spec, *noise_key, "noise", r).standard_normal(1 + given.horizon)
        plans.append(
            RoundPlan(
                index=r,
                horizon=int(given.horizon),
                env_id=int(given.env_id),
                landscape=landscape,
                scale=int(given.scale),
                start=int(given.start),
                start_noise=float(noise[0]),
                noise=noise[1:],
            )
        )
    return ParticipantPlan(spec, env_class, participant, "structured", tuple(plans), tuple(examples),
                           human_participant)


# --------------------------------------------------------------------------------------
# A round in play
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """One revealed payoff."""

    tile: int
    z_true: float  # noise-free payoff on the hidden scale
    z: int  # recorded payoff: rounded, with noise
    shown: int  # the number the participant sees


@dataclass
class Round:
    """The state of a round. `history[0]` is the free start tile; each click appends one entry."""

    spec: TaskSpec
    plan: RoundPlan
    history: list[Observation] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self._reveal(self.plan.start, self.plan.start_noise)

    def _reveal(self, tile: int, noise: float) -> Observation:
        z_true = self.spec.reward_max * float(self.plan.landscape.flat[tile])
        z = js_round(z_true + noise)
        shown = max(js_round(z / self.spec.reward_max * self.plan.scale + SHOWN_OFFSET), 0)
        observation = Observation(tile, z_true, z, shown)
        self.history.append(observation)
        return observation

    @property
    def clicks_left(self) -> int:
        return self.plan.horizon - (len(self.history) - 1)

    @property
    def done(self) -> bool:
        return self.clicks_left == 0

    def choose(self, tile: int) -> Observation:
        """Click a tile (a flat index; repeats are allowed) and return what it reveals.

        `tile` must be an integer (Python or numpy): a float, a string or a boolean raises
        `TypeError` instead of being converted, so a wrong value never becomes a click.
        """
        if self.done:
            raise RuntimeError("the round is over")
        if isinstance(tile, (bool, np.bool_)):
            raise TypeError("a tile is an integer index, not a boolean")
        tile = operator.index(tile)
        if not 0 <= tile < self.spec.n_tiles:
            raise ValueError(f"tile {tile} is outside the grid {self.spec.shape}")
        return self._reveal(tile, float(self.plan.noise[len(self.history) - 1]))
