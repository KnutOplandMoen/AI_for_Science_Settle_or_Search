"""Paths, player names and the matched trial table shared by the analysis steps."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import generate_binary_structure, maximum_filter

from pipeline import human, run

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
GENERATED = ROOT / "paper" / "generated"
MAIN_RESULTS = GENERATED / "main-results"

MODELS = ("haiku", "luna", "sonnet", "terra")
PLAYERS = ("people", *MODELS)
GOALS = ("accumulation", "maximization")
KEY = ["participant", "round", "click"]
LABELS = {"sonnet": "Sonnet 5.5", "haiku": "Haiku 5.5", "luna": "GPT-6 Luna", "terra": "GPT-6.1 Terra"}
NAMES = {**LABELS, "people": "Humans"}
SHORT = {"people": "Humans", "haiku": "Haiku", "luna": "Luna", "sonnet": "Sonnet", "terra": "Terra"}
ARM_PREFIX = {"accumulation": "paper-", "maximization": "maxgoal-"}


def write_text(path: Path, text: str) -> None:
    """Write a text output with Unix line ends on every platform."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_csv(frame: pd.DataFrame, path: Path, **options) -> None:
    """Write a table without its index, with Unix line ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, lineterminator="\n", **options)


def matched_trials(runs: Path = RUNS, *, goal: str = "accumulation", memory: bool = False) -> pd.DataFrame:
    """The human and LLM trials on the same rounds: the 20 people of a goal whose recorded
    rounds the LLMs replayed, and the four LLM arms of that goal (`paper-<model>` for
    accumulation, `maxgoal-<model>` for maximization, `memory-<model>` with the record of the
    model's own earlier rounds). Pilot and main folders of each arm are read from `runs`
    (`run.load_arm_trials`). Checks that every LLM played the people's landscapes, horizons
    and start tiles."""
    if memory and goal != "accumulation":
        raise ValueError("The memory arms played the accumulation goal")
    prefix = "memory-" if memory else ARM_PREFIX[goal]
    parts = [run.load_arm_trials(prefix + model, Path(runs)).drop(columns="run_id").assign(player=model)
             for model in MODELS]
    llms = pd.concat(parts, ignore_index=True)
    humans = human.load_wu2018()
    humans = humans[humans.participant.isin(llms.participant.unique())].assign(player="people")
    data = pd.concat([humans, llms], ignore_index=True).sort_values(["player", *KEY])
    design = ["env_class", "env_id", "horizon", "goal"]
    reference = humans.sort_values(KEY).set_index(KEY)
    assert reference.index.is_unique and len(reference) == 4960 and reference.goal.eq(goal).all()
    for player in MODELS:
        part = data[data.player == player].set_index(KEY)
        ids = part.index.get_level_values("participant").unique()
        assert len(ids) == (12 if memory and player == "sonnet" else 20)
        matched = reference.loc[reference.index.get_level_values("participant").isin(ids)]
        pd.testing.assert_frame_equal(matched[design], part[design], check_dtype=False)
        pd.testing.assert_series_equal(matched.xs(0, level="click").tile, part.xs(0, level="click").tile)
    return data


def peak_masks(landscape: np.ndarray, diagonal: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Strict local maxima (neighbours inside the grid, diagonals included if `diagonal`) and
    the global maximum of a landscape."""
    footprint = generate_binary_structure(landscape.ndim, landscape.ndim if diagonal else 1)
    footprint[(1,) * landscape.ndim] = False
    neighboring_max = maximum_filter(landscape, footprint=footprint, mode="constant", cval=-np.inf)
    return landscape > neighboring_max, landscape == landscape.max()


def measure_round(frame: pd.DataFrame) -> pd.DataFrame:
    """Per click of one complete round: the share of the grid clicked so far (`coverage`; the
    free start tile counts only once clicked) and the Euclidean and Manhattan distance from
    the previous tile."""
    frame = frame.sort_values("click")
    tiles = frame.tile.to_numpy(int)
    horizon = int(frame.horizon.iloc[0])
    if not np.array_equal(frame.click, np.arange(horizon + 1)):
        raise ValueError("Expected an initial observation and one row per click in a complete round")
    shape = human.parse_shape(frame["shape"].iloc[0])
    coordinates = np.column_stack(np.unravel_index(tiles, shape))
    moves = np.diff(coordinates, axis=0)
    first_clicked = ~pd.Series(tiles[1:]).duplicated().to_numpy()
    result = frame.iloc[1:][["player", "horizon", "participant", "round", "click"]].copy()
    result["coverage"] = np.cumsum(first_clicked) / np.prod(shape)
    result["euclidean"] = np.linalg.norm(moves, axis=1)
    result["manhattan"] = np.abs(moves).sum(axis=1)
    return result


def map_choices(frame: pd.DataFrame, peaks: np.ndarray, global_peaks: np.ndarray):
    """The click of the first active visit to the global maximum (None if never), and every
    first discovery of a tile with a click remaining: (click, tile, next tile, shown reward,
    local maximum, global maximum, kind of next move, Euclidean and Manhattan distance)."""
    frame = frame.sort_values("click")
    tiles = frame.tile.to_numpy(int)
    optimal = global_peaks.ravel()[tiles[1:]]
    first = np.flatnonzero(optimal)
    hit = int(first[0] + 1) if first.size else None
    seen = {tiles[0]}
    events = []
    for click in range(1, len(tiles) - 1):
        tile, target = tiles[click:click + 2]
        if tile in seen:
            continue
        seen.add(tile)
        dy, dx = np.abs(np.subtract(np.unravel_index(tile, peaks.shape),
                                    np.unravel_index(target, peaks.shape)))
        direction = ("Same tile" if dx + dy == 0 else "Edge neighbor" if dx + dy == 1
                     else "Diagonal neighbor" if dx == dy == 1 else "Farther away")
        events.append((click, tile, target, int(frame.shown.iloc[click]),
                       bool(peaks.flat[tile]), bool(global_peaks.flat[tile]),
                       direction, float(np.hypot(dx, dy)), int(dx + dy)))
    return hit, events
