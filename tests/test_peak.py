"""The single-peak tasks and the drawn board."""
import numpy as np
import pandas as pd
import pytest

import fakes
from fakes import ENTRY, FakeAPI
from pipeline import pilot, prompt, run, verify
from pipeline.envs import GENERATORS, neighbour_correlation, sample_peak
from pipeline.task import PEAK, PEAK_20, TASKS, WU2018, Round, grid_task, make_participant, pool


def local_maxima(f: np.ndarray) -> int:
    """Tiles that are higher than every tile next to them (grid distance 1)."""
    count = 0
    for index in np.ndindex(f.shape):
        higher = True
        for axis in range(f.ndim):
            for step in (-1, 1):
                other = list(index)
                other[axis] += step
                if 0 <= other[axis] < f.shape[axis] and f[tuple(other)] >= f[index]:
                    higher = False
        count += higher
    return count


@pytest.mark.parametrize("shape", [(11, 11), (20, 20), (4, 6, 6), (3, 3, 4, 4)])
@pytest.mark.parametrize("width", [1.5, 3.0])
def test_peak_landscape_has_one_maximum_and_falls_with_distance(shape, width):
    rng = np.random.default_rng(5)
    f = sample_peak(shape, width, rng)
    assert f.shape == shape and f.min() == 0.0 and f.max() == 1.0 and (f == 1.0).sum() == 1
    assert local_maxima(f) == 1
    centre = np.array(np.unravel_index(int(f.argmax()), shape))
    distance = np.sqrt(((np.indices(shape) - centre.reshape(-1, *[1] * len(shape))) ** 2).sum(axis=0))
    order = np.argsort(distance.ravel(), kind="stable")
    assert np.all(np.diff(f.ravel()[order]) <= 1e-12)  # further from the centre is never higher


def test_peak_centres_are_spread_over_the_grid_and_reproducible():
    centres = [int(sample_peak((11, 11), 3.0, np.random.default_rng(seed)).argmax()) for seed in range(300)]
    assert len(set(centres)) > 100
    assert np.array_equal(sample_peak((11, 11), 3.0, np.random.default_rng(1)), sample_peak((11, 11), 3.0, np.random.default_rng(1)))


@pytest.mark.parametrize("spec", [PEAK, PEAK_20])
def test_peak_presets(spec):
    assert TASKS[spec.name] is spec and spec.generator == "peak" and set(spec.classes) == {"peak", "narrow"}
    assert spec.n_examples == 0 and spec.horizons == WU2018.horizons and spec.rounds == WU2018.rounds
    for env_class in spec.classes:
        landscapes = pool(spec, env_class)
        assert landscapes.shape == (20, *spec.shape) and all(local_maxima(f) == 1 for f in landscapes[:4])
        shuffled = pool(spec, env_class, "shuffled")
        assert np.array_equal(np.sort(landscapes[0].ravel()), np.sort(shuffled[0].ravel()))
        assert neighbour_correlation(landscapes[0]) > 0.8 > 0.3 > abs(neighbour_correlation(shuffled[0]))
    plan = make_participant(spec, "peak", 100)
    assert plan.examples == () and prompt.examples_text(plan) == ""
    narrow, wide = pool(spec, "narrow"), pool(spec, "peak")
    assert narrow.mean() < wide.mean()  # a narrower peak leaves more of the grid low


def test_wu2018_is_unchanged_and_generators_are_named():
    assert WU2018.generator == "gp" and WU2018.n_examples == 4 and "generator" not in run._task_record(WU2018)
    assert run._task_record(PEAK)["generator"] == "peak" and set(GENERATORS) == {"gp", "peak"}
    with pytest.raises(ValueError, match="unknown landscape generator"):
        grid_task((5, 5), generator="fractal")
    assert grid_task((5, 5), n_examples=0, pool_size=8).n_examples == 0


# ------------------------------------------------------------------------------- prompts


def round_with(spec, clicks, env_class="peak"):
    plan = make_participant(spec, env_class, 3)
    state = Round(spec, plan.rounds[0])
    for tile in clicks:
        state.choose(tile)
    return plan, state


def test_board_shows_the_latest_points_of_every_revealed_tile():
    plan, state = round_with(PEAK, [60, 61, 60, 5])
    text = prompt.render_state(state, "accumulation", "board")
    lines = prompt.board_text(state).splitlines()
    assert lines[0].split() == ["column:", *map(str, range(1, 12))] and len(lines) == 12
    grid = [line.split(":")[1].split() for line in lines[1:]]
    assert all(len(row) == 11 for row in grid)
    latest = {}
    for observation in state.history:
        latest[observation.tile] = observation.shown
    for tile in range(121):
        assert grid[tile // 11][tile % 11] == (str(latest[tile]) if tile in latest else ".")
    assert sum(cell != "." for row in grid for cell in row) == len(latest) == 4  # start, 60 (twice), 61, 5
    assert prompt.board_text(state) in text and prompt.history_text(state) in text
    # without the drawn board the text is the standard one
    plain = prompt.render_state(state, "accumulation", "standard")
    start = text.index("The grid as it looks now.")
    assert text[:start] + text[text.index("Tiles revealed on this grid so far"):] == plain
    assert prompt.load_template("board")[0] == prompt.load_template("standard")[0]


def test_board_columns_line_up_on_a_larger_grid_and_are_refused_beyond_two_dimensions():
    _, state = round_with(PEAK_20, [0, 399])
    lines = prompt.board_text(state).splitlines()
    assert len(lines) == 21 and len({len(line) for line in lines}) == 1
    cube = grid_task((4, 4, 4), horizons=(5,), pool_size=12)
    _, cube_state = round_with(cube, [1], env_class="rough")
    with pytest.raises(ValueError, match="two dimensions"):
        prompt.render_state(cube_state, "accumulation", "board")


def test_new_prompt_versions_have_hashes_of_their_own(monkeypatch):
    hashes = {version: prompt.prompt_hash(version) for version in ("standard", "board")}
    assert len(set(hashes.values())) == 2
    monkeypatch.setitem(prompt.BOARD, "hidden", "?")
    assert prompt.prompt_hash("standard") == hashes["standard"] and prompt.prompt_hash("board") != hashes["board"]


# ------------------------------------------------------------------------------- an arm on the peak task

ARMS = """
[arm.{name}]
kind = "play"
model = "fake"
task = "peak"
prompt = "{prompt}"
reply = "answer-only"
structure = "{structure}"
cells = ["peak/accumulation"]
first_participant = 100
participants = 2
budget = 5.0
pilot_counts = true
workers = 2
"""


@pytest.mark.parametrize("version, structure", [("standard", "structured"), ("board", "structured"),
                                                ("standard", "shuffled")])
def test_peak_arm_end_to_end(tmp_path, version, structure):
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, ARMS.format(name="peak", prompt=version, structure=structure))
    api = FakeAPI(PEAK.shape)
    pilot_dir, record = pilot.run_pilot("peak", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir,
                                        plan_dir=plan_dir)
    assert record["ok"], record["checks"]
    run_dir = run.run_arm("peak", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    trials = pd.read_csv(run_dir / "trials.csv")
    assert set(trials["participant"]) == {101} and len(trials) == 4 * 21 + 4 * 41 and trials["valid"].all()
    config = run.read_config(run_dir)
    assert config["task"]["generator"] == "peak" and config["prompt"]["version"] == version
    stored = np.load(run_dir / "landscapes.npz")["peak"]
    assert np.array_equal(stored, pool(PEAK, "peak", structure))
    for folder in (pilot_dir, run_dir):
        assert verify.verify(folder).ok


def test_new_grids_preset_differs_from_the_human_rounds_in_the_landscapes_only():
    """`wu2018-new`: the study's task on newly drawn landscapes, no example grids, like the
    recorded human rounds as the model meets them."""
    from pipeline.human import human_plan, load_environments
    from pipeline.task import WU2018_NEW

    assert TASKS["wu2018-new"] is WU2018_NEW and WU2018_NEW.n_examples == 0
    for field in ("shape", "classes", "rounds", "horizons", "reward_max", "scale_range", "pool_size", "goals", "generator"):
        assert getattr(WU2018_NEW, field) == getattr(WU2018, field)
    person = human_plan(1)
    new = make_participant(WU2018_NEW, person.env_class, 0)
    goal = "accumulation"
    plain = prompt.render_prefix(person, goal)
    assert prompt.render_prefix(new, goal) == plain and "Example 1" not in plain
    published = load_environments()["rough"]
    for landscape in pool(WU2018_NEW, "rough"):
        assert not any(np.allclose(landscape, old) for old in published)
    from pipeline import agents

    for spec in (WU2018_NEW,):
        llm_rows = run.play_participant(make_participant(spec, "smooth", 2), goal, agents.RandomAgent())
        model_rows = run.play_participant(make_participant(spec, "smooth", 2), goal, agents.make_agent("human-model"))
        first = lambda rows: [(r["round"], r["tile"], r["env_id"], r["scale"], r["horizon"]) for r in rows if r["click"] == 0]
        assert first(llm_rows) == first(model_rows)  # the human model meets the same rounds
