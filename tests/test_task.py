"""The task: presets, seeding, participant plans, the reward pipeline and pinned values.

`python tests/test_task.py` rewrites the pinned values (`tests/golden_core.json`). That is
right only while no run has been made with the landscapes and rounds they pin.
"""
import dataclasses
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.envs import neighbour_correlation
from pipeline.task import (
    BASE_SEED,
    TASKS,
    WU2018,
    Example,
    GivenRound,
    Round,
    RoundPlan,
    coords,
    grid_task,
    js_round,
    make_participant,
    plan_from_rounds,
    pool,
    stream,
    tile_of,
)

GOLDEN_PATH = Path(__file__).parent / "golden_core.json"
GOLDEN = json.loads(GOLDEN_PATH.read_text())
LANDSCAPE_TOLERANCE = 1e-9  # largest accepted change of any tile of a pinned landscape
CUBE = grid_task((6, 6, 6))
TESSERACT = grid_task((5, 5, 5, 5), horizons=(10,), pool_size=12)


def same_round(a: RoundPlan, b: RoundPlan) -> bool:
    """Equal in everything but the landscape array."""
    return (
        (a.index, a.horizon, a.env_id, a.scale, a.start, a.start_noise)
        == (b.index, b.horizon, b.env_id, b.scale, b.start, b.start_noise)
        and np.array_equal(a.noise, b.noise)
    )


# ----------------------------------------------------------------------------- presets


def test_wu2018_preset():
    assert TASKS["wu2018"] is WU2018
    assert WU2018.shape == (11, 11)
    assert WU2018.n_tiles == 121
    assert dict(WU2018.classes) == {"rough": 1.0, "smooth": 2.0}
    assert WU2018.rounds == 8
    assert WU2018.horizons == (20, 40)
    assert WU2018.reward_max == 100
    assert WU2018.scale_range == (60, 80)
    assert WU2018.pool_size == 20
    assert WU2018.n_examples == 4
    assert WU2018.goals == ("accumulation", "maximization")
    assert BASE_SEED == 20261125


def test_spec_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        WU2018.rounds = 9


def test_grid_task_other_shapes():
    assert CUBE.name == "grid-6x6x6"
    assert CUBE.shape == (6, 6, 6)
    assert CUBE.n_tiles == 216
    assert TESSERACT.horizons == (10,)
    assert TESSERACT.pool_size == 12
    assert (CUBE.rounds, CUBE.reward_max, CUBE.scale_range) == (WU2018.rounds, WU2018.reward_max, WU2018.scale_range)
    with pytest.raises(ValueError):
        grid_task((4, 4), pool_size=11)


# ----------------------------------------------------------------------------- helpers


@pytest.mark.parametrize(
    "value, expected",
    [(2.5, 3), (3.5, 4), (2.4999, 2), (0.5, 1), (-0.5, 0), (-1.5, -1), (-2.5, -2), (-2.51, -3),
     (-0.4, 0), (7.0, 7), (-7.0, -7), (0.49999999999999994, 0)],
)
def test_js_round(value, expected):
    result = js_round(value)
    assert result == expected
    assert isinstance(result, int)


@pytest.mark.parametrize("shape", [(7,), (11, 11), (6, 6, 6), (5, 5, 5, 5)])
def test_coords_and_tile_of_are_inverse(shape):
    n = int(np.prod(shape))
    for tile in range(n):
        c = coords(tile, shape)
        assert len(c) == len(shape)
        assert tile_of(c, shape) == tile
    assert coords(0, shape) == (0,) * len(shape)
    assert coords(n - 1, shape) == tuple(s - 1 for s in shape)


def test_tile_order_and_range():
    assert coords(13, (11, 11)) == (1, 2)
    assert tile_of((1, 2, 3), (6, 6, 6)) == 51
    with pytest.raises(ValueError):
        tile_of((11, 0), (11, 11))
    with pytest.raises(ValueError):
        tile_of((-1, 0), (11, 11))
    with pytest.raises(ValueError):
        tile_of((1, 2, 3), (11, 11))
    with pytest.raises(ValueError):
        coords(121, (11, 11))


# ----------------------------------------------------------------------------- seeding


def test_stream_is_reproducible_and_key_dependent():
    def draw(*keys, spec=WU2018):
        return stream(spec, *keys).random()

    base = draw("rough", 0, "scale", 0)
    assert base == draw("rough", 0, "scale", 0)
    others = [
        draw("smooth", 0, "scale", 0),
        draw("rough", 1, "scale", 0),
        draw("rough", 0, "start", 0),
        draw("rough", 0, "scale", 1),
        draw("rough", 0, "scale", 0, spec=grid_task((11, 11))),
        draw("rough", 0, "scale", 0, spec=grid_task((11, 12), name="wu2018")),
    ]
    assert len({base, *others}) == 7


def test_stream_seed_layout():
    """The seed of a stream: base seed, CRC-32 of the task name, tiles per axis, then one word
    per key (an integer as itself, a string as its CRC-32). Every published run folder
    was drawn with this layout, so it must not change."""
    keys = ("rough", 3, "noise", 2)
    words = [BASE_SEED, zlib.crc32(b"wu2018"), 11, 11, zlib.crc32(b"rough"), 3, zlib.crc32(b"noise"), 2]
    expected = np.random.Generator(np.random.PCG64(np.random.SeedSequence(words))).random(5)
    assert stream(WU2018, *keys).random(5).tolist() == expected.tolist()
    assert stream(WU2018, "rough", np.int64(3)).random() == stream(WU2018, "rough", 3).random()


def test_pool_is_cached_and_read_only():
    p = pool(WU2018, "rough")
    assert p is pool(WU2018, "rough")
    assert p.shape == (20, 11, 11)
    assert np.all(p.min(axis=(1, 2)) == 0.0) and np.all(p.max(axis=(1, 2)) == 1.0)
    with pytest.raises(ValueError):
        p[0, 0, 0] = 1.0
    with pytest.raises(ValueError):
        pool(WU2018, "rough", "scrambled")


def test_pool_members_do_not_depend_on_pool_size():
    small = grid_task((11, 11), pool_size=12, name="wu2018")
    assert np.array_equal(pool(small, "smooth"), pool(WU2018, "smooth")[:12])


def test_classes_differ_in_smoothness():
    rough = np.mean([neighbour_correlation(f) for f in pool(WU2018, "rough")])
    smooth = np.mean([neighbour_correlation(f) for f in pool(WU2018, "smooth")])
    assert rough < smooth


# ----------------------------------------------------------------------------- participant plans


@pytest.mark.parametrize("env_class", ["rough", "smooth"])
def test_participant_plan_structure(env_class):
    plan = make_participant(WU2018, env_class, 3)
    assert (plan.spec, plan.env_class, plan.participant, plan.structure) == (WU2018, env_class, 3, "structured")
    assert len(plan.rounds) == 8 and len(plan.examples) == 4
    played = [r.env_id for r in plan.rounds]
    shown = [e.env_id for e in plan.examples]
    assert len(set(played + shown)) == 12
    for i, r in enumerate(plan.rounds):
        assert r.index == i
        assert np.array_equal(r.landscape, pool(WU2018, env_class)[r.env_id])
        assert 60 <= r.scale <= 80
        assert 0 <= r.start < 121
        assert r.noise.shape == (r.horizon,)
    for e in plan.examples:
        assert np.array_equal(e.landscape, pool(WU2018, env_class)[e.env_id])
        assert 60 <= e.scale <= 80


def test_horizons_alternate_over_rounds_and_participants():
    for k in range(4):
        horizons = [r.horizon for r in make_participant(WU2018, "rough", k).rounds]
        first, second = (20, 40) if k % 2 == 0 else (40, 20)
        assert horizons == [first, second] * 4


def test_noise_does_not_depend_on_horizon():
    long = grid_task((11, 11), horizons=(40, 20), name="wu2018")
    for a, b in zip(make_participant(WU2018, "rough", 0).rounds, make_participant(long, "rough", 0).rounds):
        n = min(a.horizon, b.horizon)
        assert a.horizon != b.horizon
        assert a.start_noise == b.start_noise
        assert np.array_equal(a.noise[:n], b.noise[:n])


def test_participants_are_independent_of_each_other():
    """Making other participants, in any order, never changes a participant's plan."""
    before = make_participant(WU2018, "smooth", 2)
    for k in (50, 0, 1, 3):
        make_participant(WU2018, "smooth", k)
        make_participant(WU2018, "rough", k)
    after = make_participant(WU2018, "smooth", 2)
    assert all(same_round(a, b) for a, b in zip(before.rounds, after.rounds))
    assert all(np.array_equal(a.landscape, b.landscape) for a, b in zip(before.rounds, after.rounds))
    assert [(e.env_id, e.scale) for e in before.examples] == [(e.env_id, e.scale) for e in after.examples]


def test_participants_and_classes_get_different_rounds():
    a = make_participant(WU2018, "rough", 0)
    b = make_participant(WU2018, "rough", 1)
    c = make_participant(WU2018, "smooth", 0)
    for other in (b, c):
        assert [r.env_id for r in a.rounds] != [r.env_id for r in other.rounds]
        assert [r.start for r in a.rounds] != [r.start for r in other.rounds]
        assert not np.array_equal(a.rounds[0].noise[:20], other.rounds[0].noise[:20])


def test_scales_and_start_tiles_cover_their_ranges():
    rounds = [r for k in range(60) for r in make_participant(WU2018, "rough", k).rounds]
    assert {r.scale for r in rounds} == set(range(60, 81))
    starts = {r.start for r in rounds}
    assert min(starts) == 0 and max(starts) == 120 and len(starts) > 100
    noise = np.concatenate([r.noise for r in rounds])
    assert abs(noise.mean()) < 0.03 and noise.std() == pytest.approx(1.0, abs=0.03)


def test_start_tile_has_payoff_noise_like_any_click():
    """Over many rounds the recorded payoff of the free start tile deviates from the
    noise-free payoff with standard deviation 1.04: noise of sd 1, then rounding to an
    integer (which adds a variance of 1/12)."""
    deviations, start_noise, first_click_noise = [], [], []
    for env_class in ("rough", "smooth"):
        for k in range(150):
            for round_plan in make_participant(WU2018, env_class, k).rounds:
                start = Round(WU2018, round_plan).history[0]
                assert start.tile == round_plan.start
                assert start.z == js_round(start.z_true + round_plan.start_noise)
                deviations.append(start.z - start.z_true)
                start_noise.append(round_plan.start_noise)
                first_click_noise.append(round_plan.noise[0])
    deviations, start_noise = np.array(deviations), np.array(start_noise)  # n = 2400
    assert start_noise.std() == pytest.approx(1.0, abs=0.06)
    assert abs(start_noise.mean()) < 0.08
    assert deviations.std() == pytest.approx(np.sqrt(1 + 1 / 12), abs=0.06)
    assert abs(deviations.mean()) < 0.08
    assert np.mean(deviations != 0) > 0.6
    assert abs(np.corrcoef(start_noise, first_click_noise)[0, 1]) < 0.08


# ----------------------------------------------------------------------------- shuffled condition


@pytest.mark.parametrize("spec", [WU2018, CUBE], ids=["wu2018", "cube"])
def test_shuffled_condition_changes_only_the_arrangement(spec):
    structured = make_participant(spec, "smooth", 1)
    shuffled = make_participant(spec, "smooth", 1, structure="shuffled")
    assert shuffled.structure == "shuffled"
    for a, b in zip(structured.rounds, shuffled.rounds):
        assert same_round(a, b)
        assert not np.array_equal(a.landscape, b.landscape)
        assert np.array_equal(np.sort(a.landscape.ravel()), np.sort(b.landscape.ravel()))
        assert neighbour_correlation(a.landscape) > 0.5
        assert abs(neighbour_correlation(b.landscape)) < 0.3
    for a, b in zip(structured.examples, shuffled.examples):
        assert (a.env_id, a.scale) == (b.env_id, b.scale)
        assert not np.array_equal(a.landscape, b.landscape)
        assert np.array_equal(np.sort(a.points.ravel()), np.sort(b.points.ravel()))


def test_a_landscape_is_always_shuffled_the_same_way():
    """Whether played or shown as an example, by whichever participant."""
    seen = {}
    for k in range(12):
        plan = make_participant(WU2018, "rough", k, structure="shuffled")
        for item in (*plan.rounds, *plan.examples):
            first = seen.setdefault(item.env_id, item.landscape)
            assert np.array_equal(first, item.landscape)
    assert len(seen) == WU2018.pool_size
    with pytest.raises(ValueError):
        make_participant(WU2018, "rough", 0, structure="random")


# ----------------------------------------------------------------------------- a round in play


def fixed_round(landscape, scale=70, start=0, horizon=3, start_noise=0.0, noise=None, spec=None):
    spec = spec or grid_task(np.shape(landscape))
    noise = np.zeros(horizon) if noise is None else np.asarray(noise, dtype=float)
    plan = RoundPlan(0, horizon, 0, np.asarray(landscape, dtype=float), scale, start, start_noise, noise)
    return Round(spec, plan)


def test_reward_pipeline():
    landscape = np.array([[0.0, 0.305], [0.5, 1.0]])
    rnd = fixed_round(landscape, scale=70, start=3, start_noise=-1.6, noise=[0.0, -0.2, -3.0])
    # Start tile: z = round(100 - 1.6) = 98, shown = round(98 / 100 * 70 + 5) = round(73.6) = 74.
    assert rnd.history[0].tile == 3
    assert rnd.history[0].z_true == 100.0
    assert (rnd.history[0].z, rnd.history[0].shown) == (98, 74)
    # 30.5 rounds half up to 31; 31 / 100 * 70 + 5 = 26.7 -> 27.
    obs = rnd.choose(1)
    assert obs.z_true == pytest.approx(30.5)
    assert (obs.z, obs.shown) == (31, 27)
    # 50 - 0.2 = 49.8 -> 50; 50 * 0.7 + 5 = 40.
    obs = rnd.choose(2)
    assert (obs.z, obs.shown) == (50, 40)
    # 0 - 3 = -3; -3 * 0.7 + 5 = 2.9 -> 3.
    obs = rnd.choose(0)
    assert (obs.z, obs.shown) == (-3, 3)
    assert rnd.history[-1] is obs


def test_shown_value_is_never_negative():
    rnd = fixed_round(np.array([0.0, 1.0]), scale=80, start=1, horizon=1, noise=[-9.0])
    obs = rnd.choose(0)
    assert obs.z == -9  # -9 * 0.8 + 5 = -2.2 -> -2, floored at 0
    assert obs.shown == 0


def test_round_state_and_limits():
    rnd = fixed_round(np.linspace(0, 1, 9).reshape(3, 3), horizon=3, start=4)
    assert len(rnd.history) == 1 and rnd.clicks_left == 3 and not rnd.done
    with pytest.raises(ValueError):
        rnd.choose(9)
    with pytest.raises(ValueError):
        rnd.choose(-1)
    assert rnd.clicks_left == 3
    rnd.choose(8)
    rnd.choose(8)  # repeats are allowed
    assert rnd.clicks_left == 1 and not rnd.done
    rnd.choose(0)
    assert rnd.clicks_left == 0 and rnd.done
    assert [o.tile for o in rnd.history] == [4, 8, 8, 0]
    with pytest.raises(RuntimeError):
        rnd.choose(0)


@pytest.mark.parametrize("tile", [2.0, 2.7, "2", True, np.True_, None, np.float64(2.0)])
def test_a_click_must_be_an_integer(tile):
    rnd = fixed_round(np.linspace(0, 1, 9).reshape(3, 3), horizon=3, start=4)
    with pytest.raises(TypeError):
        rnd.choose(tile)
    assert rnd.clicks_left == 3 and len(rnd.history) == 1


def test_a_click_may_be_a_numpy_integer():
    rnd = fixed_round(np.linspace(0, 1, 9).reshape(3, 3), horizon=3, start=4)
    assert rnd.choose(np.int64(8)).tile == 8
    assert rnd.choose(np.intp(0)).tile == 0 and isinstance(rnd.history[-1].tile, int)


def test_repeated_clicks_get_fresh_noise():
    plan = make_participant(WU2018, "smooth", 0).rounds[0]
    rnd = Round(WU2018, plan)
    tile = int(plan.landscape.argmax())
    while not rnd.done:
        rnd.choose(tile)
    z = [o.z for o in rnd.history[1:]]
    assert len(z) == plan.horizon
    assert len(set(z)) > 1
    assert all(o.z == js_round(100.0 + n) for o, n in zip(rnd.history[1:], plan.noise))
    assert rnd.history[0].tile == plan.start


def test_example_points():
    example = Example(0, np.array([[0.0, 0.5], [0.107, 1.0]]), 70)
    assert example.points.tolist() == [[5, 40], [12, 75]]  # 7.49 -> 7; 35.0 -> 35


@pytest.mark.parametrize("spec", [CUBE, TESSERACT], ids=["3-D", "4-D"])
@pytest.mark.parametrize("structure", ["structured", "shuffled"])
def test_higher_dimensions_end_to_end(spec, structure):
    plan = make_participant(spec, "rough", 0, structure=structure)
    assert len(plan.rounds) == spec.rounds and len(plan.examples) == spec.n_examples
    assert all(e.points.shape == spec.shape for e in plan.examples)
    rng = np.random.default_rng(0)
    for round_plan in plan.rounds:
        assert round_plan.landscape.shape == spec.shape
        rnd = Round(spec, round_plan)
        while not rnd.done:
            tile = int(rng.integers(spec.n_tiles))
            obs = rnd.choose(tile_of(coords(tile, spec.shape), spec.shape))
            assert obs.z_true == pytest.approx(100 * round_plan.landscape[coords(tile, spec.shape)])
            assert abs(obs.z - obs.z_true) < 8
            assert 0 <= obs.shown <= round_plan.scale + 5 + 6
        assert len(rnd.history) == round_plan.horizon + 1


# ----------------------------------------------------------------------------- given rounds


def given_rounds(spec, n=3):
    source = make_participant(spec, "rough", 5).rounds[:n]
    return [GivenRound(100 + r.env_id, r.landscape, r.scale, r.start, 7 + i) for i, r in enumerate(source)]


@pytest.mark.parametrize("spec", [WU2018, CUBE], ids=["wu2018", "cube"])
def test_plan_from_rounds_keeps_what_is_given(spec):
    rounds = given_rounds(spec)
    examples = make_participant(spec, "rough", 5).examples[:2]
    plan = plan_from_rounds(spec, "rough", 9, rounds, noise_key=("human", 9), examples=examples)
    assert (plan.env_class, plan.participant, plan.structure) == ("rough", 9, "structured")
    assert plan.human_participant is None
    marked = plan_from_rounds(spec, "rough", 9, rounds, noise_key=("human", 9), human_participant=9)
    assert marked.human_participant == 9 and make_participant(spec, "rough", 9).human_participant is None
    assert plan.examples == examples
    assert len(plan.rounds) == 3
    for i, (given, r) in enumerate(zip(rounds, plan.rounds)):
        assert (r.index, r.env_id, r.scale, r.start, r.horizon) == (i, given.env_id, given.scale, given.start, given.horizon)
        assert np.array_equal(r.landscape, given.landscape)
        assert r.noise.shape == (given.horizon,)
        rnd = Round(spec, r)
        while not rnd.done:
            rnd.choose(r.start)
        assert len(rnd.history) == given.horizon + 1


def test_plan_from_rounds_noise_follows_the_key():
    rounds = given_rounds(WU2018)
    a = plan_from_rounds(WU2018, "rough", 9, rounds, noise_key=("human", 9))
    b = plan_from_rounds(WU2018, "rough", 9, rounds, noise_key=("human", 9))
    c = plan_from_rounds(WU2018, "rough", 9, rounds, noise_key=("human", 10))
    assert all(same_round(x, y) for x, y in zip(a.rounds, b.rounds))
    assert not np.array_equal(a.rounds[0].noise, c.rounds[0].noise)
    assert not np.array_equal(a.rounds[0].noise, a.rounds[1].noise[:7])


def test_plan_from_rounds_rejects_rounds_that_do_not_fit():
    good = given_rounds(WU2018, 1)[0]
    with pytest.raises(ValueError):
        plan_from_rounds(WU2018, "rough", 0, [dataclasses.replace(good, start=121)], noise_key=("x",))
    with pytest.raises(ValueError):
        plan_from_rounds(WU2018, "rough", 0, [dataclasses.replace(good, landscape=np.zeros((8, 8)))], noise_key=("x",))


# ----------------------------------------------------------------------------- pinned values

PINNED_SPECS = {"wu2018": WU2018, CUBE.name: CUBE}
PINNED_IDS = (0, 19)


def golden_core() -> dict:
    """What is pinned: two landscapes of every class in both arrangements, tile by tile, and
    everything drawn for participant 0, for a 2-D and a 3-D task."""
    landscapes, participants = {}, {}
    for name, spec in PINNED_SPECS.items():
        for env_class in spec.classes:
            landscapes[f"{name}/{env_class}"] = {
                structure: {str(i): {"values": pool(spec, env_class, structure)[i].ravel().tolist(),
                                     "argmax": int(pool(spec, env_class, structure)[i].argmax())}
                            for i in PINNED_IDS}
                for structure in ("structured", "shuffled")}
            plan = make_participant(spec, env_class, 0)
            participants[f"{name}/{env_class}"] = {
                "env_ids": [r.env_id for r in plan.rounds],
                "scales": [r.scale for r in plan.rounds],
                "starts": [r.start for r in plan.rounds],
                "horizons": [r.horizon for r in plan.rounds],
                "example_ids": [e.env_id for e in plan.examples],
                "example_scales": [e.scale for e in plan.examples],
                "start_noise": [r.start_noise for r in plan.rounds],
                "first_click_noise": [float(r.noise[0]) for r in plan.rounds],
            }
    return {"landscapes": landscapes, "participants": participants}


@pytest.mark.parametrize("key", sorted(GOLDEN["landscapes"]))
def test_pinned_landscapes(key):
    """The pools must never change: logged runs refer to landscapes by id. Every tile of the
    pinned landscapes is compared, at a tolerance that rounding differences between machines
    stay far below (see `pipeline.envs.axis_factor`)."""
    current = golden_core()["landscapes"][key]
    for structure, by_id in GOLDEN["landscapes"][key].items():
        assert set(by_id) == {str(i) for i in PINNED_IDS}
        for env_id, pinned in by_id.items():
            values = np.array(current[structure][env_id]["values"])
            assert np.abs(values - np.array(pinned["values"])).max() < LANDSCAPE_TOLERANCE
            assert current[structure][env_id]["argmax"] == pinned["argmax"]


@pytest.mark.parametrize("key", sorted(GOLDEN["participants"]))
def test_pinned_first_participant(key):
    """Env ids, scales, start tiles and noise of participant 0 must never change."""
    pinned = GOLDEN["participants"][key]
    current = golden_core()["participants"][key]
    for name in ("env_ids", "scales", "starts", "horizons", "example_ids", "example_scales"):
        assert current[name] == pinned[name]
    assert current["start_noise"] == pytest.approx(pinned["start_noise"], abs=1e-12)
    assert current["first_click_noise"] == pytest.approx(pinned["first_click_noise"], abs=1e-12)


def test_everything_pinned_is_checked():
    current = golden_core()
    assert set(GOLDEN) == set(current)
    assert set(GOLDEN["landscapes"]) == set(current["landscapes"])
    assert set(GOLDEN["participants"]) == set(current["participants"])


if __name__ == "__main__":
    GOLDEN_PATH.write_text(json.dumps(golden_core(), indent=1) + "\n", newline="\n")
    print(f"wrote {GOLDEN_PATH}")
