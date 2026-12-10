"""Behavioural measures and inference of pipeline.analysis: hand-computed rounds, known
answers of the bootstrap and the permutation test, the human data against the raw file, and
the paired and independent comparisons."""
import itertools

import numpy as np
import pandas as pd
import pytest

from pipeline import analysis, run, task
from pipeline.human import load_environments, load_wu2018
from pipeline.task import WU2018


def test_quarters_of_a_round():
    assert analysis.quarter_of(range(1, 21), 20).tolist() == [1] * 5 + [2] * 5 + [3] * 5 + [4] * 5
    assert analysis.quarter_of(range(1, 41), 40).tolist() == [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10
    # Quarter q + 1 begins after the first floor(q h / 4) clicks.
    assert analysis.quarter_of(range(1, 15), 14).tolist() == [1] * 3 + [2] * 4 + [3] * 3 + [4] * 4
    assert analysis.quarter_of(range(1, 7), 6).tolist() == [1, 2, 2, 3, 4, 4]
    assert analysis.quarter_of([1, 2], 2).tolist() == [2, 4]  # fewer clicks than quarters


def test_step_kinds():
    tile = lambda r, c: 11 * r + c  # noqa: E731
    tiles = [tile(5, 5), tile(5, 5), tile(5, 6), tile(6, 7), tile(6, 9), tile(8, 10), tile(0, 0)]
    kind, distance = analysis.step_kinds((11, 11), tiles)
    assert [analysis.STEP_KINDS[k] for k in kind] == ["repeat", "edge", "diagonal", "two_step",
                                                      "further", "further"]
    assert distance.tolist() == [0, 1, 2, 2, 3, 18]
    kind3, _ = analysis.step_kinds((3, 3, 3), [0, 13, 15, 26])  # (0,0,0) (1,1,1) (1,2,0) (2,2,2)
    assert [analysis.STEP_KINDS[k] for k in kind3] == ["diagonal", "diagonal", "further"]


# --------------------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------------------


def test_bootstrap_known_answers():
    assert analysis.bootstrap_interval([3.0, 3.0, 3.0, 3.0]) == (3.0, 3.0)
    # Two participants, 0 and 1: a resample has mean 0, 1/2 or 1 with probability 1/4, 1/2, 1/4.
    assert analysis.bootstrap_interval([0.0, 1.0]) == (0.0, 1.0)
    assert analysis.bootstrap_interval([0.0, 1.0], level=0.4) == (0.5, 0.5)
    assert analysis.bootstrap_interval([7.5], n_boot=10) == (7.5, 7.5)
    assert all(np.isnan(analysis.bootstrap_interval([])))
    # Many participants: close to the normal interval, mean +- 1.96 sd / sqrt(n).
    values = np.arange(100.0)
    low, high = analysis.bootstrap_interval(values, n_boot=20_000)
    half = 1.96 * values.std() / 10
    assert low == pytest.approx(49.5 - half, abs=0.3) and high == pytest.approx(49.5 + half, abs=0.3)


def test_bootstrap_is_seeded_and_touches_no_other_stream():
    values = np.random.default_rng(5).normal(size=30)
    before = np.random.get_state()[1].copy()
    task_draw = task.stream(task.WU2018, "rough", 0, "noise", 0).standard_normal(3)
    first = analysis.bootstrap_interval(values, seed=3)
    assert analysis.bootstrap_interval(values, seed=3) == first
    assert analysis.bootstrap_interval(values, seed=4) != first
    analysis.sign_flip_test(np.arange(1.0, 26.0), n_perm=1000, seed=3)
    assert (np.random.get_state()[1] == before).all()
    assert (task.stream(task.WU2018, "rough", 0, "noise", 0).standard_normal(3) == task_draw).all()
    # The same resamples as drawn here by hand.
    index = np.random.default_rng(3).integers(0, 30, size=(500, 30))
    means = sorted(float(np.mean([values[i] for i in row])) for row in index)
    low, high = analysis.bootstrap_interval(values, n_boot=500, seed=3)
    assert means[12] <= low <= means[13] and means[486] <= high <= means[487]


def brute_force_p(d):
    total = sum(d)
    sums = [sum(s * x for s, x in zip(signs, d)) for signs in itertools.product((1, -1), repeat=len(d))]
    return sum(abs(s) >= abs(total) - 1e-9 for s in sums) / len(sums)


def test_sign_flip_test_known_answers():
    # 1, 2, 3: of the 8 sign patterns only + + + reaches 6 and only - - - reaches -6.
    assert analysis.sign_flip_test([1, 2, 3]) == 2 / 8
    assert analysis.sign_flip_test([1, -1]) == 1.0 and analysis.sign_flip_test([0, 0, 0]) == 1.0
    assert analysis.sign_flip_test([0.5] * 10) == 2 / 1024
    assert analysis.sign_flip_test([5.0]) == 1.0  # one participant: both patterns are as extreme
    d = np.random.default_rng(1).normal(0.4, 1.0, size=11).round(2).tolist()
    assert analysis.sign_flip_test(d) == pytest.approx(brute_force_p(d), abs=1e-12)
    with pytest.raises(ValueError):
        analysis.sign_flip_test([1.0, np.nan])


def test_sign_flip_test_by_sampling(monkeypatch):
    d = np.random.default_rng(2).normal(0.5, 1.0, size=12)
    exact = analysis.sign_flip_test(d)
    assert 0.01 < exact < 0.9
    monkeypatch.setattr(analysis, "EXACT_LIMIT", 0)
    sampled = analysis.sign_flip_test(d, n_perm=200_000, seed=1)
    assert sampled == pytest.approx(exact, abs=0.005)  # standard error at most 0.0011
    assert analysis.sign_flip_test(d, n_perm=200_000, seed=1) == sampled
    assert analysis.sign_flip_test(d, n_perm=200_000, seed=2) != sampled
    monkeypatch.undo()
    # 25 participants are more than are enumerated: no sampled pattern reaches the all-positive sum.
    assert 2**25 > analysis.EXACT_LIMIT
    assert analysis.sign_flip_test(np.ones(25), n_perm=999) == 1 / 1000


def test_leave_one_out_range():
    assert analysis.leave_one_out_range([1, 2, 3, 6]) == pytest.approx((2.0, 11 / 3))
    assert all(np.isnan(analysis.leave_one_out_range([4.0])))


def test_paired_summary():
    summary = analysis.paired_summary([20.0, 5.0, np.nan, 20.0], n_boot=2000)
    assert summary["n"] == 3 and summary["mean"] == 15 and summary["p"] == 2 / 8
    assert (summary["loo_low"], summary["loo_high"]) == (12.5, 20.0)
    assert 5 <= summary["low"] < 15 < summary["high"] <= 20
    empty = analysis.paired_summary([np.nan])
    assert empty["n"] == 0 and np.isnan(empty["mean"]) and np.isnan(empty["p"])


def test_structure_gaps_summarise_the_pairs_of_each_cell():
    base = {"agent": "test", "task": "none", "rounds": "generated", "prompt": "-", "reply": "-",
            "env_class": "rough", "goal": "accumulation", "measure": "reward"}
    pairs = pd.DataFrame([{**base, "participant": k, "structured": s, "shuffled": u, "gap": s - u}
                          for k, (s, u) in enumerate([(70, 50), (60, 55), (80, 60)])]
                         + [{**base, "agent": "other", "participant": 0, "structured": 40, "shuffled": 40, "gap": 0}])
    gaps = analysis.structure_gaps(pairs, n_boot=2000).set_index("agent")
    row = gaps.loc["test"]
    assert (row["n"], row["structured"], row["shuffled"], row["gap"]) == (3, 70, 55, 15)
    assert row["p"] == 2 / 8 and (row["loo_low"], row["loo_high"]) == (12.5, 20)
    assert 5 <= row["low"] < 15 < row["high"] <= 20
    assert gaps.loc["other", "n"] == 1 and list(gaps.columns[:len(analysis.PAIR) - 1]) == analysis.PAIR[1:]


# --------------------------------------------------------------------------------------
# Whole-game measures and comparisons
# --------------------------------------------------------------------------------------


def game(tiles_by_round, z=50, env_class="rough", participant=1):
    """A trial table of hand-made rounds on the 11 x 11 grid (start tile first)."""
    rows = []
    for r, tiles in enumerate(tiles_by_round):
        for click, tile in enumerate(tiles):
            rows.append({"participant": participant, "env_class": env_class, "goal": "accumulation", "round": r,
                         "horizon": len(tiles) - 1, "click": click, "tile": tile, "shape": "11x11",
                         "z_true": float(z + click), "z": z + click, "env_id": r, "round_ended_early": False})
    return pd.DataFrame(rows)


def test_measures_of_a_round_by_hand():
    # start (0,0); clicks: (0,1) new, (0,1) repeat, (0,0) repeat, (5,5) new and far, (5,6) new
    tiles = [0, 1, 1, 0, 60, 61]
    row = analysis.game_rounds(game([tiles])).iloc[0]
    assert row["clicks"] == 5 and row["distinct"] == 4
    assert row["repeat"] == pytest.approx(2 / 5)
    assert row["step"] == pytest.approx((1 + 0 + 1 + 10 + 1) / 5)
    assert row["far"] == pytest.approx(1 / 5)
    assert row["reward"] == pytest.approx(np.mean([51, 52, 53, 54, 55]) / 100)
    assert row["best"] == pytest.approx(0.55)
    assert row["new_late"] == pytest.approx(1.0)  # the last quarter (click 5) opens a new tile


def test_rounds_that_ended_early_are_left_out():
    trials = game([[0, 1, 2], [3, 4, 5]])
    trials.loc[trials["round"] == 1, "round_ended_early"] = True
    assert analysis.game_rounds(trials)["round"].tolist() == [0]


def test_human_data_in_the_common_table():
    trials = analysis.human_trials()
    assert list(trials.columns) == analysis.TRIAL_COLUMNS and len(trials) == 19_840
    assert trials["participant"].nunique() == 80
    assert trials.groupby("participant")["round"].nunique().eq(8).all()
    assert set(trials["agent"]) == {"human"} and set(trials["rounds"]) == {"human"}
    assert trials["valid"].all() and not trials["round_ended_early"].any()
    with pytest.raises(ValueError, match="no human data"):
        analysis.human_trials("small")


def test_human_trials_carry_the_noise_free_payoffs_of_the_published_landscapes():
    trials = analysis.human_trials()
    assert len(trials) == len(load_wu2018()) and trials["valid"].all()
    environments = load_environments()
    row = trials.iloc[1234]
    assert row["z_true"] == pytest.approx(100 * environments[row["env_class"]][row["env_id"]].flat[row["tile"]])
    assert np.abs(trials["z"] - trials["z_true"]).mean() < 2  # payoff noise has sd 1 before rounding


def test_measures_of_people_match_their_raw_data():
    people = analysis.game_rounds(analysis.human_trials())
    assert len(people) == 640
    raw = load_wu2018()
    one = raw[(raw["participant"] == 7) & (raw["round"] == 3)].sort_values("click")
    row = people[(people["participant"] == 7) & (people["round"] == 3)].iloc[0]
    assert row["reward"] == pytest.approx(one["z"].iloc[1:].mean() / 100)
    assert row["distinct"] == one["tile"].nunique()


def test_paired_and_independent_comparisons():
    rows_a, rows_b = [], []
    rng = np.random.default_rng(0)
    for k in range(10):
        for r in range(4):
            base = {"env_class": "rough", "goal": "accumulation", "participant": k, "round": r}
            value = rng.normal(0.5, 0.05)
            rows_a.append({**base, "reward": value + 0.1})
            rows_b.append({**base, "reward": value})
    a, b = pd.DataFrame(rows_a), pd.DataFrame(rows_b)
    p = analysis.paired(a, b, measures=["reward"]).iloc[0]
    assert p["difference"] == pytest.approx(0.1) and p["participants"] == 10 and p["verdict"] == "change"
    assert p["low"] == pytest.approx(0.1) and p["first_higher"] == 1.0  # a constant difference has no spread
    only = analysis.paired(a, b, rounds=[0, 1], measures=["reward"]).iloc[0]
    assert only["rounds"] == 20
    i = analysis.independent(a, b, measures=["reward"]).iloc[0]
    assert i["difference"] == pytest.approx(0.1) and i["low"] < 0.1 < i["high"]
    same = analysis.paired(b, b, measures=["reward"]).iloc[0]
    assert same["difference"] == 0.0 and same["verdict"] == "no change"


def test_verdicts():
    assert analysis.verdict("reward", 0.1, 0.06, 0.14) == "change"
    assert analysis.verdict("reward", 0.01, -0.02, 0.04) == "no change"
    assert analysis.verdict("reward", 0.03, 0.01, 0.06) == "unresolved"  # excludes zero but is small
    assert analysis.verdict("distinct", 3.0, 2.0, 4.0) == ""  # no smallest effect declared


def test_the_same_function_measures_a_model_run():
    from pipeline import agents
    from pipeline.task import make_participant

    rows = run.play_participant(make_participant(WU2018, "smooth", 3), "accumulation", agents.RandomAgent())
    rounds = analysis.game_rounds(run.trials_frame(rows))
    assert len(rounds) == 8 and set(rounds["clicks"]) == {20, 40}
    assert rounds["reward"].between(0, 1).all() and rounds["repeat"].between(0, 1).all()
