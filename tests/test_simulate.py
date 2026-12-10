"""Reference agents on structured and shuffled landscapes (pipeline.simulate): the pairs of a
participant, the plays of agents with random choices and the pooled gaps."""
import numpy as np
import pandas as pd
import pytest

from pipeline import agents, simulate, task

SMALL = task.grid_task((5, 5), horizons=(8, 12), pool_size=12, name="test-5x5")


@pytest.fixture()
def small_task(monkeypatch) -> task.TaskSpec:
    monkeypatch.setitem(task.TASKS, SMALL.name, SMALL)
    return SMALL


def test_reference_pairs_pair_structured_and_shuffled(small_task):
    names = ["random", "oracle"]  # the human model needs the horizons of the published fits
    pairs = simulate.reference_pairs(small_task.name, n=3, n_plays=2, names=names)
    pd.testing.assert_frame_equal(pairs, simulate.reference_pairs(small_task.name, n=3, n_plays=2, names=names))
    assert len(pairs) == 2 * 2 * 3 and set(pairs["measure"]) == {"reward"}
    assert pairs.groupby("agent")["n_plays"].first().to_dict() == {"oracle": 1, "random": 2}
    # points per click: per round on the scale 0..1, then the mean over rounds and plays
    plan = task.make_participant(small_task, "rough", 2, "shuffled")
    rounds = [state for play in range(2) for state in simulate.play_agent("random", plan, "accumulation", play)]
    expected = np.mean([np.mean([o.z for o in s.history[1:]]) / small_task.reward_max for s in rounds])
    mine = pairs[(pairs["agent"] == "random") & (pairs["env_class"] == "rough") & (pairs["participant"] == 2)].iloc[0]
    assert mine["shuffled"] == pytest.approx(expected) and mine["n_rounds"] == len(rounds)
    assert mine["gap"] == pytest.approx(mine["structured"] - mine["shuffled"])


def test_plays_differ_and_play_0_is_the_agent_as_it_is(small_task):
    plan = task.make_participant(small_task, "smooth", 1, "structured")
    first = simulate.play_agent("random", plan, "accumulation", play=0)
    second = simulate.play_agent("random", plan, "accumulation", play=1)
    agent = agents.make_agent("random")
    agent.begin(plan, "accumulation")
    state = task.Round(plan.spec, plan.rounds[0])
    assert first[0].history[1].tile == agent.choose(state)
    assert [o.tile for o in first[0].history] != [o.tile for o in second[0].history]
    oracle = [[o.tile for o in s.history] for s in simulate.play_agent("oracle", plan, "accumulation")]
    assert oracle == [[o.tile for o in s.history] for s in simulate.play_agent("oracle", plan, "accumulation")]


def test_reward_pairs_average_rounds_not_clicks():
    """A round of 20 clicks and one of 40 count alike in the points per click."""
    base = {"agent": "a", "task": "t", "rounds": "generated", "prompt": "-", "reply": "-",
            "env_class": "rough", "goal": "accumulation", "participant": 0}
    rounds = pd.DataFrame([
        {**base, "structure": "structured", "round": 0, "reward_sum": 20 * 80.0, "n_clicks": 20},
        {**base, "structure": "structured", "round": 1, "reward_sum": 40 * 40.0, "n_clicks": 40},
        {**base, "structure": "shuffled", "round": 0, "reward_sum": 20 * 50.0, "n_clicks": 20},
        {**base, "structure": "shuffled", "round": 1, "reward_sum": 40 * 50.0, "n_clicks": 40}])
    row = simulate.reward_pairs(rounds, 100).iloc[0]
    assert row["measure"] == "reward" and row["n_rounds"] == 2
    assert row["structured"] == pytest.approx(0.6) and row["shuffled"] == pytest.approx(0.5)
    assert row["gap"] == pytest.approx(0.1)  # pooling clicks would give (1600 + 1600) / 60 / 100 - 0.5
    with pytest.raises(ValueError, match="rounds"):
        simulate.reward_pairs(rounds.iloc[:3], 100)


def test_participants_of_two_classes_stay_apart_when_pooled(small_task):
    pairs = simulate.reference_pairs(small_task.name, n=3, n_plays=1, names=["random"])
    gaps = simulate.gaps_from_pairs(pairs)
    assert sorted(zip(pairs["env_class"], pairs["participant"])) == [(c, k) for c in ("rough", "smooth")
                                                                     for k in range(3)]
    pooled = gaps[gaps["env_class"] == "all"].iloc[0]
    assert pooled["n"] == 6 and pooled["gap"] == pytest.approx(pairs["gap"].mean())
    by_class = gaps[gaps["env_class"] != "all"]
    assert pooled["gap"] == pytest.approx(by_class["gap"].mean()) and (by_class["n"] == 3).all()
    assert (gaps["n_plays"] == 1).all()


def test_the_command_writes_both_tables_with_unix_line_ends(tmp_path):
    simulate.main(["gaps", "--task", "wu2018-new", "--participants", "2", "--plays", "1", "--workers", "1",
                   "--out", str(tmp_path)])
    for name in ("pairs.csv", "gaps.csv"):
        data = (tmp_path / name).read_bytes()
        assert b"\r" not in data and data.endswith(b"\n")
    gaps = pd.read_csv(tmp_path / "gaps.csv")
    assert gaps["agent"].drop_duplicates().tolist() == list(simulate.AGENTS)
