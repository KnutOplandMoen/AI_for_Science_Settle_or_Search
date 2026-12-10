"""Fixed boards with few or many clicks left, boards from other arms and from human rounds."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fakes
from fakes import ENTRY, FakeAPI, history_of
from pipeline import human, pilot, plan, probes, prompt, run, verify
from pipeline.task import WU2018, grid_task

TWO = grid_task((6, 6), horizons=(8, 14), pool_size=12, name="two-lengths")
MODELS = fakes.MODELS + fakes.MODELS.replace("[fake]", "[other]")
PLAY = """
[arm.{name}]
kind = "play"
model = "{model}"
task = "{task}"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["rough/accumulation"]
first_participant = 0
participants = 3
budget = 5.0
pilot_counts = false
workers = 2
"""
REPLAY = """
[arm.{name}]
kind = "replay"
model = "{model}"
task = "{task}"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["rough/accumulation"]
states = "{states}"
n_states = {n}
mode = "horizon"
repeat = 4
cut = {cut}
budget = 5.0
pilot_counts = false
workers = 2
"""
PROBE = """
[arm.{name}]
kind = "probe"
model = "{model}"
task = "{task}"
prompt = "standard"
structure = "structured"
cells = ["rough/accumulation"]
states = "{states}"
n_states = {n}
mode = "horizon"
asks = 2
tiles_per_bin = 2
cut = {cut}
budget = 5.0
pilot_counts = false
workers = 2
"""


@pytest.fixture
def tasks(monkeypatch):
    from pipeline import task

    monkeypatch.setitem(task.TASKS, TWO.name, TWO)


def deadline_player(prefix, state):
    """Opens a new tile while clicks are left to use it; with one click left clicks the best
    revealed tile again. Probes are answered by the default of the fake API."""
    if "\nTiles:\n" in state:
        return None
    seen = history_of(state)
    left = int(state.split("Number of clicks left: ")[1].split()[0])
    if left == 1:
        return "ANSWER: " + max(seen, key=lambda entry: entry[1])[0]
    taken = {tile for tile, _ in seen}
    return next(f"ANSWER: ({r}, {c})" for r in range(1, 7) for c in range(1, 7) if f"({r}, {c})" not in taken)


def played(tmp_path, arms, models=MODELS):
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, arms, models)
    api = FakeAPI(TWO.shape, reply=deadline_player)

    def go(name):
        pilot.run_pilot(name, plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
        return run.run_arm(name, plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)

    return loaded, runs_dir, go


def test_horizon_replay_changes_only_the_length_of_the_round(tmp_path, tasks):
    arms = PLAY.format(name="games", model="fake", task=TWO.name) + REPLAY.format(
        name="deadline", model="fake", task=TWO.name, states="own-play:games", n=6, cut=7)
    loaded, runs_dir, go = played(tmp_path, arms)
    go("games")
    run_dir = go("deadline")
    table = pd.read_csv(run_dir / "replays.csv")
    assert list(table.columns) == probes.REPLAY_COLUMNS and len(table) == 6 * 2 * 4
    assert table.groupby("condition")["clicks_left"].unique().map(list).to_dict() == {"long": [7], "short": [1]}
    assert (table["n_revealed"] == 8).all()  # the start tile and 7 clicks in every state
    # the two conditions of a state show the same clicks and points; only two lines differ
    arm = loaded.arm("deadline")
    units = {unit["id"]: unit for unit in probes.Replay.units(arm, runs_dir)}
    for state in sorted(table["state"].unique()):
        short, long = (probes.state_of(arm, units[f"{state}_{c}"]) for c in ("short", "long"))
        a = prompt.render_state(short.round(), "accumulation").splitlines()
        b = prompt.render_state(long.round(), "accumulation").splitlines()
        differing = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
        assert differing == [("This is grid {} of 8. On this grid, you are allowed 8 clicks.".format(short.round_index + 1),
                              "This is grid {} of 8. On this grid, you are allowed 14 clicks.".format(short.round_index + 1)),
                             ("Number of clicks left: 1", "Number of clicks left: 7")]
        assert short.round().history == long.round().history
    # the player explores with clicks left and repeats at the deadline; the analysis says so
    assert table[table["condition"] == "short"]["is_new"].sum() == 0 and table[table["condition"] == "long"]["is_new"].all()
    (effect,) = probes.horizon_effect(table).to_dict("records")
    assert effect["states"] == 6 and effect["states_dropped"] == 0
    assert (effect["new_tile_short"], effect["new_tile_long"], effect["long_minus_short"]) == (0.0, 1.0, 1.0)
    assert (effect["clicks_left_short"], effect["clicks_left_long"]) == (1, 7)
    assert verify.verify(run_dir).ok


def test_horizon_effect_keeps_a_cell_without_usable_states_and_averages_the_clicks_left():
    rows = []
    for state, left in (("a", (6, 16)), ("b", (1, 11))):
        for condition, clicks in zip(("short", "long"), left):
            for ask in (1, 2):
                rows.append({"state": state, "env_class": "rough", "goal": "accumulation", "source": "standard",
                             "condition": condition, "clicks_left": clicks, "ask": ask, "tile": 3,
                             "valid": condition == "long", "is_new": True})
    (row,) = probes.horizon_effect(pd.DataFrame(rows)).to_dict("records")
    assert row["states"] == 0 and row["states_dropped"] == 2  # no valid reply in the short condition
    assert (row["clicks_left_short"], row["clicks_left_long"]) == (3.5, 13.5)
    assert row["long_minus_short"] != row["long_minus_short"]  # empty: not a number


def test_boards_of_one_configuration_can_be_put_to_another(tmp_path, tasks):
    arms = (PLAY.format(name="games", model="fake", task=TWO.name)
            + REPLAY.format(name="mine", model="fake", task=TWO.name, states="play:games", n=4, cut=7)
            + REPLAY.format(name="theirs", model="other", task=TWO.name, states="play:games", n=4, cut=7))
    loaded, runs_dir, go = played(tmp_path, arms)
    go("games")
    a, b = pd.read_csv(go("mine") / "replays.csv"), pd.read_csv(go("theirs") / "replays.csv")
    mine = {u["id"]: u["tiles"] for u in probes.Replay.units(loaded.arm("mine"), runs_dir)}
    theirs = {u["id"]: u["tiles"] for u in probes.Replay.units(loaded.arm("theirs"), runs_dir)}
    assert mine == theirs and a["last_tile"].tolist() == b["last_tile"].tolist()
    (tmp_path / "x").mkdir()
    with pytest.raises(plan.PlanError, match="same task and configuration"):
        fakes.experiment(tmp_path / "x", PLAY.format(name="games", model="fake", task=TWO.name) + REPLAY.format(
            name="theirs", model="other", task=TWO.name, states="own-play:games", n=4, cut=7), MODELS)


def test_horizon_probe_judges_the_same_tiles_under_both_lengths(tmp_path, tasks):
    arms = PLAY.format(name="games", model="fake", task=TWO.name) + PROBE.format(
        name="beliefs", model="fake", task=TWO.name, states="own-play:games", n=5, cut=7)
    loaded, runs_dir, go = played(tmp_path, arms, fakes.MODELS)
    go("games")
    run_dir = go("beliefs")
    table = pd.read_csv(run_dir / "probes.csv")
    assert list(table.columns) == probes.PROBE_COLUMNS and set(table["condition"]) == {"short", "long"}
    per = table.groupby(["state", "condition"])["tile"].apply(lambda tiles: sorted(set(tiles)))
    for state in table["state"].unique():
        assert per[(state, "short")] == per[(state, "long")]
    (shift,) = probes.horizon_belief_shift(table).to_dict("records")
    assert shift["states"] == 5 and shift["estimate_long_minus_short"] == 0.0 and shift["width_long_minus_short"] == 0.0
    states = pd.read_csv(run_dir / "probe_states.csv")
    assert list(states.columns) == probes.STATE_COLUMNS and set(states["condition"]) == {"short", "long"}
    assert verify.verify(run_dir).ok


def test_human_states_show_what_the_participant_saw(tmp_path):
    arms = REPLAY.format(name="people", model="fake", task="wu2018", states="human", n=6, cut=19).replace(
        'cells = ["rough/accumulation"]', 'cells = ["rough/accumulation", "smooth/maximization"]')
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, arms)
    arm = loaded.arm("people")
    trials = human.load_wu2018()
    units = probes.Replay.units(arm, runs_dir)
    assert len(units) == 2 * 6 * 2 and {unit["rounds"] for unit in units} == {"human"}
    seen = set()
    for unit in units:
        state = probes.state_of(arm, unit)
        round_state = state.round()
        rows = trials[(trials["participant"] == unit["participant"]) & (trials["round"] == unit["round"])].sort_values("click")
        assert rows["env_class"].iloc[0] == unit["env_class"] and rows["goal"].iloc[0] == unit["goal"]
        assert [o.tile for o in round_state.history] == rows["tile"].tolist()[:20]
        assert [o.shown for o in round_state.history] == rows["shown"].tolist()[:20]
        assert [o.z for o in round_state.history] == rows["z"].tolist()[:20]
        assert round_state.clicks_left == (1 if unit["condition"] == "short" else 21)
        seen.add((unit["participant"], unit["round"]))
    assert len(seen) == 12  # six different human rounds per cell
    api = FakeAPI(WU2018.shape)
    _, record = pilot.run_pilot(arm.name, plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir,
                                plan_dir=plan_dir)
    run_dir = run.start_arm_run(arm, loaded.models["fake"], ENTRY, runs_dir=runs_dir, plan_dir=plan_dir, tag="t",
                                pilot=record)
    run.play_run(run_dir, plan=loaded, client=api.client())
    table = pd.read_csv(run_dir / "replays.csv")
    assert set(table["source"]) == {"human"} and len(table) == 2 * 6 * 2 * 4
    assert len(probes.horizon_effect(table)) == 2
    assert verify.verify(run_dir).ok
    # The person's next click was made under the person's own round length, not under one of
    # the stated lengths: no next-click table (and no empty one) is written for the arm.
    written = probes.analyse([run_dir], tmp_path / "tables")
    assert set(written) == {"people_choice_distribution.csv", "people_ceiling.csv", "people_horizon.csv"}
    assert sorted(path.name for path in (tmp_path / "tables").iterdir()) == sorted(written)
    assert json.loads((run_dir / "config.json").read_text())["units"][0]["observed"]


@pytest.mark.parametrize("change, message", [
    (("cut = 7", "cut = 8"), "leaves no click"),
    (('states = "own-play:games"', 'states = "standard"'), "cut does not apply"),
    (('states = "own-play:games"', 'states = "human"'), "needs task wu2018"),
    (('mode = "horizon"', 'mode = "sideways"'), "mode must be one of"),
])
def test_settings_of_fixed_boards_are_checked(tmp_path, tasks, change, message):
    arms = PLAY.format(name="games", model="fake", task=TWO.name) + REPLAY.format(
        name="deadline", model="fake", task=TWO.name, states="own-play:games", n=4, cut=7)
    assert change[0] in arms
    with pytest.raises(plan.PlanError, match=message):
        fakes.experiment(tmp_path, arms.replace(change[0], change[1]), MODELS)


def test_horizon_mode_needs_two_round_lengths(tmp_path, monkeypatch):
    fakes.register_tasks(monkeypatch)
    arms = fakes.PLAY.format(name="games", task="small") + REPLAY.format(
        name="deadline", model="fake", task="small", states="own-play:games", n=4, cut=7)
    with pytest.raises(plan.PlanError, match="two round lengths"):
        fakes.experiment(tmp_path, arms)


NEXT = """
[arm.{name}]
kind = "replay"
model = "fake"
task = "wu2018"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["rough/accumulation", "smooth/accumulation"]
states = "human"
n_states = 5
mode = "repeat"
repeat = 3
{cut}
budget = 5.0
pilot_counts = false
workers = 2
"""


def test_consecutive_cuts_ask_about_the_same_rounds_one_click_later(tmp_path):
    """The next few clicks of a person, each asked from the person's own history: arms that
    differ only in `cut` use the same rounds of the same people."""
    arms = NEXT.format(name="at9", cut="cut = 9") + NEXT.format(name="at10", cut="cut = 10")
    _, runs_dir, loaded = fakes.experiment(tmp_path, arms)
    nine = probes.Replay.units(loaded.arm("at9"), runs_dir)
    ten = probes.Replay.units(loaded.arm("at10"), runs_dir)
    assert [(u["participant"], u["round"]) for u in nine] == [(u["participant"], u["round"]) for u in ten]
    for a, b in zip(nine, ten):
        assert len(a["tiles"]) == 9 and b["tiles"][:9] == a["tiles"] and b["observed"][:10] == a["observed"]


def test_next_click_on_peoples_boards_is_scored_against_the_person_and_the_human_model(tmp_path):
    arms = NEXT.format(name="next", cut="")
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, arms)
    trials = human.load_wu2018()
    units = probes.Replay.units(loaded.arm("next"), runs_dir)
    nxt = {}
    for u in units:
        rows = trials[(trials["participant"] == u["participant"]) & (trials["round"] == u["round"])].sort_values("click")
        nxt[u["state"]] = int(rows["tile"].iloc[len(u["tiles"]) + 1])
    # a model that names the person's tile in 2 of 3 asks and a revealed tile otherwise
    replies = []
    for u in units:
        start = int(trials[(trials["participant"] == u["participant"]) & (trials["round"] == u["round"])
                           & (trials["click"] == 0)]["tile"].iloc[0])
        for ask, tile in enumerate([nxt[u["state"]], nxt[u["state"]], start], start=1):
            replies.append({"state": u["state"], "condition": "base", "ask": ask, "tile": tile, "valid": True})
    replies.append({"state": units[0]["state"], "condition": "base", "ask": 4, "tile": None, "valid": False})
    table = probes.human_next_click(pd.DataFrame(replies), units)
    assert list(table.columns) == probes.NEXT_CLICK_COLUMNS and len(table) == 10
    assert (table["person_tile"] == table["state"].map(nxt)).all()
    assert (table["model_hit"] == 2 / 3).all() and table["asks"].eq(3).all() and table["invalid"].tolist()[0] == 1
    assert (table["model_revealed"] >= 1 / 3 - 1e-12).all()
    kinds = table[[f"human_model_{k}" for k in probes.MOVE_KINDS]].sum(axis=1)
    assert np.allclose(kinds, 1.0) and table["human_model_hit"].between(0, 1).all()
    # the human model's probability is the published model at the person's held-out fold
    from pipeline import cogmodels

    row, unit = table.iloc[0], units[0]
    fits = human.published_fits()
    fit = fits[(fits["model"] == "GP*-ucb") & (fits["participant"] == unit["participant"])
               & (fits["round"] == unit["round"])].iloc[0]
    start = int(trials[(trials["participant"] == unit["participant"]) & (trials["round"] == unit["round"])
                       & (trials["click"] == 0)]["tile"].iloc[0])
    p = cogmodels.next_choice_probabilities("GP*-ucb", {n: fit[n] for n in ("lambda", "beta", "tau")}, (11, 11),
                                            [start, *unit["tiles"]], unit["observed"])
    assert row["human_model_hit"] == pytest.approx(float(p[row["person_tile"]]))
    summary = probes.next_click_summary(table).set_index("env_class")
    assert summary.loc["all", "states"] == 10 and summary.loc["all", "model_hit"] == pytest.approx(2 / 3)
    assert summary.loc["all", "low"] <= summary.loc["all", "model_minus_human_model"] <= summary.loc["all", "high"]


def test_the_analysis_of_horizon_arms_runs_from_the_command_line(tmp_path, tasks):
    """A horizon probe arm lists each state twice (one per condition); its analysis keys by
    condition. The command line (run as a module) writes the horizon tables."""
    import subprocess
    import sys

    arms = (PLAY.format(name="games", model="fake", task=TWO.name)
            + PROBE.format(name="beliefs", model="fake", task=TWO.name, states="own-play:games", n=5, cut=7)
            + REPLAY.format(name="boards", model="fake", task=TWO.name, states="own-play:games", n=5, cut=7))
    loaded, runs_dir, go = played(tmp_path, arms, fakes.MODELS)
    go("games")
    beliefs, boards = go("beliefs"), go("boards")
    tables = probes.analyse([beliefs], tmp_path / "in-process")
    assert "beliefs_horizon_beliefs.csv" in tables and len(tables["beliefs_horizon_beliefs.csv"]) == 1
    out = tmp_path / "command-line"
    done = subprocess.run([sys.executable, "-m", "pipeline.probes", "--runs", str(boards), "--out", str(out)],
                          cwd=Path(probes.__file__).resolve().parent.parent, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    assert (out / "boards_horizon.csv").exists()


def test_the_next_click_summary_of_no_states_has_its_columns():
    empty = probes.next_click_summary(pd.DataFrame(columns=probes.NEXT_CLICK_COLUMNS))
    assert list(empty.columns) == probes.NEXT_CLICK_SUMMARY_COLUMNS and empty.empty


def test_the_belief_rule_pairs_only_beliefs_and_choices_on_the_same_boards(tmp_path, tasks):
    """State ids number the states of a cell (`<class>_<goal>_s<k>`) whatever the cut, so two
    arms on states from the same play can share ids for different boards. Beliefs judged under
    horizon conditions, or on boards cut after another number of clicks, are not paired with
    the replayed choices of a repeat arm; a plain probe on the same boards is."""
    arms = (PLAY.format(name="games", model="fake", task=TWO.name)
            + PROBE.format(name="beliefs", model="fake", task=TWO.name, states="own-play:games", n=5, cut=7)
            + PROBE.format(name="plain", model="fake", task=TWO.name, states="own-play:games", n=5, cut=5).replace(
                'mode = "horizon"', 'mode = "plain"')
            + PROBE.format(name="later", model="fake", task=TWO.name, states="own-play:games", n=5, cut=6).replace(
                'mode = "horizon"', 'mode = "plain"')
            + REPLAY.format(name="again", model="fake", task=TWO.name, states="own-play:games", n=5, cut=5).replace(
                'mode = "horizon"', 'mode = "repeat"'))
    loaded, runs_dir, go = played(tmp_path, arms, fakes.MODELS)
    go("games")
    folders = [go(name) for name in ("beliefs", "plain", "later", "again")]
    tables = probes.analyse(folders, tmp_path / "tables")
    assert sorted(name for name in tables if name.endswith("_belief_rule.csv")) == ["plain_again_belief_rule.csv"]
    records = {name: run.read_config(folder)["arm"] for name, folder in zip(("beliefs", "plain", "later", "again"), folders)}
    assert probes.same_boards(records["plain"], records["again"])
    assert not probes.same_boards(records["beliefs"], records["again"])  # beliefs under stated round lengths
    assert not probes.same_boards(records["later"], records["again"])  # the same ids, boards cut later


# --------------------------------------------------------------------------------------
# Beliefs and choices on the clicks-left boards
# --------------------------------------------------------------------------------------


def test_horizon_beliefs_and_choices_on_the_same_boards_are_paired_per_condition(tmp_path, tasks):
    arms = (PLAY.format(name="games", model="fake", task=TWO.name)
            + PROBE.format(name="beliefs", model="fake", task=TWO.name, states="own-play:games", n=5, cut=7)
            + REPLAY.format(name="boards", model="fake", task=TWO.name, states="own-play:games", n=5, cut=7)
            + REPLAY.format(name="later", model="fake", task=TWO.name, states="own-play:games", n=5, cut=6))
    loaded, runs_dir, go = played(tmp_path, arms, fakes.MODELS)
    go("games")
    folders = {name: go(name) for name in ("beliefs", "boards", "later")}
    records = {name: run.read_config(folder)["arm"] for name, folder in folders.items()}
    assert probes.same_boards_horizon(records["beliefs"], records["boards"])
    assert not probes.same_boards_horizon(records["beliefs"], records["later"])  # the same ids, boards cut earlier
    assert not probes.same_boards(records["beliefs"], records["boards"])  # the design's pairing stays as it was
    tables = probes.analyse(list(folders.values()), tmp_path / "tables")
    rules = sorted(name for name in tables if "_belief_rule" in name)
    assert rules == ["beliefs_boards_belief_rule_long.csv", "beliefs_boards_belief_rule_short.csv"]
    for condition in probes.HORIZON_CONDITIONS:
        rule = tables[f"beliefs_boards_belief_rule_{condition}.csv"]
        assert len(rule) == 5 and set(rule["condition"]) == {condition}
        assert (rule["n"] == 4).all()  # the four asks of the board in this condition only
    # The boards behind the shared ids are checked on the units: the same ids cut later are other boards.
    with pytest.raises(ValueError, match="different board"):
        probes.check_same_records(probes.arm_units("beliefs", runs_dir, "probes.csv"),
                                  probes.arm_units("later", runs_dir, "replays.csv"))
    assert len(probes.check_same_records(probes.arm_units("beliefs", runs_dir, "probes.csv"),
                                         probes.arm_units("boards", runs_dir, "replays.csv"))) == 5


def horizon_pair(n_states=6, seed=0):
    """A horizon probe table and a horizon replay table on the same boards: per board and
    condition 6 judged tiles, 2 asks of beliefs and 4 choices."""
    rng = np.random.default_rng(seed)
    beliefs, choices = [], []
    for s in range(n_states):
        for condition, left in (("short", 1), ("long", 21)):
            for ask in (1, 2):
                for tile in range(6):
                    estimate = float(rng.uniform(10, 60))
                    beliefs.append({"state": f"s{s}", "env_class": "rough", "n_revealed": 8, "condition": condition,
                                    "clicks_left": left, "ask": ask, "tile": tile, "scale": 70,
                                    "estimate": estimate, "low": estimate - 5, "high": estimate + 5})
            for ask in range(1, 5):
                choices.append({"state": f"s{s}", "env_class": "rough", "n_revealed": 8, "condition": condition,
                                "clicks_left": left, "ask": ask, "tile": int(rng.integers(6)), "valid": True})
    return pd.DataFrame(beliefs), pd.DataFrame(choices)


def test_the_horizon_belief_rule_keeps_the_conditions_apart():
    beliefs, choices = horizon_pair()
    with pytest.raises(ValueError, match="several conditions"):
        probes.belief_table(beliefs)  # averaging over conditions would mix them
    table = probes.belief_table(beliefs, by_condition=True)
    assert len(table) == 6 * 2 * 6 and set(table["condition"]) == {"short", "long"}
    short = probes.horizon_belief_rule(beliefs, choices, "short")
    assert len(short) == 6 and (short["n"] == 4).all() and (short["n_judged"] == 6).all()
    # Changing the long condition's beliefs or choices leaves the short condition's scores alone.
    changed_beliefs = beliefs.assign(estimate=np.where(beliefs["condition"] == "long", 1.0, beliefs["estimate"]))
    changed_choices = choices.assign(tile=np.where(choices["condition"] == "long", 0, choices["tile"]))
    pd.testing.assert_frame_equal(short, probes.horizon_belief_rule(changed_beliefs, changed_choices, "short"))
    with pytest.raises(ValueError, match="cannot be paired"):
        probes._belief_states(table, choices, "short")  # beliefs of both conditions against one
    with pytest.raises(ValueError, match="condition must be one of"):
        probes.horizon_belief_rule(beliefs, choices, "base")


@pytest.mark.parametrize("change, message", [
    (lambda b, c: (b, c.assign(clicks_left=c["clicks_left"].where(c["condition"] != "short", 21))), "clicks_left"),
    (lambda b, c: (b, c.assign(condition=np.where(c["condition"] == "short", "long", c["condition"]),
                               clicks_left=21)), "no board"),
    (lambda b, c: (b, c.assign(n_revealed=9)), "n_revealed"),
    (lambda b, c: (b, c.assign(state="t" + c["state"])), "no board"),
    (lambda b, c: (b, c.assign(condition="base")), "not horizon conditions"),
])
def test_a_pair_on_different_boards_or_with_mixed_conditions_raises(change, message):
    beliefs, choices = change(*horizon_pair())
    with pytest.raises(ValueError, match=message):
        probes.horizon_belief_rule(beliefs, choices, "short")


def test_records_of_different_boards_under_one_id_raise():
    unit = {"id": "a_short", "state": "a", "condition": "short", "env_class": "rough", "goal": "accumulation",
            "source": "human", "participant": 3, "round": 1, "tiles": [1, 2], "observed": [10, 20, 30]}
    other = {**unit, "id": "a_long", "condition": "long"}
    assert probes.check_same_records([unit, other], [other]) == ["a"]
    with pytest.raises(ValueError, match="differs in observed"):
        probes.check_same_records([unit], [{**unit, "observed": [10, 20, 31]}])
    with pytest.raises(ValueError, match="differs in participant"):
        probes.check_same_records([unit], [{**unit, "participant": 4}])
    with pytest.raises(ValueError, match="two different boards"):
        probes.check_same_records([unit, {**other, "tiles": [2, 1]}], [unit])
    with pytest.raises(ValueError, match="share no state"):
        probes.check_same_records([unit], [{**unit, "state": "b"}])
