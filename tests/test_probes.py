"""Belief probes and replays: states, probe tiles, the two arm kinds and the analysis gate."""
import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import fakes
from fakes import ENTRY, SMALL, SMALL_3D, FakeAPI
from pipeline import llm, pilot, probes, prompt, run, verify
from pipeline.task import WU2018, Round, grid_task, make_participant

GOLDEN = json.loads((Path(__file__).parent / "golden_probes.json").read_text())
WIDE = grid_task((30, 30))


@pytest.fixture(autouse=True)
def gate(request, monkeypatch):
    """Most tests start a run folder directly, without a pilot. The pilot gate of `play_run`
    stays in force only for tests with `pilot` or `gate` in their name."""
    if not any(word in request.node.name for word in ("pilot", "gate")):
        monkeypatch.setattr(run, "require_pilot", lambda *args, **kwargs: None)


@pytest.fixture
def tasks(monkeypatch):
    fakes.register_tasks(monkeypatch)


def probe_arm(tmp_path, task="small", states="standard", **changes):
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, fakes.PROBE.format(name="beliefs", task=task, states=states))
    return plan_dir, runs_dir, loaded, dataclasses.replace(loaded.arm("beliefs"), **changes)


def golden_states() -> dict:
    return {f"{spec.name}/{env_class}/{s}": probes.standard_state(spec, env_class, s)
            for spec in (WU2018, SMALL_3D) for env_class in ("rough", "smooth") for s in (0, 1, 2, 30)}


# --------------------------------------------------------------------------------------
# Standard states
# --------------------------------------------------------------------------------------


def test_standard_states_are_pinned():
    assert golden_states() == GOLDEN["standard_states"]


@pytest.mark.parametrize("spec", [WU2018, SMALL, SMALL_3D, WIDE], ids=lambda spec: spec.name)
def test_standard_states_are_a_cluster_and_singles_without_repeats(spec):
    distance = probes.distances(spec.shape)
    for s in range(3 * spec.rounds):
        state = probes.standard_state(spec, "smooth", s)
        assert state == probes.standard_state(spec, "smooth", s)
        plan = make_participant(spec, "smooth", state["participant"])
        start = plan.rounds[state["round"]].start
        revealed = [start, *state["tiles"]]
        n = len(revealed)
        assert n in probes.SIZES and len(set(revealed)) == n
        # A connected group of at least n // 2 clicked tiles exists.
        clicked, groups = set(state["tiles"]), []
        while clicked:
            group, frontier = set(), [clicked.pop()]
            while frontier:
                tile = frontier.pop()
                group.add(tile)
                beside = {t for t in clicked if distance[t, tile] == 1}
                clicked -= beside
                frontier += beside
            groups.append(group)
        assert max(len(group) for group in groups) >= n // 2
        assert len(groups) > 1  # and there are tiles away from it


def test_standard_states_combine_every_round_with_every_size():
    states = [probes.standard_state(WU2018, "rough", s) for s in range(48)]
    first, second = states[:24], states[24:]
    assert {(s["round"], len(s["tiles"]) + 1) for s in first} == {(r, n) for r in range(8) for n in (5, 10, 15)}
    assert {s["participant"] for s in first} == {0} and {s["participant"] for s in second} == {1}
    assert [len(s["tiles"]) + 1 for s in states[:6]] == [5, 10, 15, 5, 10, 15]
    assert probes.standard_state(WU2018, "rough", 3)["tiles"] != probes.standard_state(WU2018, "smooth", 3)["tiles"]


def test_state_sizes_follow_the_task():
    assert probes.state_sizes(WU2018) == (5, 10, 15)
    assert probes.state_sizes(grid_task((4, 4), horizons=(9,), pool_size=12)) == (5,)
    with pytest.raises(ValueError, match="too small for states"):
        probes.state_sizes(grid_task((4, 4), horizons=(3,), pool_size=12))


def test_a_state_is_the_round_replayed(tmp_path, tasks):
    _, runs_dir, _, arm = probe_arm(tmp_path)
    records = probes.arm_states(arm, runs_dir)
    assert [record["id"] for record in records] == [
        f"{cell}_s00{s}" for cell in ("rough_accumulation", "smooth_maximization") for s in range(3)]
    record = records[1]
    state = probes.state_of(arm, record)
    plan = make_participant(SMALL, "rough", 0)
    replay = Round(SMALL, plan.rounds[record["round"]])
    for tile in record["tiles"]:
        replay.choose(tile)
    assert state.round().history == replay.history and state.goal == "accumulation"
    assert state.target() is None and len(state.round().history) == 10
    with pytest.raises(run.ResumeMismatch, match="not the standard state"):
        probes.state_of(arm, {**record, "tiles": record["tiles"][::-1]})
    shuffled = probes.state_of(dataclasses.replace(arm, structure="shuffled"), record)
    assert shuffled.tiles == state.tiles and shuffled.plan.structure == "shuffled"
    assert [o.tile for o in shuffled.round().history] == [o.tile for o in replay.history]


# --------------------------------------------------------------------------------------
# Probe tiles
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("task_name", ["small", "small-3d"])
def test_probe_tiles_fill_the_distance_bins(tmp_path, tasks, task_name):
    _, runs_dir, _, arm = probe_arm(tmp_path, task=task_name, n_states=6, tiles_per_bin=3)
    spec = arm.spec
    distance = probes.distances(spec.shape)
    for record in probes.arm_states(arm, runs_dir):
        state = probes.state_of(arm, record)
        revealed = sorted({o.tile for o in state.round().history})
        judged, attention = probes.probe_tiles(state, 3)
        assert (judged, attention) == probes.probe_tiles(state, 3)
        assert len(attention) == 2 and set(attention) <= set(revealed) and not set(judged) & set(revealed)
        nearest = distance[:, revealed].min(axis=1)
        per_bin = pd.Series([probes.bin_of(int(nearest[t])) for t in judged]).value_counts()
        for low, high, label in probes.BINS:
            members = int(((nearest >= low) & (nearest <= (high or 99))).sum())
            assert per_bin.get(label, 0) == min(3, members)
        first, second = probes.ask_order(state, judged + attention, 1), probes.ask_order(state, judged + attention, 2)
        assert sorted(first) == sorted(second) == sorted(judged + attention) and first != second
    assert [probes.bin_of(d) for d in (0, 1, 2, 3, 4, 5, 6, 40)] == ["0", "1", "2", "3", "4-5", "4-5", "6+", "6+"]


def test_distances_are_manhattan_in_any_dimension():
    d = probes.distances((4, 4, 4))
    assert d.shape == (64, 64) and d[0, 63] == 9 and d[0, 1] == 1 and d[0, 16] == 1 and d[5, 5] == 0
    assert probes.distances((11, 11))[0, 120] == 20


# --------------------------------------------------------------------------------------
# Transplants
# --------------------------------------------------------------------------------------


def test_transplant_target_is_defined_by_distance_to_the_last_tile():
    shape = (5, 5)
    revealed = [0, 1, 12, 24, 6]  # the last click is tile 6 = (2, 2) in the prompt's coordinates
    assert probes.transplant_target(shape, revealed, "near") == 1  # distance 1; tile 0 is at 2
    assert probes.transplant_target(shape, revealed, "far") == 24
    # Ties go to the lowest tile index; a tile enclosed by revealed tiles is no candidate.
    assert probes.transplant_target(shape, [5, 7, 6], "near") == 5
    enclosed = [0, 1, 5, 24]
    assert probes.transplant_target(shape, enclosed, "near") == 1  # tile 0 has no unrevealed neighbour
    with pytest.raises(ValueError, match="no revealed tile"):
        probes.transplant_target(shape, [3], "near")


def test_transplant_replaces_the_points_of_one_tile(tmp_path, tasks):
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, fakes.REPLAY.format(
        name="again", task="small", states="standard", mode="transplant"))
    arm = loaded.arm("again")
    units = probes.Replay.units(arm, runs_dir)
    assert len(units) == 2 * 3 * 5 and [u["condition"] for u in units[:5]] == list(probes.CONDITIONS)
    assert units[1]["id"] == "rough_accumulation_s000_high-near" and units[1]["state"] == "rough_accumulation_s000"
    base, high, low = (probes.state_of(arm, units[i]) for i in (5, 8, 9))  # state 1: base, high-far, low-far
    plain, raised, lowered = base.round(), high.round(), low.round()
    target = high.target()
    assert target == low.target() == probes.transplant_target(SMALL.shape, [o.tile for o in plain.history], "far")
    scale = plain.plan.scale
    for before, up, down in zip(plain.history, raised.history, lowered.history):
        if before.tile == target:
            assert (up.z, up.shown, down.z, down.shown) == (100, scale + 5, 0, 5)
        else:
            assert before == up == down
    text = prompt.render_state(raised, "accumulation")
    assert f"{prompt.to_text(target, SMALL.shape)} -> {scale + 5} points" in text
    assert f"Current Score: {sum(o.shown for o in raised.history)}" in text
    assert prompt.render_state(plain, "accumulation") != text


# --------------------------------------------------------------------------------------
# The analysis gate: known beliefs must be recognised
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """Probe tables of three responders with known beliefs on 12 standard states per class."""
    tmp_path = tmp_path_factory.mktemp("synthetic")
    _, runs_dir, loaded = fakes.experiment(tmp_path, fakes.PROBE.format(name="beliefs", task="wu2018", states="standard"))
    arm = dataclasses.replace(loaded.arm("beliefs"), n_states=12, asks=1, tiles_per_bin=4,
                              cells=(("rough", "accumulation"), ("smooth", "accumulation")))
    tables = {name: probes.synthetic_tables(
        arm, lambda state, round_state, tiles, name=name: probes.synthetic_reply(name, state, round_state, tiles),
        runs_dir) for name in probes.RESPONDERS}
    tables["gp-short"] = probes.synthetic_tables(
        arm, lambda state, round_state, tiles: probes.synthetic_reply("gp", state, round_state, tiles, lam=0.5), runs_dir)
    return tables


@pytest.mark.parametrize("responder", probes.RESPONDERS)
def test_each_responder_is_closest_to_its_own_reference(synthetic, responder):
    table = synthetic[responder]["probes.csv"]
    assert list(table.columns) == probes.PROBE_COLUMNS
    assert table["state"].nunique() == 24 and table["estimate"].notna().all()
    assert table.groupby("state").size().max() == 5 * 4 + 2  # fewer where the grid has no far tiles
    far = probes.reference_distances(table)
    assert min(far, key=far.get) == responder and far[responder] < 0.01
    assert all(value > 3 for name, value in far.items() if name != responder)
    by_bin = probes.errors(table)
    assert by_bin["bin"].tolist() == [*probes.BIN_LABELS, "all"]
    assert np.allclose(by_bin["model"], by_bin[responder], atol=0.01)
    assert by_bin.iloc[-1]["gp"] < by_bin.iloc[-1]["nearest"] and by_bin.iloc[-1]["gp"] < by_bin.iloc[-1]["mean"]


def test_gradient_separates_the_three_beliefs(synthetic):
    gp, nearest, mean = (probes.gradient(synthetic[name]["probes.csv"], n_boot=200) for name in probes.RESPONDERS)
    assert gp["bin"].tolist() == list(probes.BIN_LABELS)
    assert np.allclose(nearest["slope"], 1.0, atol=1e-3) and np.allclose(mean["slope"], 0.0, atol=1e-3)
    assert np.allclose(nearest[["low", "high"]], 1.0, atol=1e-3)
    slopes = gp["slope"].tolist()
    assert slopes == sorted(slopes, reverse=True) and slopes[0] > 0.6
    # Far from every revealed tile a GP answers its prior mean, the middle of the round's
    # scale, not the mean of the state. A responder that answers the prior mean everywhere
    # has a slope above 0 (answer and nearest value are both taken relative to the state
    # mean), and that is the value the GP's gradient falls to: its floor is this, not 0.
    table = synthetic["gp"]["probes.csv"]
    prior = table.assign(estimate=table["scale"] / 2 + 5)
    far = probes.judged(table)[lambda rows: rows["bin"].astype(str) == probes.BIN_LABELS[-1]]
    # The tolerances (4 points, 0.05) are set on the standard states of the task's seeding;
    # a GP is near, not exactly at, its prior mean 6 or more tiles from the nearest revealed one.
    assert ((far["estimate"] - (far["scale"] / 2 + 5)).abs() < 4).all()
    floor = probes.gradient(prior, n_boot=20)["slope"].tolist()
    assert slopes[-1] == pytest.approx(floor[-1], abs=0.05) and slopes[0] > floor[0] + 0.4
    assert gp.iloc[0]["low"] > gp.iloc[-1]["high"]  # the decline from distance 1 to 6+ is beyond resampling noise
    assert (gp["low"] <= gp["slope"]).all() and (gp["slope"] <= gp["high"]).all()
    assert (gp.iloc[0]["high"] < 1.0) and (gp.iloc[0]["low"] > 0.0)  # neither a copier nor a mean predictor
    assert (gp["n_states"] <= 24).all() and gp.iloc[0]["n"] == 24 * 4 and gp.iloc[-1]["n"] < 24 * 4
    short = probes.gradient(synthetic["gp-short"]["probes.csv"], n_boot=50)
    assert short.iloc[1]["slope"] < gp.iloc[1]["slope"]  # a shorter length-scale: a steeper decline
    assert np.allclose(short["slope"].iloc[1:], floor[1:], atol=0.03)  # at the floor from distance 2 on


def test_fitted_length_scale_recovers_the_responder(synthetic):
    tables = synthetic["gp"]
    table, states = tables["probes.csv"], tables["probe_states.csv"]
    for env_class, lam in WU2018.classes.items():
        best, curve = probes.fit_length_scale(table[table["env_class"] == env_class], states, WU2018)
        assert best == lam and len(curve) == 41 and curve["sse"].min() < 1.0
    short = synthetic["gp-short"]
    assert probes.fit_length_scale(short["probes.csv"], short["probe_states.csv"], WU2018)[0] == 0.5
    flat = synthetic["mean"]
    _, curve = probes.fit_length_scale(flat["probes.csv"], flat["probe_states.csv"], WU2018, lambdas=[0.5, 1, 2])
    assert curve["lambda"].tolist() == [0.5, 1.0, 2.0] and curve["sse"].min() > 1000  # no GP fits a flat belief


def test_ranges_and_attention(synthetic):
    gp = probes.ranges(synthetic["gp"]["probes.csv"])
    nearest = probes.ranges(synthetic["nearest"]["probes.csv"])
    assert gp["bin"].tolist() == [*probes.BIN_LABELS, "all"]
    assert np.allclose(nearest["width"], 20.0, atol=0.01)
    assert gp["width"].iloc[:5].is_monotonic_increasing  # less certain further away
    assert (gp["coverage"] >= nearest["coverage"]).all() and 0.2 < nearest.iloc[-1]["coverage"] < 0.8
    assert probes.attention(synthetic["gp"]["probes.csv"]) == {"n": 48, "accuracy": 1.0}
    assert probes.attention(synthetic["nearest"]["probes.csv"])["accuracy"] == 1.0
    assert probes.attention(synthetic["mean"]["probes.csv"])["accuracy"] < 0.5


def test_analysis_ignores_missing_estimates_and_attention_rows(synthetic):
    table = synthetic["nearest"]["probes.csv"].copy()
    table.loc[table.index[::3], ["estimate", "low", "high"]] = np.nan
    assert len(probes.judged(table)) < len(probes.judged(synthetic["nearest"]["probes.csv"]))
    assert not probes.judged(table)["is_attention_check"].any()
    assert np.allclose(probes.gradient(table, n_boot=20)["slope"], 1.0, atol=1e-3)
    assert probes.attention(table)["accuracy"] < 1.0  # a missing estimate is a wrong answer


def test_probe_rows_describe_each_tile(synthetic):
    table, states = synthetic["gp"]["probes.csv"], synthetic["gp"]["probe_states.csv"]
    assert list(states.columns) == probes.STATE_COLUMNS
    one = table[table["state"] == "smooth_accumulation_s001"]
    observed = states[states["state"] == "smooth_accumulation_s001"]
    assert len(observed) == 10 == one["n_revealed"].iloc[0]
    assert one["state_mean"].iloc[0] == pytest.approx(observed["shown"].mean(), abs=1e-3)
    plan = make_participant(WU2018, "smooth", 0)
    landscape = plan.rounds[1].landscape
    distance = probes.distances((11, 11))
    for row in one.itertuples():
        nearest = distance[row.tile, observed["tile"].to_numpy()]
        assert row.distance == nearest.min() and row.bin == probes.bin_of(row.distance)
        assert row.nearest_value == pytest.approx(observed["shown"].to_numpy()[nearest == nearest.min()].mean(), abs=1e-3)
        assert row.true_value == pytest.approx(100 * landscape.flat[row.tile], abs=1e-3)
        assert row.true_shown == pytest.approx(landscape.flat[row.tile] * row.scale + 5, abs=1e-3)
        assert row.is_attention_check == (row.distance == 0)
    assert one["is_attention_check"].sum() == 2


def test_synthetic_replies_use_the_reply_format(tmp_path, tasks):
    _, runs_dir, _, arm = probe_arm(tmp_path)
    state = probes.state_of(arm, probes.arm_states(arm, runs_dir)[0])
    tiles = [0, 7, 20]
    for name in probes.RESPONDERS:
        text = probes.synthetic_reply(name, state, state.round(), tiles)
        parsed = prompt.parse_probe(text, SMALL.shape, tiles)
        assert parsed.strict and all(e.low <= e.estimate <= e.high for e in parsed.estimates.values())
    with pytest.raises(ValueError, match="unknown responder"):
        probes.synthetic_reply("clairvoyant", state, state.round(), tiles)


# --------------------------------------------------------------------------------------
# Probe and replay arms against the fake API
# --------------------------------------------------------------------------------------


def copy_nearest(prefix, state):
    """Answers a probe with the points of the first revealed tile for every listed tile, and
    leaves out the last listed tile."""
    if "\nTiles:\n" not in state:
        return None
    points = fakes.history_of(state)[0][1]
    return "\n".join(f"{tile}: {points}, {points - 5}, {points + 5}" for tile in fakes.listed_tiles(state)[:-1])


@pytest.mark.parametrize("task_name, spec", [("small", SMALL), ("small-3d", SMALL_3D)])
def test_probe_arm_end_to_end(tmp_path, tasks, task_name, spec):
    plan_dir, runs_dir, loaded, _ = probe_arm(tmp_path, task=task_name)
    arm = loaded.arm("beliefs")
    api = FakeAPI(spec.shape)  # the pilot state gets an estimate for every tile
    with pytest.raises(llm.FatalAPIError, match="no passed pilot"):
        run.run_arm("beliefs", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    pilot_dir, record = pilot.run_pilot("beliefs", plan=loaded, client=api.client(), entry=ENTRY,
                                        runs_dir=runs_dir, plan_dir=plan_dir)
    assert record["ok"] and record["unit"] == "rough_accumulation_s000"
    assert record["checks"]["valid"]["detail"] == "2 of 2 replies could be read" and record["checks"]["form"]["ok"]
    api.reply = copy_nearest
    assert record["checks"]["states"]["detail"] == "2 distinct questions asked, 2 expected"
    assert record["estimate"]["calls"] == 2 * 3 * 2 and record["estimate"]["output_tokens"] == 12 * 12
    run_dir = run.run_arm("beliefs", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert api.answered == 12

    config = run.read_config(run_dir)
    assert [unit["id"] for unit in config["units"]] == [
        "rough_accumulation_s001", "rough_accumulation_s002", "smooth_maximization_s000",
        "smooth_maximization_s001", "smooth_maximization_s002"]  # the pilot state counts as data
    assert {p.name for p in run_dir.iterdir()} == {"config.json", "prefixes", "calls", "landscapes.npz",
                                                    "probes.csv", "probe_states.csv", "summary.json", "lock"}
    table = pd.read_csv(run_dir / "probes.csv")
    states = pd.read_csv(run_dir / "probe_states.csv")
    assert list(table.columns) == probes.PROBE_COLUMNS and (table["shape"] == run.shape_text(spec.shape)).all()
    assert table["state"].nunique() == 5 and set(table["ask"]) == {1, 2}
    assert states.groupby("state").size().tolist() == [10, 15, 5, 10, 15]
    # Every ask lists the same tiles; the one the fake API left out has no estimate.
    for _, rows in table.groupby("state"):
        first, second = rows[rows["ask"] == 1], rows[rows["ask"] == 2]
        assert sorted(first["tile"]) == sorted(second["tile"]) and first["tile"].tolist() != second["tile"].tolist()
        assert first["estimate"].isna().sum() == 1 and pd.isna(first["estimate"].iloc[-1])
        assert first["is_attention_check"].sum() == 2
    answered = table[table["estimate"].notna()]
    first_shown = states[states["click"] == 0].set_index("state")["shown"]
    assert (answered["estimate"] == answered["state"].map(first_shown)).all()
    assert (answered["high"] - answered["low"] == 10).all()

    calls = run.run_calls(run_dir)
    assert len(calls) == 10 and {c["kind"] for c in calls} == {"probe"} and {c["attempt"] for c in calls} == {1, 2}
    line = calls[0]
    assert line["click"] == 10 and set(line["parse"]) == {"estimates", "missing", "strict"}
    assert len(line["parse"]["missing"]) == 1 and not line["parse"]["strict"]
    text = line["request"]["messages"][0]["content"][1]["text"]
    assert "Do not click a tile now." in text and len(fakes.listed_tiles(text)) == len(line["parse"]["estimates"]) + 1
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["rows"] == {"probes.csv": len(table), "probe_states.csv": 55} and summary["calls"] == 10
    assert "invalid_share" not in summary
    assert probes.gradient(table, n_boot=10)["n"].sum() == len(probes.judged(table))


def test_a_probe_pilot_with_incomplete_replies_does_not_pass(tmp_path, tasks):
    plan_dir, runs_dir, loaded, _ = probe_arm(tmp_path)
    _, record = pilot.run_pilot("beliefs", plan=loaded, client=FakeAPI(SMALL.shape, reply=copy_nearest).client(),
                                entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    assert not record["ok"] and record["checks"]["valid"]["detail"] == "0 of 2 replies could be read"
    assert not record["checks"]["form"]["ok"] and "rounds" not in record["checks"]


def test_interrupted_probe_run_resumes_to_identical_tables(tmp_path, tasks):
    plan_dir, runs_dir, loaded, _ = probe_arm(tmp_path)
    arm, model = loaded.arm("beliefs"), loaded.models["fake"]
    whole = run.start_arm_run(arm, model, ENTRY, runs_dir=runs_dir, plan_dir=plan_dir, tag="whole")
    run.play_run(whole, plan=loaded, client=FakeAPI(SMALL.shape).client())
    api = FakeAPI(SMALL.shape, fail_after=5)
    cut = run.start_arm_run(arm, model, ENTRY, runs_dir=tmp_path, plan_dir=plan_dir, tag="cut")
    with pytest.raises(llm.FatalAPIError, match="HTTP 402"):
        run.play_run(cut, plan=loaded, client=api.client())
    assert not (cut / "probes.csv").exists()
    api.fail_after = None
    run.play_run(cut, plan=loaded, client=api.client())
    assert api.answered == 12
    for name in ("probes.csv", "probe_states.csv"):
        assert (cut / name).read_bytes() == (whole / name).read_bytes()


@pytest.mark.parametrize("mode, conditions", [("repeat", ["base"]), ("transplant", list(probes.CONDITIONS))])
def test_replay_arm_end_to_end(tmp_path, tasks, mode, conditions):
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, fakes.REPLAY.format(
        name="again", task="small", states="standard", mode=mode))

    def sometimes_invalid(prefix, state):
        return "I cannot decide." if "Number of clicks left: 10" in state and "Current Score" in state else None

    api = FakeAPI(SMALL.shape)
    pilot.run_pilot("again", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    api.reply = sometimes_invalid
    run_dir = run.run_arm("again", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    table = pd.read_csv(run_dir / "replays.csv")
    assert list(table.columns) == probes.REPLAY_COLUMNS
    assert len(table) == 6 * len(conditions) * 3 and api.answered == len(table) + 3  # the pilot does not count
    assert table["state"].nunique() == 6 and sorted(table["condition"].unique()) == sorted(conditions)
    assert (table.groupby(["state", "condition"])["ask"].apply(list).map(lambda asks: asks == [1, 2, 3])).all()
    # The same question gets the same reply from this fake API, so the asks of a unit agree.
    assert (table.groupby(["state", "condition"])["tile"].nunique(dropna=False) == 1).all()
    invalid = table[~table["valid"]]
    assert len(invalid) == 3 * len(conditions) and set(invalid["state"]) == {"rough_accumulation_s000"}
    assert invalid["tile"].isna().all() and (invalid["reason"] == "no_answer").all()
    assert (table[table["condition"] == "base"]["target"].isna()).all()
    if mode == "transplant":
        moved = table[table["condition"] != "base"]
        assert moved["target"].notna().all() and moved[moved["valid"]]["distance_to_target"].notna().all()
        near = moved[moved["condition"] == "high-near"].groupby("state")["target"].first()
        low = moved[moved["condition"] == "low-near"].groupby("state")["target"].first()
        assert near.equals(low)
        # The transplanted state is a different question: the request differs from the base.
        texts = {c["unit"]: c["request"]["messages"][0]["content"][1]["text"] for c in run.run_calls(run_dir)}
        assert texts["smooth_maximization_s000_base"] != texts["smooth_maximization_s000_high-far"]
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["invalid_share"] == pytest.approx(len(invalid) / len(table), abs=1e-4)
    assert {c["kind"] for c in run.run_calls(run_dir)} == {"replay"}


def test_states_from_the_models_own_play(tmp_path, tasks):
    arms = (fakes.PLAY.format(name="main", task="small")
            + fakes.PROBE.format(name="beliefs", task="small", states="own-play:main"))
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, arms)
    api = FakeAPI(SMALL.shape)
    with pytest.raises(FileNotFoundError, match="arm main has no finished run"):
        probes.arm_states(loaded.arm("beliefs"), runs_dir)
    pilot.run_pilot("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    run.run_arm("main", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    trials = run.load_arm_trials("main", runs_dir)

    arm = loaded.arm("beliefs")
    records = probes.arm_states(arm, runs_dir)
    assert records == probes.arm_states(arm, runs_dir) and len(records) == 6
    assert [len(r["tiles"]) + 1 for r in records] == [5, 10, 15, 5, 10, 15]
    assert len({(r["env_class"], r["participant"], r["round"]) for r in records}) == 6
    for record in records:
        played = trials[(trials["env_class"] == record["env_class"]) & (trials["goal"] == record["goal"])
                        & (trials["participant"] == record["participant"]) & (trials["round"] == record["round"])]
        assert played["tile"].tolist()[1:len(record["tiles"]) + 1] == record["tiles"]
        state = probes.state_of(arm, record)
        assert [o.shown for o in state.round().history] == played["shown"].tolist()[:len(record["tiles"]) + 1]
    with pytest.raises(ValueError, match="fewer than the 99 states"):
        probes.arm_states(dataclasses.replace(arm, n_states=99), runs_dir)

    pilot.run_pilot("beliefs", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    run_dir = run.run_arm("beliefs", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    table = pd.read_csv(run_dir / "probes.csv")
    assert (table["source"] == "own-play:main").all() and table["state"].nunique() == 5
    assert run.read_config(run_dir)["units"][0]["tiles"] == records[1]["tiles"]


# --------------------------------------------------------------------------------------
# Human-state replays
# --------------------------------------------------------------------------------------


def human_arm(tmp_path, n_states=5):
    text = fakes.REPLAY.format(name="again", task="wu2018", states="human", mode="repeat")
    text = text.replace("n_states = 3", f"n_states = {n_states}").replace(
        '["rough/accumulation", "smooth/maximization"]', '["rough/accumulation", "smooth/maximization", "smooth/accumulation"]')
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, text)
    return plan_dir, runs_dir, loaded, loaded.arm("again")


def person_next_tile(record):
    """The tile the person clicked after the state of a human-state record."""
    from pipeline import human

    trials = human.load_wu2018()
    rows = trials[(trials["participant"] == record["participant"]) & (trials["round"] == record["round"])]
    return int(rows.sort_values("click")["tile"].tolist()[len(record["tiles"]) + 1])


def test_human_states_are_the_exact_histories_of_human_decisions(tmp_path):
    from pipeline import human

    _, runs_dir, _, arm = human_arm(tmp_path, n_states=40)
    records = probes.arm_states(arm, runs_dir)
    assert records == probes.arm_states(arm, runs_dir) and len(records) == 3 * 40
    trials = human.load_wu2018()
    assert len({(record["env_class"], record["participant"], record["round"]) for record in records}) == len(records)
    for record in records[::7]:
        rows = trials[(trials["participant"] == record["participant"]) & (trials["round"] == record["round"])]
        rows = rows.sort_values("click")
        assert set(rows["env_class"]) == {record["env_class"]} and set(rows["goal"]) == {record["goal"]}
        clicks = len(record["tiles"])
        assert clicks in (4, 9, 14)  # cut so that 5, 10 or 15 tiles are revealed, in turn
        assert record["tiles"] == rows["tile"].tolist()[1:1 + clicks]
        assert record["observed"] == rows["z"].tolist()[:1 + clicks]
        state = probes.state_of(arm, record)
        history = state.round().history
        # The points are the ones the participant saw, not newly drawn ones.
        assert [(o.tile, o.z, o.shown) for o in history] == list(zip(rows["tile"], rows["z"], rows["shown"]))[:1 + clicks]
        assert state.round().clicks_left == rows["horizon"].iloc[0] - clicks
        assert state.plan.human_participant == record["participant"] and len(state.plan.examples) == 0
        text = prompt.render_state(state.round(), record["goal"])
        assert fakes.history_of(text) == [(prompt.to_text(t, WU2018.shape), int(s)) for t, s in
                                           zip(rows["tile"].tolist()[:1 + clicks], rows["shown"].tolist()[:1 + clicks])]
    assert len({record["participant"] for record in records}) > 30
    with pytest.raises(ValueError, match="fewer than the 99999 states"):
        probes.arm_states(dataclasses.replace(arm, n_states=99999), runs_dir)
    changed = {**records[0], "tiles": [*records[0]["tiles"][:-1], records[0]["tiles"][-1] ^ 1]}
    with pytest.raises(run.ResumeMismatch, match="not the recorded history of human participant"):
        probes.state_of(arm, changed)


def test_human_state_replay_arm_end_to_end(tmp_path):
    plan_dir, runs_dir, loaded, arm = human_arm(tmp_path)
    records = {record["id"]: record for record in probes.arm_states(arm, runs_dir)}

    def like_the_human(prefix, state):
        """Chooses the person's next tile in every second state, some other tile elsewhere."""
        for record in records.values():
            text = prompt.render_state(probes.state_of(arm, record).round(), record["goal"])
            if text == state and int(record["id"][-1]) % 2 == 0:
                return "ANSWER: " + prompt.to_text(person_next_tile(record), WU2018.shape)
        return None

    api = FakeAPI(WU2018.shape, reply=like_the_human)
    pilot.run_pilot("again", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    run_dir = run.run_arm("again", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    table = pd.read_csv(run_dir / "replays.csv")
    assert list(table.columns) == probes.REPLAY_COLUMNS and len(table) == 15 * 3
    assert (table["source"] == "human").all() and (table["condition"] == "base").all()
    for row in table.itertuples():
        assert row.n_revealed == len(records[row.state]["tiles"]) + 1
    assert not (run_dir / "replay_states.csv").exists()  # a state table is written for transplants only
    assert verify.verify(run_dir).ok
    assert set(np.load(run_dir / "landscapes.npz").files) == {"rough", "smooth"}

    units = run.read_config(run_dir)["units"]
    clicks = probes.human_next_click(table, units)
    assert len(clicks) == 15 and (clicks["asks"] == 3).all()
    assert all(clicks.set_index("state").loc[state, "person_tile"] == person_next_tile(record)
               for state, record in records.items())
    even = clicks["state"].str[-1].astype(int) % 2 == 0
    assert (clicks[even]["model_hit"] == 1.0).all() and clicks[~even]["model_hit"].mean() < 0.5
    assert clicks["human_model_hit"].between(0, 1).all()

    # The command line writes the tables of the arm, the next click among them.
    out = tmp_path / "results"
    probes.main(["--runs", str(run_dir), "--out", str(out)])
    assert {p.name for p in out.iterdir()} == {"again_choice_distribution.csv", "again_ceiling.csv",
                                               "again_next_click.csv", "again_next_click_summary.csv"}
    pd.testing.assert_frame_equal(pd.read_csv(out / "again_next_click.csv"),
                                  probes.human_next_click(table, probes.arm_units("again", runs_dir, "replays.csv")),
                                  check_dtype=False)


# --------------------------------------------------------------------------------------
# Analysis of replays
# --------------------------------------------------------------------------------------


def replay_table(choices: dict, shape="11x11") -> pd.DataFrame:
    """A replays table from `{(state, condition[, target]): [tile or None, ...]}`; the target
    is set where the key gives one."""
    rows = []
    for (state, condition, *target), tiles in choices.items():
        for ask, tile in enumerate(tiles, start=1):
            rows.append({"state": state, "condition": condition, "ask": ask, "tile": tile, "valid": tile is not None,
                         "shape": shape, "target": target[0] if target else None})
    frame = pd.DataFrame(rows)
    for column in ("tile", "target"):
        frame[column] = frame[column].astype("Int64")
    return frame


def test_choice_distribution_counts_valid_asks():
    table = replay_table({("a", "base"): [3, 3, 7, None], ("a", "high-near"): [9, 9], ("b", "base"): [None, None]})
    distribution = probes.choice_distribution(table)
    assert distribution.to_dict("records") == [
        {"state": "a", "condition": "base", "tile": 3, "n": 2, "share": 2 / 3, "asks": 4, "invalid": 1},
        {"state": "a", "condition": "base", "tile": 7, "n": 1, "share": 1 / 3, "asks": 4, "invalid": 1},
        {"state": "a", "condition": "high-near", "tile": 9, "n": 2, "share": 1.0, "asks": 2, "invalid": 0},
    ]


def test_replay_ceiling_is_not_biased_upward_by_scoring_the_asks_twice():
    rng = np.random.default_rng(1)
    truth = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.05])  # the true choice distribution of every state
    entropy = -float((truth * np.log(truth)).sum())
    choices = {(f"s{i}", "base"): [int(t) for t in rng.choice(6, size=8, p=truth)] for i in range(600)}
    ceiling = probes.replay_ceiling(replay_table(choices))
    summary = probes.summarise_ceiling(ceiling)
    assert summary["n_states"] == 600 and (ceiling["n"] == 8).all()
    # With 8 asks the frequencies of the asks score themselves well above the true ceiling;
    # the corrected estimate is close to it, and the held-out score lies below it.
    assert summary["ll_plugin"] > -entropy + 0.2
    assert abs(summary["ll_corrected"] + entropy) < 0.08
    assert summary["ll_held_out"] < -entropy - 0.2
    assert (ceiling["ll_held_out"] <= ceiling["ll_plugin"]).all() and (ceiling["ll_corrected"] <= 0).all()
    assert summary["r2_corrected"] == pytest.approx(1 + summary["ll_corrected"] / np.log(121))
    # Reported as an interval with the spread of the choices: here it holds the true value.
    assert (summary["ll_low"], summary["ll_high"]) == (summary["ll_held_out"], summary["ll_corrected"])
    assert (summary["r2_low"], summary["r2_high"]) == (summary["r2_held_out"], summary["r2_corrected"])
    assert summary["ll_low"] < -entropy < summary["ll_high"] + 0.08 and summary["n"] == 8 and 3 < summary["k"] < 5
    # Choices spread over many tiles: with 8 asks even the corrected value is far too high, and
    # the interval and the number of distinct tiles say so.
    flat = {(f"s{i}", "base"): [int(t) for t in rng.choice(20, size=8)] for i in range(600)}
    spread = probes.summarise_ceiling(probes.replay_ceiling(replay_table(flat)))
    assert spread["ll_high"] > -np.log(20) + 0.15 and spread["ll_low"] < -np.log(20) - 1.0 and spread["k"] > 6
    assert spread["ll_high"] - spread["ll_low"] > 2 * (summary["ll_high"] - summary["ll_low"]) > 0
    # More asks: all three close in on the ceiling.
    many = {(f"s{i}", "base"): [int(t) for t in rng.choice(6, size=400, p=truth)] for i in range(40)}
    summary = probes.summarise_ceiling(probes.replay_ceiling(replay_table(many)))
    assert all(abs(summary[name] + entropy) < 0.05 for name in ("ll_plugin", "ll_corrected", "ll_held_out"))


def test_replay_ceiling_at_its_ends():
    table = replay_table({("always", "base"): [4] * 6, ("never", "base"): [1, 2, 3, 4, 5, 6],
                          ("once", "base"): [4, None, None], ("other", "high-near"): [1, 1, 1]})
    ceiling = probes.replay_ceiling(table).set_index("state")
    assert list(ceiling.index) == ["always", "never"]  # one valid ask, or no base condition: no estimate
    assert ceiling.loc["always", ["ll_plugin", "ll_corrected", "r2_corrected"]].tolist() == [0.0, 0.0, 1.0]
    assert -0.1 < ceiling.loc["always", "ll_held_out"] < 0
    assert ceiling.loc["never", "ll_plugin"] == pytest.approx(-np.log(6))
    assert ceiling.loc["never", "ll_held_out"] == pytest.approx(np.log((0.5 / 121) / 5.5))  # unseen until held out
    assert ceiling.loc["never", "r2_held_out"] < 0 < ceiling.loc["never", "r2_plugin"]


def test_transplant_effects_measure_moves_towards_the_changed_tile(tmp_path, tasks):
    # On a 6 x 6 grid: tiles 14 and 15 are revealed, tile 14 is the changed tile; its
    # unrevealed neighbours are 8, 13 and 20 (15 is revealed).
    states = pd.DataFrame({"state": ["s"] * 2 + ["t"] * 2, "tile": [14, 15, 14, 15]})
    follows = {("s", "base"): [0, 8, 30, 31], ("s", "high-near", 14): [8, 13, 20, 14], ("s", "low-near", 14): [0, 30, 31, 15],
               ("s", "high-far", 15): [16, 16, 16, 16], ("s", "low-far", 15): [16, 0, 0, None],
               ("t", "base"): [0, 0, 0, 0], ("t", "high-near", 14): [0, 0, 0, 0], ("t", "low-near", 14): [0, 0, 0, 0]}
    effects = probes.transplant_effects(replay_table(follows, shape="6x6"), states)
    near = effects[(effects["state"] == "s") & (effects["where"] == "near")].iloc[0]
    assert (near["target"], near["n_neighbours"]) == (14, 3)
    assert (near["neighbour_base"], near["neighbour_high"], near["neighbour_low"]) == (0.25, 0.75, 0.0)
    assert (near["target_base"], near["target_high"], near["target_low"]) == (0.0, 0.25, 0.0)
    far = effects[(effects["state"] == "s") & (effects["where"] == "far")].iloc[0]
    assert (far["target"], far["n_neighbours"], far["neighbour_high"], far["n_low"]) == (15, 3, 1.0, 3)
    assert far["neighbour_low"] == pytest.approx(1 / 3)
    assert len(effects) == 3  # state t has no far condition
    summary = probes.summarise_transplants(effects, n_boot=200).set_index(["where", "measure", "contrast"])
    assert summary.loc[("near", "neighbour", "high-low"), ["n_states", "mean"]].tolist() == [2, 0.375]
    assert summary.loc[("near", "neighbour", "high-low"), "low"] <= 0.375 <= summary.loc[("near", "neighbour", "high-low"), "high"]
    assert summary.loc[("far", "neighbour", "high-low"), "mean"] == pytest.approx(2 / 3)
    assert summary.loc[("near", "target", "high-base"), "mean"] == 0.125

    # The tables of a transplant arm fit together: the changed tile is revealed, its counted neighbours are not.
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, fakes.REPLAY.format(
        name="again", task="small", states="standard", mode="transplant"))
    arm = loaded.arm("again")
    run_dir = run.start_arm_run(arm, loaded.models["fake"], ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    run.play_run(run_dir, plan=loaded, client=FakeAPI(SMALL.shape).client())
    table, stored = pd.read_csv(run_dir / "replays.csv"), pd.read_csv(run_dir / "replay_states.csv")
    assert stored["state"].nunique() == 6 and (stored.groupby("state").size() == table.groupby("state")["n_revealed"].first()).all()
    effects = probes.transplant_effects(table, stored)
    assert len(effects) == 12 and (effects["n_neighbours"] >= 1).all() and (effects["n_high"] == 3).all()
    for row in effects.itertuples():
        assert row.target in set(stored[stored["state"] == row.state]["tile"])
    out = tmp_path / "results"
    written = probes.analyse([run_dir], out)
    assert set(written) == {"again_choice_distribution.csv", "again_ceiling.csv", "again_transplant.csv",
                            "again_transplant_summary.csv"} == {p.name for p in out.iterdir()}
    with pytest.raises(ValueError, match="is not a run folder of a probe or replay arm"):
        probes.analyse([run.start_reference_run("random", SMALL, ["rough"], ["accumulation"], "structured", 1,
                                                runs_dir=runs_dir)], out)


# --------------------------------------------------------------------------------------
# Do choices follow beliefs?
# --------------------------------------------------------------------------------------


def believer(follows: bool, n_states=24, n_judged=12, asks=30, seed=0):
    """Probe and replay tables of a synthetic responder with stated beliefs about `n_judged`
    tiles per state. If `follows`, its choices are drawn from the belief rule with weights
    (8, 2) on a 0-1 scale; if not, uniformly from the judged tiles. A tenth of all choices
    go to a tile that was not judged."""
    rng = np.random.default_rng(seed)
    probe_rows, choices = [], {}
    for s in range(n_states):
        scale = int(rng.integers(60, 81))
        estimates, widths = rng.uniform(0.1, 0.9, n_judged), rng.uniform(0.05, 0.4, n_judged)
        for tile in range(n_judged):
            for ask in (1, 2):  # two asks with the same answer
                probe_rows.append({"state": f"s{s}", "tile": tile, "ask": ask, "scale": scale,
                                   "estimate": estimates[tile] * scale, "low": (estimates[tile] - widths[tile] / 2) * scale,
                                   "high": (estimates[tile] + widths[tile] / 2) * scale})
        p = probes.belief_choice_probabilities(estimates, widths, (8.0, 2.0)) if follows else np.full(n_judged, 1 / n_judged)
        chosen = [int(t) for t in rng.choice(n_judged, size=asks, p=p)]
        choices[(f"s{s}", "base")] = [100 if rng.random() < 0.1 else tile for tile in chosen]
    return pd.DataFrame(probe_rows), replay_table(choices)


def test_belief_rule_probabilities():
    p = probes.belief_choice_probabilities([0.2, 0.8, 0.5], [0.1, 0.1, 0.4], (0.0, 0.0))
    assert np.allclose(p, 1 / 3)
    p = probes.belief_choice_probabilities([0.2, 0.8, 0.5], [0.1, 0.1, 0.4], (5.0, 0.0))
    assert p.argmax() == 1 and p.sum() == pytest.approx(1) and p[1] / p[0] == pytest.approx(np.exp(3.0))
    p = probes.belief_choice_probabilities([0.5, 0.5], [0.1, 0.4], (5.0, -10.0))
    assert p[0] / p[1] == pytest.approx(np.exp(3.0))  # a negative weight: wide ranges are avoided
    assert np.isfinite(probes.belief_choice_probabilities([0, 1e6], [0, 0], (50.0, 0.0))).all()


def test_belief_rule_tells_a_responder_who_follows_its_beliefs_from_one_who_does_not():
    table, replays = believer(follows=True)
    beliefs = probes.belief_table(table)
    assert len(beliefs) == 24 * 12 and beliefs["estimate"].between(0.1, 0.9).all() and beliefs["width"].between(0.05, 0.4).all()
    scored = probes.belief_rule(table, replays)
    assert len(scored) == 24 and scored["covered"].between(0.7, 1.0).all() and (scored["n_judged"] == 12).all()
    assert scored["ll_uniform"].iloc[0] == pytest.approx(-np.log(12))
    # Out of sample the rule predicts the choices well beyond uniform, with weights near (8, 2).
    assert scored["gain"].mean() > 0.5 and (scored["gain"] > 0).mean() > 0.9
    assert abs(scored["w_estimate"].mean() - 8.0) < 1.0 and abs(scored["w_width"].mean() - 2.0) < 1.5
    assert scored["w_estimate"].nunique() > 1  # fitted anew without each state

    table, replays = believer(follows=False)
    scored = probes.belief_rule(table, replays)
    # Choices that ignore the stated beliefs: no gain out of sample (slightly below 0, the cost of two fitted weights).
    assert -0.05 < scored["gain"].mean() < 0.01 and abs(scored["w_estimate"].mean()) < 1.0


def test_belief_rule_scores_only_what_it_can_speak_about():
    table, replays = believer(follows=True, n_states=4)
    replays.loc[replays["state"] == "s0", "tile"] = 100  # no choice of state 0 fell on a judged tile
    scored = probes.belief_rule(table, replays).set_index("state")
    assert scored.loc["s0", "covered"] == 0 and np.isnan(scored.loc["s0", "ll_rule"])
    assert scored.loc["s1", "gain"] > 0
    table.loc[table["tile"] == 3, ["low", "high"]] = np.nan  # an estimate without a range: width 0
    table.loc[table["tile"] == 4, "estimate"] = np.nan  # no estimate: not a judged tile
    beliefs = probes.belief_table(table)
    assert (beliefs[beliefs["tile"] == 3]["width"] == 0).all() and 4 not in set(beliefs["tile"])
    one, _ = believer(follows=True, n_states=1)
    assert np.isnan(probes.belief_rule(one, replays[replays["state"] == "s0"])["gain"]).all()  # nothing to fit on


def test_probe_and_replay_runs_of_one_configuration_give_the_belief_rule_table(tmp_path, tasks):
    arms = (fakes.PROBE.format(name="beliefs", task="small", states="standard")
            + fakes.REPLAY.format(name="again", task="small", states="standard", mode="repeat"))
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, arms)
    api = FakeAPI(SMALL.shape)
    folders = []
    for name in ("beliefs", "again"):
        arm = loaded.arm(name)
        folders.append(run.start_arm_run(arm, loaded.models["fake"], ENTRY, runs_dir=runs_dir, plan_dir=plan_dir))
        run.play_run(folders[-1], plan=loaded, client=api.client())
    written = probes.analyse(folders, tmp_path / "results")
    assert set(written) == {"beliefs_gradient.csv", "beliefs_errors.csv", "beliefs_ranges.csv",
                            "beliefs_length_scale.csv", "again_choice_distribution.csv", "again_ceiling.csv",
                            "beliefs_again_belief_rule.csv"}
    rule = written["beliefs_again_belief_rule.csv"]
    assert len(rule) == 6 and set(rule["state"]) == set(pd.read_csv(folders[1] / "replays.csv")["state"])
    assert (written["again_ceiling.csv"]["r2_corrected"] == 1.0).all()  # this fake API always repeats itself


def test_gate_and_analysis_use_every_folder_of_an_arm_and_pair_arms_of_one_condition(tmp_path, tasks):
    shuffled = fakes.PROBE.format(name="beliefs-shuffled", task="small", states="standard").replace(
        'structure = "structured"', 'structure = "shuffled"')
    counting = fakes.REPLAY.format(name="again", task="small", states="standard", mode="repeat").replace(
        "pilot_counts = false", "pilot_counts = true")
    arms = fakes.PROBE.format(name="beliefs", task="small", states="standard") + counting + shuffled
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, arms)
    api = FakeAPI(SMALL.shape)
    folders = {}
    for name in ("beliefs", "again", "beliefs-shuffled"):
        pilot_dir, _ = pilot.run_pilot(name, plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
        folders[name] = (pilot_dir, run.run_arm(name, plan=loaded, client=api.client(), entry=ENTRY,
                                                runs_dir=runs_dir, plan_dir=plan_dir))

    # The pilot state counts as data: the arm's tables hold it, whichever of its folders is named.
    pilot_dir, main_dir = folders["beliefs"]
    both = pd.concat([pd.read_csv(pilot_dir / "probes.csv"), pd.read_csv(main_dir / "probes.csv")])
    assert both["state"].nunique() == 6 and pd.read_csv(main_dir / "probes.csv")["state"].nunique() == 5
    for given in ([main_dir], [pilot_dir], [pilot_dir, main_dir]):
        tables = probes.analyse(given, tmp_path / "out")
        assert set(tables) == {"beliefs_gradient.csv", "beliefs_errors.csv", "beliefs_ranges.csv", "beliefs_length_scale.csv"}
        assert tables["beliefs_gradient.csv"]["n"].sum() == len(probes.judged(both))
        assert tables["beliefs_gradient.csv"]["n_states"].max() == 6
    order = ["state", "ask", "tile"]
    pd.testing.assert_frame_equal(
        probes.arm_table("beliefs", runs_dir, "probes.csv", order).sort_values(order).reset_index(drop=True),
        both.sort_values(order).reset_index(drop=True))

    # The belief rule pairs the replay arm with the probe arm of its own structure condition only.
    tables = probes.analyse([folders["beliefs-shuffled"][1], folders["again"][1], folders["beliefs"][1]], tmp_path / "out2")
    rules = [name for name in tables if name.endswith("belief_rule.csv")]
    assert rules == ["beliefs_again_belief_rule.csv"]
    assert set(tables[rules[0]]["state"]) == set(both["state"]) and len(tables[rules[0]]) == 6
    tables = probes.analyse([folders["beliefs-shuffled"][1], folders["again"][1]], tmp_path / "out3")
    assert not [name for name in tables if name.endswith("belief_rule.csv")]

    # Arms of one condition whose states do not meet: an error, not an empty table.
    for folder in folders["again"]:
        table = pd.read_csv(folder / "replays.csv")
        table.assign(state="other_" + table["state"]).to_csv(folder / "replays.csv", index=False)
    with pytest.raises(ValueError, match="arms beliefs and again asked under the same conditions but share no state"):
        probes.analyse([folders["beliefs"][1], folders["again"][1]], tmp_path / "out4")
    # A state in two folders of an arm.
    shutil.copy(main_dir / "probes.csv", pilot_dir / "probes.csv")
    with pytest.raises(ValueError, match="arm beliefs: probes.csv holds a state in more than one run folder"):
        probes.analyse([main_dir], tmp_path / "out5")
    (folders["beliefs-shuffled"][1] / "probes.csv").unlink()
    with pytest.raises(FileNotFoundError, match="arm beliefs-shuffled has no finished run"):
        probes.analyse([folders["beliefs-shuffled"][1]], tmp_path / "out6")


def test_answers_that_are_no_ranges_of_points_are_flagged_and_left_out_of_the_range_analysis(tmp_path, tasks):
    assert [probes.flag_of(*values) for values in ((40, 30, 50), (None, None, None), (-4, -10, 5), (40, -1, 50),
                                                   (40, 50, 30), (40, 45, 60), (0, 0, 0))] == [
        "ok", "missing", "negative", "ok", "inverted", "ok", "ok"]
    plan_dir, runs_dir, loaded, arm = probe_arm(tmp_path)

    def odd(state, round_state, tiles):
        lines = []
        for position, tile in enumerate(tiles):
            text = prompt.to_text(tile, state.spec.shape)
            values = {0: "-5, -10, 5", 1: "40, 60, 20"}.get(position, "40, 30, 50")
            if position != 2:
                lines.append(f"{text}: {values}")
        return "\n".join(lines)

    stored = probes.synthetic_tables(arm, odd, runs_dir)["probes.csv"]
    assert list(stored.columns) == probes.PROBE_COLUMNS and "flag" not in stored  # flags are computed, not stored
    table = probes.with_flags(stored)
    asks = table.groupby(["state", "ask"]).ngroups
    assert probes.flags(table) == {"ok": len(table) - 3 * asks, "missing": asks, "negative": asks, "inverted": asks}
    assert table[table["flag"] == "inverted"][["low", "high"]].drop_duplicates().values.tolist() == [[60.0, 20.0]]  # kept as written
    by_bin = probes.ranges(table)
    judged = probes.judged(table)
    flagged = int((judged["flag"] != "ok").sum())
    assert probes.ranges(stored).equals(by_bin) and probes.flags(stored) == probes.flags(table)
    assert by_bin.iloc[-1]["bin"] == "all" and by_bin.iloc[-1]["n_flagged"] == flagged > 0
    assert by_bin.iloc[-1]["n"] == len(judged) - flagged and by_bin.iloc[-1]["width"] == 20.0
    assert by_bin["n_flagged"].iloc[:-1].sum() == flagged
    beliefs = probes.belief_table(table)
    assert beliefs["width"].min() == 0.0 and beliefs["width"].max() <= 20 / 60  # never the -40 or 15 of a flagged answer
    # Only flagged answers in a bin: counted, no coverage.
    only = table[table["flag"].isin(["negative", "inverted"])]
    assert probes.ranges(only)["n"].sum() == 0 and probes.ranges(only)["coverage"].isna().all()


def test_attention_check_tolerance_is_inclusive():
    rows = pd.DataFrame({"is_attention_check": [True] * 4, "estimate": [42.0, 41.9, 38.0, None],
                         "nearest_value": [40.0, 40.0, 40.0, 40.0]})
    assert probes.attention(rows) == {"n": 4, "accuracy": 0.75}  # exactly 2 points off still counts
    assert probes.attention(rows, tolerance=1.9)["accuracy"] == 0.25


def test_the_gradient_bootstrap_equals_resampling_whole_frames():
    """`probes.gradient` resamples per-state arrays; the result equals resampling the states'
    rows as frames, number for number."""
    rng = np.random.default_rng(3)
    rows = []
    for s in range(12):
        mean = rng.uniform(30, 60)
        for d in (1, 1, 2, 2, 4, 6):
            near = mean + rng.normal(0, 10)
            rows.append({"state": f"s{s:02d}", "distance": d, "bin": probes.bin_of(d), "nearest_value": near,
                         "state_mean": mean, "estimate": mean + 0.5 * (near - mean) + rng.normal(0, 3),
                         "is_attention_check": False})
    table = pd.DataFrame(rows)
    fast = probes.gradient(table, 200, 7)
    data, generator, expected = probes.judged(table), np.random.default_rng(7), []
    for label in probes.BIN_LABELS:
        in_bin = data[data["bin"] == label]
        if in_bin.empty:
            continue
        frames = [frame for _, frame in in_bin.groupby("state")]
        boot = np.array([probes._slope(pd.concat([frames[i] for i in generator.integers(len(frames), size=len(frames))]))
                         for _ in range(200)])
        expected.append(np.percentile(boot[~np.isnan(boot)], [2.5, 97.5]))
    assert np.array_equal(fast[["low", "high"]].to_numpy(), np.array(expected))
