"""The human data of Wu et al. (2018): structure, orientation of the tile index, and the
authors' published fits."""
import numpy as np
import pandas as pd
import pytest

from pipeline import human, task


@pytest.fixture(scope="module")
def trials() -> pd.DataFrame:
    return human.load_wu2018()


@pytest.fixture(scope="module")
def fits() -> pd.DataFrame:
    return human.published_fits()


def test_trial_table_structure(trials):
    assert list(trials.columns) == human.TRIAL_COLUMNS
    assert len(trials) == 19_840  # 80 participants x (4 x 21 + 4 x 41) observations
    assert sorted(trials["participant"].unique()) == list(range(1, 81))
    assert set(trials["round"]) == set(range(8))
    assert set(trials["horizon"]) == {20, 40}
    assert set(trials["shape"]) == {"11x11"}
    assert trials["tile"].between(0, 120).all()
    assert trials["scale"].between(60, 80).all()
    for _, g in trials.groupby(["participant", "round"]):
        assert list(g["click"]) == list(range(g["horizon"].iloc[0] + 1))


def test_cells_and_horizon_order(trials):
    per_participant = trials.drop_duplicates("participant")
    cells = per_participant.groupby(["env_class", "goal"]).size().to_dict()
    assert cells == {("rough", "accumulation"): 19, ("rough", "maximization"): 18,
                     ("smooth", "accumulation"): 22, ("smooth", "maximization"): 21}
    rounds = human.participant_rounds()
    for _, g in rounds.groupby("participant"):
        horizons = list(g["horizon"])
        assert horizons in ([20, 40] * 4, [40, 20] * 4)  # alternating; 4 rounds per horizon


def test_tile_index_orientation(trials):
    """tile = 11 * x + y indexes the landscapes row-major: the recorded rewards are the
    landscape values plus noise of sd 1 (and rounding). The transposed reading is far off."""
    envs = human.load_environments()
    assert envs["rough"].shape == envs["smooth"].shape == (20, 11, 11)

    def residual_sd(transpose: bool) -> float:
        value = np.array([
            (envs[c][e].T if transpose else envs[c][e]).ravel()[t]
            for c, e, t in zip(trials["env_class"], trials["env_id"], trials["tile"])
        ])
        return float((trials["z"] - 100.0 * value).std())

    assert residual_sd(transpose=False) < 1.2
    assert residual_sd(transpose=True) > 20.0


def test_environments_are_scaled_to_unit_range():
    for envs in human.load_environments().values():
        assert np.allclose(envs.min(axis=(1, 2)), 0.0)
        assert np.allclose(envs.max(axis=(1, 2)), 1.0)


def test_shown_value_is_recovered_from_z_and_scale(trials):
    assert (human.shown_value(trials["z"], trials["scale"]) == trials["shown"]).all()
    assert human.round_half_up(2.5) == 3.0 and human.round_half_up(-0.5) == 0.0


def test_participant_rounds(trials):
    rounds = human.participant_rounds()
    assert len(rounds) == 640
    assert (rounds.groupby("participant")["env_id"].nunique() == 8).all()
    assert rounds["env_id"].between(0, 19).all()
    start = trials[trials["click"] == 0].set_index(["participant", "round"])["tile"]
    assert (rounds.set_index(["participant", "round"])["start_tile"] == start).all()
    assert sorted(rounds.groupby(["participant", "horizon"])["horizon_index"].apply(tuple).unique()) \
        == [(0, 1, 2, 3)]


def test_human_plan_replays_the_recorded_rounds(trials):
    """Clicking the tiles a participant clicked, on the plan built from the records, gives the
    recorded payoffs up to the payoff noise, and the shown values follow from them."""
    for participant in (1, 2, 80):
        rows = trials[trials["participant"] == participant]
        plan = human.human_plan(participant)
        assert plan.spec is task.WU2018 and plan.participant == participant
        assert plan.human_participant == participant  # marked as a human's recorded rounds
        assert plan.env_class == rows["env_class"].iloc[0]
        assert plan.examples == () and len(plan.rounds) == 8
        for round_plan, (_, recorded) in zip(plan.rounds, rows.groupby("round")):
            first = recorded.iloc[0]
            assert (round_plan.env_id, round_plan.scale, round_plan.start, round_plan.horizon)                 == (first["env_id"], first["scale"], first["tile"], first["horizon"])
            state = task.Round(plan.spec, round_plan)
            for tile in recorded["tile"].iloc[1:]:
                state.choose(int(tile))
            assert state.done
            z = np.array([o.z for o in state.history])
            assert np.abs(z - recorded["z"].to_numpy()).max() <= 8  # two noise draws, sd 1 each
            assert np.abs(z - recorded["z"].to_numpy()).mean() < 2
            shown = [o.shown for o in state.history]
            assert (human.shown_value(z, round_plan.scale) == shown).all()
    assert human.human_plan(3).rounds[0].noise.tolist() == human.human_plan(3).rounds[0].noise.tolist()
    assert human.human_plan(3).rounds[0].noise.tolist() != human.human_plan(4).rounds[0].noise.tolist()
    with pytest.raises(KeyError):
        human.human_plan(81)


def test_shape_text_round_trip():
    assert human.shape_text((11, 11)) == "11x11"
    assert human.parse_shape("6x6x6") == (6, 6, 6)


def test_published_fits_structure(fits):
    assert len(fits) == 27 * 80 * 8
    named = fits[fits["model"].notna()]
    assert named["model"].nunique() == 13
    assert (named.groupby("model").size() == 640).all()
    assert (fits.groupby(["participant", "kernel", "acq"]).size() == 8).all()
    # the held-out round of a fold has the fold's horizon, and each round is held out once
    rounds = human.participant_rounds().set_index(["participant", "round"])["horizon"]
    looked_up = rounds.loc[list(zip(fits["participant"], fits["round"]))].to_numpy()
    assert (looked_up == fits["horizon"].to_numpy()).all()
    assert (fits.groupby(["participant", "kernel", "acq"])["round"].nunique() == 8).all()


def test_published_fits_are_read_once_and_returned_as_copies():
    first = human.published_fits()
    loads = human._published_fits.cache_info().misses
    first.loc[:, "tau"] = -1.0
    first.drop(first.index[:100], inplace=True)
    second = human.published_fits()
    assert len(second) == 27 * 80 * 8 and (second["tau"] > 0).all()
    assert human._published_fits.cache_info().misses == loads == 1


def test_published_fits_parameters_by_model(fits):
    for model, columns in {"GP*-ucb": {"lambda", "beta", "tau"}, "MT-explore": {"error_sd", "tau"},
                           "local-search": {"tau"}}.items():
        rows = fits[fits["model"] == model]
        present = {c for c in ("lambda", "error_sd", "beta", "tau") if rows[c].notna().all()}
        assert present == columns
    bounds = (np.exp(-5.0) * (1 - 1e-9), np.exp(5.0) * (1 + 1e-9))
    assert fits["tau"].between(*bounds).all()
