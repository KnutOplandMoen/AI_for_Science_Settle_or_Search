"""The reference agents: what the oracle computes and what it can know, whose
parameters the human-model agent plays with, and which agents share random numbers."""
import dataclasses

import numpy as np
import pytest

from pipeline import agents, cogmodels, human, task
from pipeline.task import WU2018, Round, RoundPlan, grid_task, make_participant

CELLS = [(env_class, goal) for env_class in human.ENV_CLASSES for goal in human.GOALS]
CLICKS = (60, 61, 49, 3, 117, 61)  # tiles clicked to build a history, one of them twice


def round_on(landscape: np.ndarray, start: int = 38, horizon: int = 12, seed: int = 0) -> RoundPlan:
    """A round on a given landscape with payoff noise of sd 1 from a fixed seed."""
    noise = np.random.default_rng(seed).standard_normal(1 + horizon)
    return RoundPlan(0, horizon, 0, landscape, 70, start, float(noise[0]), noise[1:])


def played(round_plan: RoundPlan, clicks=CLICKS, spec=WU2018) -> Round:
    state = Round(spec, round_plan)
    for tile in clicks:
        state.choose(tile)
    return state


def ucb(state: Round, lam: float, beta: float = 0.5) -> np.ndarray:
    """The upper confidence bound of every tile, from the recorded payoffs of the history."""
    tiles = [o.tile for o in state.history]
    y = cogmodels.normalise([o.z for o in state.history], state.spec.reward_max)
    mean, var = cogmodels.gp_posterior(state.spec.shape, tiles, y, lam)
    return mean + beta * np.sqrt(var)


def begun(agent: agents.Agent, plan: task.ParticipantPlan, goal: str = "accumulation") -> agents.Agent:
    agent.begin(plan, goal)
    return agent


# ----------------------------------------------------------------------------- registry


def test_reference_agents_by_name():
    assert set(agents.REFERENCE_AGENTS) == {"random", "oracle", "human-model"}
    for name in agents.REFERENCE_AGENTS:
        assert agents.make_agent(name).name == name
    assert isinstance(agents.make_agent("oracle"), agents.OracleAgent)
    for unknown in ("gp-ucb", "GP-ucb", "clairvoyant"):
        with pytest.raises(ValueError, match="unknown agent"):
            agents.make_agent(unknown)


# ----------------------------------------------------------------------------- oracle


@pytest.mark.parametrize("env_class", ["rough", "smooth"])
def test_oracle_clicks_the_highest_bound_computed_from_the_noisy_history(env_class):
    plan = make_participant(WU2018, env_class, 2)
    agent = begun(agents.OracleAgent(), plan)
    state = Round(WU2018, plan.rounds[0])
    assert any(o.z != o.z_true for o in played(plan.rounds[0]).history)  # payoffs carry noise
    determined = 0
    for _ in range(plan.rounds[0].horizon):
        value = ucb(state, WU2018.classes[env_class])
        best = np.flatnonzero(value >= value.max() - agents.TIE_TOLERANCE)
        choice = agent.choose(state)
        assert choice in best
        if len(best) == 1:  # no tie: the choice is determined
            determined += 1
        state.choose(choice)
    assert state.done and determined >= 10


def test_oracle_cannot_see_the_hidden_landscape():
    """Two rounds whose landscapes agree only on the revealed tiles give the same history and
    must give the same choice, however different the hidden payoffs are."""
    plan = make_participant(WU2018, "smooth", 0)
    first = plan.rounds[0].landscape
    revealed = [38, *CLICKS]
    second = 1.0 - first
    second.flat[revealed] = first.flat[revealed]
    a, b = played(round_on(first)), played(round_on(second))
    assert [(o.tile, o.z) for o in a.history] == [(o.tile, o.z) for o in b.history]
    assert np.abs(first - second).max() > 0.5
    hidden = np.setdiff1d(np.arange(WU2018.n_tiles), revealed)
    assert int(first.flat[hidden].argmax()) != int(second.flat[hidden].argmax())
    agent = begun(agents.OracleAgent(), plan)
    choice_a, choice_b = agent.choose(a), agent.choose(b)
    assert choice_a == choice_b == int(ucb(a, 2.0).argmax())


def test_oracle_uses_the_recorded_payoff_not_the_noise_free_one():
    """With large noise the choice follows `z`; the bound computed from `z_true` differs."""
    plan = make_participant(WU2018, "smooth", 0)
    landscape = plan.rounds[0].landscape
    noisy = dataclasses.replace(round_on(landscape), noise=np.array([30.0, -30.0, 25.0, -25.0, 30.0, -30.0] * 2))
    state = played(noisy)
    y_true = cogmodels.normalise([o.z_true for o in state.history])
    mean, var = cogmodels.gp_posterior(WU2018.shape, [o.tile for o in state.history], y_true, 2.0)
    from_true = int((mean + 0.5 * np.sqrt(var)).argmax())
    choice = begun(agents.OracleAgent(), plan).choose(state)
    assert choice == int(ucb(state, 2.0).argmax()) and choice != from_true


def test_oracle_uses_the_length_scale_of_the_class():
    landscape = make_participant(WU2018, "smooth", 0).rounds[0].landscape
    state = played(round_on(landscape))
    choices = {}
    for env_class in ("rough", "smooth"):
        agent = begun(agents.OracleAgent(), make_participant(WU2018, env_class, 0))
        choices[env_class] = agent.choose(state)
        assert choices[env_class] == int(ucb(state, WU2018.classes[env_class]).argmax())
    assert choices["rough"] != choices["smooth"]
    wide = grid_task((11, 11), classes={"rough": 1.0, "smooth": 4.0}, name="wider")
    wide_state = played(round_on(landscape), spec=wide)
    agent = begun(agents.OracleAgent(), make_participant(wide, "smooth", 0))
    assert agent.choose(wide_state) == int(ucb(wide_state, 4.0).argmax()) != choices["smooth"]


def test_oracle_ignores_the_goal_and_the_clicks_left():
    """A documented limit: the same choice under either goal and at any point of the round."""
    plan = make_participant(WU2018, "rough", 1)
    landscape = plan.rounds[0].landscape
    short, long = played(round_on(landscape, horizon=7)), played(round_on(landscape, horizon=12))
    assert short.clicks_left == 1 and long.clicks_left == 6
    choices = {begun(agents.OracleAgent(), plan, goal).choose(state)
               for goal in WU2018.goals for state in (short, long)}
    assert len(choices) == 1


def test_oracle_breaks_ties_with_its_stream():
    """After a start tile exactly at the middle of the scale the posterior mean is 0
    everywhere and all tiles far from it tie; the choice among them is the stream's."""
    flat = np.full((11, 11), 0.5)
    plan = make_participant(WU2018, "rough", 3)
    quiet = RoundPlan(5, 3, 0, flat, 70, 0, 0.0, np.zeros(3))
    first = begun(agents.OracleAgent(), plan).choose(Round(WU2018, quiet))
    assert first == begun(agents.OracleAgent(), plan).choose(Round(WU2018, quiet))
    value = ucb(Round(WU2018, quiet), 1.0)
    tied = np.flatnonzero(value >= value.max() - agents.TIE_TOLERANCE)
    assert len(tied) > 20 and first in tied
    expected = task.stream(WU2018, "rough", 3, "agent", "oracle", 5).choice(tied)
    assert first == expected
    others = {begun(agents.OracleAgent(), make_participant(WU2018, "rough", k)).choose(Round(WU2018, quiet))
              for k in range(12)}
    assert len(others) > 6


# ----------------------------------------------------------------------------- human-model agent


@pytest.fixture(scope="module")
def fits():
    table = human.published_fits()
    return table[table["model"] == agents.HUMAN_MODEL]


@pytest.fixture(scope="module")
def by_fold(fits):
    """Parameters of the human model by (participant, horizon, fold)."""
    table = fits.set_index(["participant", "horizon", "fold"])[["lambda", "beta", "tau"]]
    assert table.index.is_unique and len(table) == 640
    return {key: {name: float(value) for name, value in row.items()} for key, row in table.iterrows()}


def test_human_model_takes_the_fold_of_the_rounds_horizon(fits, by_fold):
    """Round `r` of a generated plan, the `j`-th of its horizon, is played with the parameters
    of the human's fold `j` of that horizon, also when the human started with the other
    horizon than the plan, so that round `r` of the human had the other horizon."""
    first_horizon = human.participant_rounds().query("round == 0").set_index("participant")["horizon"]
    crossed = 0
    humans = {cell: sorted(group["participant"].unique()) for cell, group in fits.groupby(["env_class", "goal"])}
    for env_class, goal, k in [(*cell, k) for cell in CELLS for k in range(25)]:
        cell = humans[(env_class, goal)]
        assert 18 <= len(cell) <= 22
        plan = make_participant(WU2018, env_class, k)
        agent = begun(agents.HumanModelAgent(), plan, goal)
        assert agent.human_participant == cell[k % len(cell)]  # 25 > 22: wraps around
        crossed += first_horizon[agent.human_participant] != plan.rounds[0].horizon
        counts = {20: 0, 40: 0}
        for r, round_plan in enumerate(plan.rounds):
            counts[round_plan.horizon] += 1
            assert agent.folds[r] == (round_plan.horizon, counts[round_plan.horizon])
            assert agent.params[r] == by_fold[(agent.human_participant, *agent.folds[r])]
            assert agent.params_of(r) is agent.params[r]
        assert sorted(agent.folds) == [(h, j) for h in (20, 40) for j in (1, 2, 3, 4)]
    assert crossed >= 10


def test_human_model_on_a_humans_own_rounds_uses_that_human(fits):
    """On the plan of human participant p's recorded rounds: p's own parameters, and in every
    round those estimated with that round left out."""
    by_round = fits.set_index(["participant", "round"])
    goal_of = fits.drop_duplicates("participant").set_index("participant")["goal"]
    for participant in range(1, human.N_PARTICIPANTS + 1):
        plan = human.human_plan(participant)
        assert plan.human_participant == participant
        agent = begun(agents.HumanModelAgent(), plan, goal_of[participant])
        assert agent.human_participant == participant
        for r, round_plan in enumerate(plan.rounds):
            row = by_round.loc[(participant, r)]
            assert row["horizon"] == round_plan.horizon == agent.folds[r][0]
            assert agent.folds[r][1] == row["fold"]
            assert agent.params[r] == {name: float(row[name]) for name in ("lambda", "beta", "tau")}


def test_human_model_refuses_what_it_has_no_parameters_for(fits):
    plan = human.human_plan(1)
    own_goal = fits[fits["participant"] == 1]["goal"].iloc[0]
    other_goal = next(goal for goal in human.GOALS if goal != own_goal)
    with pytest.raises(ValueError, match="human participant 1 is of class and goal"):
        agents.HumanModelAgent().begin(plan, other_goal)
    with pytest.raises(ValueError, match="no published fits"):
        agents.HumanModelAgent().begin(make_participant(WU2018, "rough", 0), "exploration")
    short = grid_task((11, 11), horizons=(10,), name="short")
    with pytest.raises(ValueError, match="no fold 1 of horizon 10"):
        agents.HumanModelAgent().begin(make_participant(short, "rough", 0), "accumulation")
    one_horizon = grid_task((11, 11), horizons=(20,), name="twenties")
    with pytest.raises(ValueError, match="no fold 5 of horizon 20"):
        agents.HumanModelAgent().begin(make_participant(one_horizon, "rough", 0), "accumulation")


def test_human_model_plays_a_whole_participant():
    plan = make_participant(WU2018, "smooth", 0)
    agent = begun(agents.HumanModelAgent(), plan, "accumulation")
    state = Round(WU2018, plan.rounds[0])
    while not state.done:
        state.choose(agent.choose(state))
    again = Round(WU2018, plan.rounds[0])
    repeat = begun(agents.HumanModelAgent(), plan, "accumulation")
    while not again.done:
        again.choose(repeat.choose(again))
    assert [o.tile for o in state.history] == [o.tile for o in again.history]


# ----------------------------------------------------------------------------- random numbers


def draws(agent: agents.Agent, plan: task.ParticipantPlan, round_index: int = 0, n: int = 6) -> list[float]:
    begun(agent, plan)
    state = Round(plan.spec, plan.rounds[round_index])
    return agent.rng(state).random(n).tolist()


def test_streams_are_shared_exactly_by_agents_of_the_same_name():
    plan = make_participant(WU2018, "rough", 4)
    sharp, soft = {"lambda": 1.0, "tau": 0.01}, {"lambda": 1.0, "tau": 1.0}
    assert agents.ModelAgent("GP-exploit", sharp).name == agents.ModelAgent("GP-exploit", soft).name
    same = draws(agents.ModelAgent("GP-exploit", sharp), plan)
    assert same == draws(agents.ModelAgent("GP-exploit", soft), plan)
    assert same != draws(agents.ModelAgent("GP-exploit", soft, name="model:GP-exploit/soft"), plan)
    assert same != draws(agents.ModelAgent("GP*-exploit", sharp), plan)
    assert same != draws(agents.ModelAgent("GP-exploit", sharp), plan, round_index=1)
    assert same != draws(agents.ModelAgent("GP-exploit", sharp), make_participant(WU2018, "rough", 5))
    assert same != draws(agents.ModelAgent("GP-exploit", sharp), make_participant(WU2018, "smooth", 4))
    names = [draws(agents.make_agent(name), plan) for name in ("random", "oracle", "human-model")]
    assert len({tuple(d) for d in [same, *names]}) == 4


def test_an_agent_on_a_humans_plan_draws_from_the_stream_of_that_participant_number():
    """The key of an agent's random numbers is (class, participant, "agent", name, round),
    whether the rounds are generated or a human's recorded rounds; the published reference
    players and the human model on people's rounds were played with this key."""
    recorded = human.human_plan(4)
    assert draws(agents.RandomAgent(), recorded) == draws(agents.RandomAgent(), human.human_plan(4))
    expected = task.stream(WU2018, recorded.env_class, 4, "agent", "random", 0).random(6).tolist()
    assert draws(agents.RandomAgent(), recorded) == expected
