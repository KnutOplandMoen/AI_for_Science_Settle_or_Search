"""Reference agents: players of the task that cost nothing and frame the model's results.

    random        clicks a tile drawn uniformly; the floor of performance
    oracle        knows how smooth the landscapes are: Gaussian-process regression with the
                  true length-scale of the class, upper confidence bound, always the tile with
                  the highest bound. A strong player that generalises over space, not an
                  optimum (see `OracleAgent`)
    human-model   the model that describes the human participants best (localized GP with
                  upper confidence bound), at the parameters the authors of the study
                  estimated for one human participant
    model:<name>  any model of `pipeline.cogmodels` at given parameters

An agent is created for one participant. The runner calls `begin(plan, goal)` once and then
`choose(round_state)` before every click; `choose` returns a flat tile index.

What an agent knows. Of a round it uses the history only: the tiles revealed so far and their
recorded payoffs `z` (0..`reward_max`, with noise; the scale the published models are fitted
on, not the rescaled number shown to participants). No agent reads the landscape, the
noise-free payoffs or the noise of clicks to come, although the round object holds them; the
test suite checks this for the oracle.

Random numbers. Whatever an agent draws comes from the task's stream with the key
(class, participant, "agent", agent name, round). Consequences:

- A rerun of the same agent on the same plan repeats every draw.
- Agents with different names never share random numbers, and no agent can disturb the
  rounds, which are drawn from other streams.
- Agents with the same name on the same participant and round draw the same numbers,
  whatever else differs between them. A `ModelAgent` is named `model:<model>` unless a name
  is given, so two of the same model with different parameters play with common random
  numbers. Give them different names when their draws must be independent.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache

import numpy as np
import pandas as pd

from . import cogmodels
from .task import ParticipantPlan, Round, stream

ORACLE_BETA = 0.5  # weight of the standard deviation in the reference agent's confidence bound
HUMAN_MODEL = "GP*-ucb"  # localized GP with upper confidence bound
TIE_TOLERANCE = 1e-12


class Agent:
    """Base of all agents: holds the participant's plan and hands out the round's stream."""

    name: str = "agent"

    def begin(self, plan: ParticipantPlan, goal: str) -> None:
        """Called once, before the first round of the participant."""
        self.plan = plan
        self.goal = goal
        self._rng: tuple[int, np.random.Generator] | None = None

    def rng(self, round_state: Round) -> np.random.Generator:
        """The agent's random stream of this round (created at the round's first use)."""
        index = round_state.plan.index
        if self._rng is None or self._rng[0] != index:
            keys = (self.plan.env_class, self.plan.participant, "agent", self.name, index)
            self._rng = (index, stream(self.plan.spec, *keys))
        return self._rng[1]

    def choose(self, round_state: Round) -> int | None:
        """The tile to click next, or None if the agent has no valid answer this time."""
        raise NotImplementedError


class RandomAgent(Agent):
    """Clicks a tile drawn uniformly from the whole grid, repeats included."""

    name = "random"

    def choose(self, round_state: Round) -> int:
        return int(self.rng(round_state).integers(round_state.spec.n_tiles))


def _observations(round_state: Round) -> tuple[np.ndarray, np.ndarray]:
    """What an agent may use of a round: the revealed tiles and their recorded payoffs."""
    tiles = np.array([observation.tile for observation in round_state.history], dtype=int)
    z = np.array([observation.z for observation in round_state.history], dtype=float)
    return tiles, z


class OracleAgent(Agent):
    """The oracle: GP-UCB at the true length-scale.

    Before every click it computes the Gaussian-process posterior of every tile from the
    round's history (`cogmodels.gp_posterior`, with the length-scale that the landscapes of
    the participant's class were generated with) and clicks the tile with the highest upper
    confidence bound `mean + 0.5 sd`. Ties are broken with the agent's stream.

    It is a reference for play that uses the spatial structure, and it is not an upper limit
    of performance:

    - Its prior variance is the fixed value of the published models (1 on the scale where
      rewards run from -0.5 to 0.5), about 20 to 25 times the variance of a landscape's
      values (0.04 to 0.05), and the weight 0.5 of the bound is not tuned. Unvisited regions
      get a larger bonus than they deserve, so it explores more than a player who knows how
      the landscapes are made would.
    - It ignores the goal: it plays the same way whether points are to be accumulated or the
      largest value is to be found, and it does not look ahead to the end of the round.
    - It assumes the class's length-scale whatever the arrangement. On shuffled landscapes
      that assumption is wrong (a tile says nothing about its neighbours there), so there it
      is a player with a false belief, not a reference of good play.

    It sees what a participant sees and no more: the recorded noisy payoffs of the revealed
    tiles. The one thing it knows beyond a participant is the length-scale.
    """

    name = "oracle"

    def choose(self, round_state: Round) -> int:
        spec = round_state.spec
        tiles, z = _observations(round_state)
        lam = spec.classes[self.plan.env_class]
        mean, var = cogmodels.gp_posterior(spec.shape, tiles, cogmodels.normalise(z, spec.reward_max), lam)
        value = mean + ORACLE_BETA * np.sqrt(np.clip(var, 0.0, None))
        best = np.flatnonzero(value >= value.max() - TIE_TOLERANCE)
        return int(self.rng(round_state).choice(best))


class ModelAgent(Agent):
    """Samples every click from the choice probabilities of a model of `pipeline.cogmodels`.

    `params` is one set of parameters for all rounds, or a sequence with one set per round.
    `name` addresses the agent's random numbers (module docstring); the default is
    `model:<model>`, which is the same for every parameter value.
    """

    def __init__(self, model: str, params: Mapping[str, float] | Sequence[Mapping[str, float]],
                 name: str | None = None) -> None:
        self.model = cogmodels.get_model(model)
        self.params = params
        self.name = name or f"model:{self.model.name}"

    def params_of(self, round_index: int) -> Mapping[str, float]:
        return self.params if isinstance(self.params, Mapping) else self.params[round_index]

    def choose(self, round_state: Round) -> int:
        spec = round_state.spec
        tiles, z = _observations(round_state)
        p = cogmodels.next_choice_probabilities(
            self.model, self.params_of(round_state.plan.index), spec.shape, tiles, z,
            reward_max=spec.reward_max)
        return int(self.rng(round_state).choice(spec.n_tiles, p=p))


@lru_cache(maxsize=1)
def _human_model_fits() -> pd.DataFrame:
    """The published folds of the human model: the rows of `human.published_fits` for
    `HUMAN_MODEL`. Shared between agents; not to be modified."""
    from .human import published_fits

    fits = published_fits()
    return fits[fits["model"] == HUMAN_MODEL].reset_index(drop=True)


class HumanModelAgent(ModelAgent):
    """The localized GP-UCB model at the published parameters of one human participant.

    The authors estimated the model's parameters per human participant by leave-one-round-out
    cross-validation within horizon: each of a participant's 8 rounds has one parameter set,
    estimated on the 3 other rounds of the same horizon (a fold, numbered by the position of
    the held-out round among the rounds of its horizon; `pipeline.human.published_fits`). The
    agent plays every round with the parameters of one fold, chosen as follows.

    Which human. If the plan is a human participant's recorded rounds
    (`plan.human_participant` is set), that participant. Otherwise participant `k` of a class
    and goal takes the `k`-th human participant of that class and goal, in order of
    participant number, starting again from the first when `k` exceeds their number.

    Which fold. A round of the plan that is the `j`-th of its horizon takes the fold of the
    human's `j`-th round of that horizon, i.e. the parameters estimated with that round left
    out. Parameters fitted to rounds of 20 clicks are thus never used in a round of 40 clicks
    or the reverse. On a human's own plan this is the fold in which the very round being
    played was held out.

    After `begin`: `human_participant` is the human's number, `folds[r]` the (horizon, fold)
    used in round `r` and `params[r]` its parameters. `begin` raises `ValueError` when the
    class and goal have no human participants, when a human's plan is played under another
    goal than that participant had, and when a round has no fold (a horizon the humans did not
    play, or more rounds of a horizon than they played).
    """

    def __init__(self) -> None:
        super().__init__(HUMAN_MODEL, {}, name="human-model")

    def begin(self, plan: ParticipantPlan, goal: str) -> None:
        super().begin(plan, goal)
        fits = _human_model_fits()
        if plan.human_participant is not None:
            human = int(plan.human_participant)
            own = fits[fits["participant"] == human]
            cell = (own["env_class"].iloc[0], own["goal"].iloc[0]) if len(own) else None
            if cell != (plan.env_class, goal):
                raise ValueError(f"human participant {human} is of class and goal {cell}, "
                                 f"not {(plan.env_class, goal)}")
        else:
            cell_fits = fits[(fits["env_class"] == plan.env_class) & (fits["goal"] == goal)]
            humans = sorted(cell_fits["participant"].unique())
            if not humans:
                raise ValueError(f"no published fits for class {plan.env_class!r} and goal {goal!r}")
            human = int(humans[plan.participant % len(humans)])
            own = cell_fits[cell_fits["participant"] == human]
        by_fold = own.set_index(["horizon", "fold"])
        seen: dict[int, int] = {}  # horizon -> rounds of that horizon so far
        folds: list[tuple[int, int]] = []
        for round_plan in plan.rounds:
            seen[round_plan.horizon] = seen.get(round_plan.horizon, 0) + 1
            fold = (int(round_plan.horizon), seen[round_plan.horizon])
            if fold not in by_fold.index:
                raise ValueError(f"round {round_plan.index}: human participant {human} has no fold "
                                 f"{fold[1]} of horizon {fold[0]}")
            folds.append(fold)
        self.human_participant = human
        self.folds = folds
        self.params = [{name: float(by_fold.loc[fold, name]) for name in self.model.param_names}
                       for fold in folds]


REFERENCE_AGENTS: dict[str, type[Agent]] = {
    RandomAgent.name: RandomAgent,
    OracleAgent.name: OracleAgent,
    "human-model": HumanModelAgent,
}


def make_agent(name: str) -> Agent:
    """A fresh reference agent by name (`random`, `oracle`, `human-model`)."""
    if name not in REFERENCE_AGENTS:
        raise ValueError(f"unknown agent {name!r}; available: {', '.join(REFERENCE_AGENTS)}")
    return REFERENCE_AGENTS[name]()
