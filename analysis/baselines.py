"""Table 1 (overall.tex): humans, LLMs and reference agents on the rounds the LLMs played.

Every agent plays the matched rounds (`common.matched_trials`): the 20 people per goal whose
rounds the LLMs replayed, with the same landscapes, start tiles, horizons and payoff noise
(`human.human_plan`, which the LLM runs also used; checked by `check_noise`). Agents see only
the revealed tiles and their noisy payoffs:

    random            uniform over the grid (repeats allowed)
    best-so-far       always the tile with the highest observed payoff: settles at once
    human-model       localized GP-UCB at each person's published parameters (Wu et al.)
    gp-ucb-learned:b  GP-UCB that knows nothing about the grid class: length-scale and prior
                      variance chosen before every click by the marginal likelihood of the
                      round's payoffs; mean + b * sd
    gp-ucb:b          calibrated GP (the oracle): the class's true length-scale, and prior mean
                      and variance equal to those of the tile values of the class's 20
                      landscapes; mean + b * sd
    gp-ucb-decay:b    as gp-ucb, with b * (clicks left - 1) / (horizon - 1), so the bonus falls
                      to zero on the last click (accumulation only)

`sweep` plays the three GP-UCB families at each beta in BETAS; the table shows per goal the
best beta of the learned agent and of the oracle (`tuned_agents`), chosen on these rounds.
Random and the human model are averaged over 10 plays. Writes `results/baselines/` (sweep.csv,
rounds.csv, summary.csv, gaps.csv) and `paper/generated/main-results/overall.tex`.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, cholesky, solve_triangular

from pipeline import agents, cogmodels, human, task
from pipeline.analysis import _t_interval

from .common import GOALS, MAIN_RESULTS, MODELS, RESULTS, RUNS, matched_trials, write_csv, write_text

OUT = RESULTS / "baselines"
SPEC = task.WU2018
GOAL_SCORE = {"accumulation": "reward", "maximization": "best"}
MEASURES = ["reward", "best", "repeat", "hit"]
STOCHASTIC = ("random", "human-model")
AGENTS = ("random", "best-so-far", "human-model")
PLAYS = 10
NOISE_VAR = (task.NOISE_SD / SPEC.reward_max) ** 2 + 1 / 12 / SPEC.reward_max ** 2  # noise + rounding
TIE = 1e-12
LABEL = {"people": "Humans", "haiku": "Haiku 5.5", "luna": "GPT-6 Luna", "sonnet": "Sonnet 5.5",
         "terra": "GPT-6.1 Terra"}
BETAS = (0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 4)
FAMILIES = ("gp-ucb-learned", "gp-ucb", "gp-ucb-decay")
TUNED = {"learned": ("gp-ucb-learned",), "oracle": ("gp-ucb", "gp-ucb-decay")}


def _argmax(values, rng):
    best = np.flatnonzero(values >= values.max() - TIE)
    return int(best[0] if len(best) == 1 else rng.choice(best))


class BestSoFar(agents.Agent):
    name = "best-so-far"

    def choose(self, state):
        tiles = np.array([o.tile for o in state.history])
        z = np.array([o.z for o in state.history], float)
        seen = np.unique(tiles)
        means = np.array([z[tiles == t].mean() for t in seen])
        return int(seen[_argmax(means, self.rng(state))])


_SQ = None


def _sq():
    global _SQ
    if _SQ is None:
        x = cogmodels.grid_coords(SPEC.shape).astype(float)
        _SQ = ((x[:, None] - x[None]) ** 2).sum(-1)
    return _SQ


class CalibratedGP(agents.Agent):
    """GP-UCB that knows the class's prior mean and variance and its length-scale."""

    _kernels = {}

    def __init__(self, beta=0.0, decay=False):
        self.beta, self.decay = beta, decay
        self.name = f"gp-ucb{'-decay' if decay else ''}:{beta:g}"

    def begin(self, plan, goal):
        super().begin(plan, goal)
        if plan.env_class not in self._kernels:
            values = human.load_environments()[plan.env_class] - 0.5  # the scale (z - 50) / 100
            lam = SPEC.classes[plan.env_class]
            self._kernels[plan.env_class] = (float(values.mean()), values.var() * np.exp(-0.5 * _sq() / lam ** 2))
        self.m0, self.k = self._kernels[plan.env_class]

    def kernel(self, tiles, y):
        return self.m0, self.k

    def posterior(self, state):
        tiles = np.array([o.tile for o in state.history])
        y = cogmodels.normalise(np.array([o.z for o in state.history], float), SPEC.reward_max)
        m0, k = self.kernel(tiles, y)
        c = cholesky(k[np.ix_(tiles, tiles)] + NOISE_VAR * np.eye(len(tiles)), lower=True)
        ks = k[:, tiles]
        mean = m0 + ks @ cho_solve((c, True), y - m0)
        v = solve_triangular(c, ks.T, lower=True)
        return mean, np.clip(np.diag(k) - (v ** 2).sum(0), 0, None)

    def choose(self, state):
        mean, var = self.posterior(state)
        beta = self.beta
        if self.decay:
            beta *= (state.clicks_left - 1) / max(state.plan.horizon - 1, 1)
        return _argmax(mean + beta * np.sqrt(var), self.rng(state))


LEARN_LAMBDAS = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
LEARN_VARIANCES = (0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32)


class LearnedGP(CalibratedGP):
    """GP-UCB with no knowledge of the grid class. Before every click it picks the length-scale
    and prior variance that maximise the marginal likelihood of the round's payoffs so far
    (a grid of 7 x 7 values); the prior mean is the middle of the reward scale (z = 50), which
    is public. Noise as for every agent."""

    _correlations = None

    def __init__(self, beta):
        super().__init__(beta)
        self.name = f"gp-ucb-learned:{beta:g}"

    def begin(self, plan, goal):
        agents.Agent.begin(self, plan, goal)
        if LearnedGP._correlations is None:
            LearnedGP._correlations = {lam: np.exp(-0.5 * _sq() / lam ** 2) for lam in LEARN_LAMBDAS}
        self.m0 = 0.0

    def kernel(self, tiles, y):
        best, n = None, len(tiles)
        for lam, r in self._correlations.items():
            rr = r[np.ix_(tiles, tiles)]
            for s2 in LEARN_VARIANCES:
                c = cholesky(s2 * rr + NOISE_VAR * np.eye(n), lower=True)
                a = solve_triangular(c, y, lower=True)
                fit = -0.5 * a @ a - np.log(np.diag(c)).sum()
                if best is None or fit > best[0] + 1e-12:
                    best = (fit, lam, s2)
        _, lam, s2 = best
        return 0.0, s2 * self._correlations[lam]


def make(name):
    if name in ("random", "human-model"):
        return agents.make_agent(name)
    if name == "best-so-far":
        return BestSoFar()
    kind, beta = name.split(":")
    if kind == "gp-ucb-learned":
        return LearnedGP(float(beta))
    return CalibratedGP(float(beta), decay=kind == "gp-ucb-decay")


def round_measures(tiles, z, field):
    tiles = np.asarray(tiles, int)
    values = field.ravel()[tiles[1:]]
    return {"reward": float(np.mean(z[1:]) / SPEC.reward_max), "best": float(values.max()),
            "repeat": float(pd.Series(tiles).duplicated().iloc[1:].mean()),
            "hit": bool((values == field.max()).any())}


def play(job):
    name, goal, participant, n_plays = job
    rows = []
    plan = human.human_plan(participant)
    for p in range(n_plays if name in STOCHASTIC else 1):
        agent = make(name)
        if p:
            agent.name = f"{agent.name}:play-{p}"
        agent.begin(plan, goal)
        for r in plan.rounds:
            state = task.Round(SPEC, r)
            while not state.done:
                state.choose(agent.choose(state))
            tiles = [o.tile for o in state.history]
            z = np.array([o.z for o in state.history], float)
            rows.append({"goal": goal, "player": name, "play": p, "participant": participant,
                         "round": r.index, "env_class": plan.env_class, "horizon": r.horizon,
                         **round_measures(tiles, z, r.landscape)})
    return rows


def play_all(jobs, workers):
    with ProcessPoolExecutor(workers) as pool:
        return pd.DataFrame([row for rows in pool.map(play, jobs, chunksize=1) for row in rows])


def observed(trials):
    maps = human.load_environments()
    rows = []
    for (goal, player, k, rnd), g in trials.groupby(["goal", "player", "participant", "round"]):
        g = g.sort_values("click")
        field = maps[g.env_class.iloc[0]][int(g.env_id.iloc[0])]
        rows.append({"goal": goal, "player": player, "play": 0, "participant": k, "round": rnd,
                     "env_class": g.env_class.iloc[0], "horizon": int(g.horizon.iloc[0]),
                     **round_measures(g.tile.to_numpy(int), g.z.to_numpy(float), field)})
    return pd.DataFrame(rows)


def check_noise(trials):
    """The LLMs met the payoff noise of `human_plan`: recompute Sonnet's payoffs."""
    for (k, rnd), g in trials[trials.player == "sonnet"].groupby(["participant", "round"]):
        r = human.human_plan(int(k)).rounds[int(rnd)]
        g = g.sort_values("click")
        noise = np.r_[r.start_noise, r.noise]
        expected = [task.js_round(100 * r.landscape.flat[t] + noise[c]) for t, c in zip(g.tile, g.click)]
        np.testing.assert_array_equal(expected, g.z.to_numpy(int))


def participant_scores(rounds):
    keys = ["goal", "player", "participant"]
    per = rounds.groupby([*keys, "play"])[MEASURES].mean()
    return per.groupby(keys).mean().reset_index()  # expected score over plays


def summarize(rounds):
    return participant_scores(rounds).groupby(["goal", "player"])[MEASURES].mean().reset_index()


def gaps(scores, versus):
    out = []
    for goal in GOALS:
        s = scores[scores.goal == goal].set_index(["player", "participant"])[GOAL_SCORE[goal]]
        for ref in versus:
            if ref not in s.index.unique("player"):
                continue  # a tuned agent is played for its own goal only
            for player in s.index.unique("player"):
                if player == ref:
                    continue
                d = (s.loc[player] - s.loc[ref]).to_numpy()
                mean, low, high = _t_interval(d)
                out.append((goal, player, ref, GOAL_SCORE[goal], mean, low, high, len(d)))
    return pd.DataFrame(out, columns=["goal", "player", "versus", "measure", "gap", "low", "high", "n"])


def people_by_goal(trials):
    return {g: sorted(trials[(trials.goal == g) & (trials.player == "people")].participant.unique()) for g in GOALS}


def sweep(trials, out=OUT, workers=8):
    """Every GP-UCB family at every beta (the decay family for accumulation only)."""
    people = people_by_goal(trials)
    jobs = [(f"{family}:{b:g}", g, int(k), 1) for family in FAMILIES for b in BETAS
            for g in GOALS for k in people[g] if not (family == "gp-ucb-decay" and g == "maximization")]
    summary = summarize(play_all(jobs, workers))
    split = summary.player.str.rsplit(":", n=1, expand=True)
    summary = summary.assign(family=split[0], beta=split[1].astype(float))
    write_csv(summary, out / "sweep.csv", float_format="%.6f")


def tuned_agents(out=OUT):
    """Per goal, the best beta of the learned family and of the oracle families in the sweep,
    by the goal's score."""
    table = pd.read_csv(out / "sweep.csv")
    chosen = {}
    for goal in GOALS:
        for kind, families in TUNED.items():
            s = table[(table.goal == goal) & table.family.isin(families)]
            chosen[goal, kind] = s.loc[s[GOAL_SCORE[goal]].idxmax(), "player"]
    return chosen


def agent_label(player):
    family = player.split(":")[0]
    return ("GP-UCB, learned" if family == "gp-ucb-learned" else "GP-UCB, oracle") + r"$^\dagger$"


def table(summary, gap_rows, chosen):
    """Five players, then five reference agents after a small gap: two simple rules, the human
    model, and one GP-UCB agent without and one with knowledge of the grid class."""
    names = {"random": "Random", "best-so-far": "Best tile so far", "human-model": "Human model"}
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}", r"\toprule",
             r"Player & Points/click & Best tile & Re-clicks & Global hit & Gap to humans [95\% CI] \\",
             r"\midrule"]
    betas = []
    for goal, heading in zip(GOALS, ("Reward accumulation", "Maximization")):
        s = summary[summary.goal == goal].set_index("player")
        g = gap_rows[(gap_rows.goal == goal) & (gap_rows.versus == "people")].set_index("player")
        references = ["random", "best-so-far", "human-model", chosen[goal, "learned"], chosen[goal, "oracle"]]
        betas += [chosen[goal, k].split(":")[1] for k in ("learned", "oracle")]
        lines.append(r"\multicolumn{6}{@{}l}{\emph{" + heading + r"}} \\")
        for p in [*LABEL, *references]:
            if p == references[0]:
                lines.append(r"\addlinespace[3pt]")
            r = s.loc[p]
            gap = "---"
            if p != "people":
                x = g.loc[p]
                gap = f"${x.gap:+.3f}$ [${x.low:+.3f}$, ${x.high:+.3f}$]"
            label = LABEL.get(p) or names.get(p) or agent_label(p)
            lines.append(f"{label} & {r.reward:.3f} & {r.best:.3f} & {100 * r['repeat']:.1f}\\% & "
                         f"{100 * r.hit:.1f}\\% & {gap} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    note = ("% Gap: paired over the 20 matched participants; points/click under accumulation, best tile under\n"
            "% maximization. Stochastic agents: mean of 10 plays. Human model: GP-UCB of Wu et al. at each\n"
            "% participant's published parameters. dagger: beta is the best of 12 values on these rounds\n"
            "% (accumulation {}, {}; maximization {}, {}; learned, oracle), which overstates a prespecified\n"
            "% agent; all values in sweep.pdf. The oracle knows the true length-scale and the mean and variance\n"
            "% of rewards in the grid class: an oracle, a reference and not a competitor.").format(*betas)
    return "\n".join([note, *lines, r"\end{tabular*}"]) + "\n"


def check_players(summary, free_play):
    """The people's and LLMs' rows agree with the paired comparisons behind the figures."""
    perf = pd.read_csv(free_play / "performance.csv").pivot_table(
        index=["goal", "player"], columns="measure", values="mean")
    mine = summary.set_index(["goal", "player"]).loc[perf.index, perf.columns]
    np.testing.assert_allclose(mine.to_numpy(), perf.to_numpy(), rtol=0, atol=1e-6)


def agents_table(trials, out=OUT, workers=8, free_play=RESULTS / "free_play"):
    """Plays the reference and tuned agents, writes the round and summary tables and Table 1."""
    check_noise(trials)
    people = people_by_goal(trials)
    chosen = tuned_agents(out)
    jobs = [(a, g, int(k), PLAYS) for a in AGENTS for g in GOALS for k in people[g]]
    jobs += [(a, g, int(k), 1) for (g, _), a in chosen.items() for k in people[g]]
    rounds = pd.concat([observed(trials), play_all(jobs, workers)], ignore_index=True)
    write_csv(rounds, out / "rounds.csv", float_format="%.6f")
    summary = summarize(rounds)
    check_players(summary, free_play)
    write_csv(summary, out / "summary.csv", float_format="%.6f")
    gap_rows = gaps(participant_scores(rounds), ["people", *sorted(set(chosen.values()))])
    write_csv(gap_rows, out / "gaps.csv", float_format="%.6f")
    write_text(MAIN_RESULTS / "overall.tex", table(summary, gap_rows, chosen))


def main(runs=RUNS, out=OUT, workers=8) -> None:
    trials = pd.concat([matched_trials(runs, goal=g) for g in GOALS], ignore_index=True)
    assert set(trials.player) == {"people", *MODELS}
    sweep(trials, out, workers)
    agents_table(trials, out, workers)
