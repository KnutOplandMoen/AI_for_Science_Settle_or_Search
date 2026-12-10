"""Score the LLMs' stated forecasts against the GP benchmark and the landscape (slow step).

Reads the forecast arms `clicksleft-beliefs-<model>` (150 boards from 41 people, each asked
with one and with 21 clicks left, twice per deadline) and the people's recorded rounds. For
every board the GP benchmark (`forecast_posterior.fit_board`) is integrated with 2^13 Sobol
draws per scramble, doubled up to 2^16 until its Monte Carlo errors are small. Writes into
`results/beliefs/`:

    scored_forecasts.csv.gz   one row per model, board, deadline, ask and tile: the point
                              forecast and 80% interval, the benchmark's mean and interval,
                              the expected displayed reward under the landscape and the
                              squared errors, coverage and widths of both forecasters
    integration.csv           per board: draws used, effective sample size, Monte Carlo errors
                              and the posterior means of the benchmark's parameters
"""
from __future__ import annotations

import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.special import ndtr

from pipeline import human, probes

from .common import MODELS, RESULTS, RUNS
from .forecast_posterior import fit_board

OUT = RESULTS / "beliefs"


def read_records(runs):
    """The forecasts of the four models with the board each was asked on, and the jobs of the
    benchmark fits. Checks that all models saw the same boards, taken from the people's rounds."""
    frames = []
    state_cols = ["state", "condition", "click"]
    history = None
    mapping = None
    by_tile = ["state", "condition", "ask", "tile"]
    for model in MODELS:
        arm = f"clicksleft-beliefs-{model}"
        table = probes.arm_table(arm, runs, "probes.csv", by_tile)
        h = probes.arm_table(arm, runs, "probe_states.csv", state_cols)
        h = h.set_index(state_cols).sort_index()
        people = {u["state"]: (u["participant"], u["round"]) for u in probes.arm_units(arm, runs, "probes.csv")}
        if history is None:
            history, mapping = h, people
        else:
            pd.testing.assert_frame_equal(h, history)
            assert mapping == people
        assert table[by_tile[:-1]].drop_duplicates().shape[0] == 600
        frames.append(table.assign(model=model))
    pd.testing.assert_frame_equal(history.xs("short", level="condition"), history.xs("long", level="condition"))
    history = history.xs("short", level="condition").reset_index()
    assert len(mapping) == 150 and len({p for p, _ in mapping.values()}) == 41
    data = pd.concat(frames, ignore_index=True)
    assert data.groupby(["state", "tile"]).size().eq(16).all()
    human_trials = human.load_wu2018()
    refs = human_trials[human_trials.click.eq(0)].set_index(["participant", "round"])
    human_histories = human_trials[human_trials.click.lt(20)].groupby(["participant", "round"])
    landscapes = human.load_environments()
    jobs = []
    for state, tiles in data.groupby("state"):
        person, rnd = mapping[state]
        ref = refs.loc[person, rnd]
        assert tiles.env_class.eq(ref.env_class).all() and tiles.scale.eq(ref.scale).all()
        g = history[history.state.eq(state)].sort_values("click")
        assert g.click.tolist() == list(range(20))
        original = human_histories.get_group((person, rnd)).sort_values("click")
        np.testing.assert_array_equal(g[["tile", "shown"]], original[["tile", "shown"]])
        targets = tiles.tile.unique()
        shape = human.parse_shape(ref["shape"])
        truth = landscapes[ref.env_class][ref.env_id].ravel()[targets] * 100.
        jobs.append((state, shape, g.tile.to_numpy(int), g.shown.to_numpy(float), targets))
        lookup = dict(zip(targets, truth))
        np.testing.assert_allclose(tiles.true_value, tiles.tile.map(lookup), atol=.000051, rtol=0)
    data["participant"] = data.state.map(lambda state: mapping[state][0])
    data["round"] = data.state.map(lambda state: mapping[state][1])
    data["group"] = np.select([data.distance.eq(0), data.distance.eq(1)], ["Revealed", "Adjacent"], default="Farther")
    assert data.group.eq("Revealed").equals(data.is_attention_check)
    return data, jobs, refs, landscapes


def fit_job(job):
    state, shape, tiles, shown, targets = job
    seed = zlib.crc32(state.encode())
    for power in (13, 14, 15, 16):
        cdfs, info = fit_board(shape, tiles, shown, targets, seed, power=power)
        if info["max_mean_mcse"] < .15 and info["max_cdf_mcse"] < .012 and info["min_ess"] >= 80:
            break
    return state, dict(zip(targets, cdfs)), info


def truth_distribution(latent, scale):
    """Distribution of the displayed reward of a tile with underlying value `latent`: fresh
    N(0, 1) noise on the hidden scale and the task's two rounding steps."""
    raw = np.arange(np.floor(latent) - 11, np.ceil(latent) + 12)
    probabilities = ndtr(raw + .5 - latent) - ndtr(raw - .5 - latent)
    shown = human.shown_value(raw, scale).astype(int)
    return np.bincount(shown, weights=probabilities)


def mass(cdf, lo, hi):
    """Inclusive mass for a nonnegative integer outcome and possibly fractional reported bounds."""
    lo, hi = np.broadcast_arrays(np.ceil(lo).astype(int), np.floor(hi).astype(int))

    def at(k):
        return np.where(k < 0, 0., np.where(k >= len(cdf), 1., cdf[np.clip(k, 0, len(cdf) - 1)]))
    return np.maximum(0., at(hi) - at(lo - 1))


def score(data, posteriors, refs, landscapes):
    parts = []
    for (state, tile), rows in data.groupby(["state", "tile"], sort=False):
        g = rows.copy()
        cdf = posteriors[state][tile]
        predicted = (1 - cdf).sum()
        q10, q90 = np.searchsorted(cdf, [.1, .9])
        first = g.iloc[0]
        ref = refs.loc[first.participant, first["round"]]
        latent = landscapes[ref.env_class][ref.env_id].flat[tile] * 100.
        pmf = truth_distribution(latent, ref.scale)
        true_cdf = pmf.cumsum()
        outcomes = np.arange(len(pmf))
        truth = pmf @ outcomes
        variance = pmf @ (outcomes - truth)**2
        g["bayes_mean"], g["bayes_low"], g["bayes_high"] = predicted, q10, q90
        g["truth_mean"] = truth
        g["signed_gap"] = g.estimate - predicted
        g["absolute_gap"] = g.signed_gap.abs()
        g["llm_mse"] = (g.estimate - truth)**2 + variance
        g["bayes_mse"] = (predicted - truth)**2 + variance
        ranges = g.low.notna() & g.high.notna() & g.low.le(g.high) & g.estimate.ge(0)
        g["range_valid"] = ranges
        lo, hi = g.loc[ranges, "low"], g.loc[ranges, "high"]
        g.loc[ranges, "bayes_mass"] = mass(cdf, lo, hi)
        g["absolute_mass_gap"] = (g.bayes_mass - .8).abs()
        g.loc[ranges, "llm_coverage"] = mass(true_cdf, lo, hi)
        g.loc[ranges, "llm_width"] = hi - lo
        g["bayes_width"] = q90 - q10
        g["bayes_coverage"] = mass(true_cdf, q10, q90).item()
        # Match comparison rows for each outcome, even if a reply is missing or its bounds cross.
        g.loc[g.estimate.isna(), "bayes_mse"] = np.nan
        g.loc[~ranges, ["bayes_width", "bayes_coverage"]] = np.nan
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def main(runs=RUNS, out=OUT, workers=4):
    data, jobs, refs, landscapes = read_records(runs)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fits = list(pool.map(fit_job, jobs, chunksize=1))
    records = score(data, {s: c for s, c, _ in fits}, refs, landscapes)
    out.mkdir(parents=True, exist_ok=True)
    diag = pd.DataFrame([dict(state=s, **metrics) for s, _, metrics in fits])
    diag.to_csv(out / "integration.csv", index=False, float_format="%.7g", lineterminator="\n")
    cols = ["model", "state", "participant", "round", "env_class", "clicks_left", "ask", "tile",
            "group", "distance", "estimate", "low", "high", "range_valid", "bayes_mean", "bayes_low",
            "bayes_high", "truth_mean", "signed_gap", "absolute_gap", "bayes_mass", "absolute_mass_gap",
            "llm_mse", "bayes_mse", "llm_coverage", "bayes_coverage", "llm_width", "bayes_width"]
    records[cols].sort_values(["model", "state", "clicks_left", "ask", "tile"]).to_csv(
        out / "scored_forecasts.csv.gz", index=False, float_format="%.9g", lineterminator="\n",
        compression={"method": "gzip", "mtime": 0})
    print(f"{len(fits)} boards; {len(records)} listed tile forecasts.")
