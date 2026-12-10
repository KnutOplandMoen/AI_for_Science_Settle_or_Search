# Settle or Search? How Language Models Choose the Next Option on a Human Generalization Task

Marcos Hirai Catao, Knut Opland Moen and Henry Xu

This repository holds the paper, every model call behind it, and the code that turns those
calls into the paper's tables and figures.

- **Paper:** [`paper/main.pdf`](paper/main.pdf), source in [`paper/main.tex`](paper/main.tex).
- **Data:** [`runs/`](runs) holds all 132,490 logged model calls in 76 run folders, listed in
  [`runs/MANIFEST.md`](runs/MANIFEST.md). [`data/wu2018/`](data/wu2018) holds the human data of
  Wu et al. (2018).
- **Analysis:** `python -m analysis.reproduce` rebuilds every table, figure and number of the
  paper from `runs/` and `data/`. It calls no model and takes about two minutes.
- **Experiments:** [`experiment/`](experiment) and [`pipeline/`](pipeline) hold the plan and the
  runner that collected the data. [`experiment/README.md`](experiment/README.md) explains how to
  collect it again.

## What the study does

Four language models (Claude Haiku 5.5, Claude Sonnet 5.5, GPT-6 Luna and GPT-6.1 Terra) play
the spatially correlated bandit task of Wu et al. (2018) on the same grids, starting tiles and
click budgets as human participants. Each decision is one fresh model call. The paper compares
the models with the humans and with reference agents (random clicking, a simulated human model,
and Gaussian-process agents), and then asks the models for choices and reward forecasts on
boards taken from human play.

## Reproduce the paper from the published data

You need Python 3.11 or later and, for the PDF, a LaTeX installation with `latexmk`.

```bash
git clone https://github.com/KnutOplandMoen/AI_for_Science_Settle_or_Search
cd AI_for_Science_Settle_or_Search
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.lock     # the exact versions the paper was built with
pip install -e . --no-deps

python -m analysis.reproduce --check # about 2 minutes on a laptop
cd paper && latexmk -pdf main.tex
```

On Windows, clone into a short path (for example `C:\src\`) or run
`git config --global core.longpaths true` first. Paths inside `runs/` are up to 137 characters
long.

`analysis.reproduce` reads `runs/` and `data/wu2018/` and writes:

| Output | Contents |
|---|---|
| `paper/generated/main-results/*.tex` | The six tables of the paper |
| `paper/generated/main-results/*.pdf` | The figures of the paper |
| `paper/generated/behaviour_numbers.tex` | The two sample sizes the text takes from the data |
| `results/` | The tables behind the exhibits, one folder per analysis |
| `results/prose_numbers.csv` | The numbers quoted in the text that are not in a table, each with its source file |

`--check` compares what was just written with the committed copies and lists any difference.
Tables and CSV files should match exactly. Figure PDFs are not compared, because their bytes
depend on the matplotlib version.

### The slow steps

Three steps of the forecast analysis are skipped by default, and their committed outputs in
`results/beliefs/` are used instead: scoring every forecast against a Gaussian-process
benchmark, fitting the belief maps, and the bootstrap of the choice models. To recompute them
as well:

```bash
python -m analysis.reproduce --full --workers 8    # about 5 minutes
```

A full run changes those outputs by at most about 5e-6, from optimizer and floating-point
differences. No table, figure or quoted number changes.

### Where each exhibit comes from

| Exhibit (file in `paper/generated/main-results/`) | Written by | Run folders used |
|---|---|---|
| `overall.tex` (performance under each goal, with reference agents) | `analysis/baselines.py` | `paper-*`, `maxgoal-*` |
| `choice-rewards.tex` | `analysis/choice_rewards.py` | `clicksleft-*` |
| `forecast-accuracy.tex`, `forecast-by-location.tex` | `analysis/beliefs.py`, `belief_summary.py`, `exhibits.py` | `clicksleft-beliefs-*` |
| `narrower-interval.tex`, `novelty-distance.tex` | `analysis/forecast_surfaces.py`, `preferences.py`, `exhibits.py` | `clicksleft-*`, `clicksleft-beliefs-*` |
| `robustness_bars.pdf` | `analysis/robustness.py` | `new-*`, `shuffled-*`, `board-*`, `paper-*`, reference agents |
| `boards.pdf`, `example-paths.pdf`, `coverage.pdf`, `global_by_click.pdf`, `mean_reward.pdf`, `best.pdf`, `peak-outcomes.pdf`, `next-move.pdf` | `analysis/free_play.py`, `exhibits.py` | `paper-*`, `maxgoal-*` |
| `example-tiles-panels.pdf` | `analysis/exhibits.py` | `clicksleft-beliefs-*` |
| `history-performance-panels.pdf`, `history-coverage.pdf` | `analysis/history.py`, `exhibits.py` | `paper-*`, `memory-*` |

The single-peak record result in the text comes from `unrelated-*`
(`results/comparisons/unrelated_record.csv`). All colours and figure styles are set in
`analysis/palette.py`.

## The data

`runs/` holds one folder per run, exactly as the runner wrote it: the configuration, every
request and reply (`calls/*.jsonl`), the landscapes, and the resulting tables.
[`runs/MANIFEST.md`](runs/MANIFEST.md) lists each folder with its experiment, model, call count
and checksum, and describes the file layout.

| Experiment in the paper | Run folders | Model calls |
|---|---|---|
| Matched rounds, reward accumulation | `*_paper-*` | 4 × 4,800 |
| Matched rounds, maximization | `*_maxgoal-*` | 4 × 4,800 |
| New grids | `*_new-*` | 4 × 4,800 |
| Shuffled grids | `*_shuffled-*` | 4 × 4,800 |
| Drawn board | `*_board-*` | 4 × 4,800 |
| Earlier rounds in the prompt | `*_memory-*` | 3 × 4,800 and 2,880 (Sonnet) |
| Record from single-peak grids (Haiku, Luna) | `*_unrelated-*`, with its source `*_peak-*` | 2 × 4,800 and 2 × 1,200 |
| One or 21 clicks left: choices | `*_clicksleft-{model}_*` | 4 × 1,200 |
| One or 21 clicks left: forecasts | `*_clicksleft-beliefs-*` | 4 × 600 |
| Reference agents on new and shuffled grids | `*_wu2018-new_*` | none |

Each arm has a pilot folder and a main folder, and both are data. A few arms logged one to four
extra calls where a reply had to be asked for again.

To check the folders against the code and seeds, without calling a model:

```bash
python -m pipeline.verify runs/2026*     # about 90 seconds; every logged request is rebuilt and compared
python -m pipeline.manifest --check      # the manifest against the folders
```

## Run the experiments again

[`experiment/README.md`](experiment/README.md) gives the prerequisites and the commands.
The main points:

- The models were called through the Claude Code and Codex command-line programs on
  subscriptions, not through API keys. A rerun needs both programs installed and logged in.
- A rerun rebuilds the same prompts, landscapes and noise. The models' replies will differ, so
  expect the same statistics within sampling error, not the same files.
- The models may no longer be served under the same ids. Codex does not report which model
  answered, so the GPT model ids are the ones requested.

## Tests

```bash
pip install pytest
python -m pytest -q      # about 710 tests, no network and no model calls
```

## Things to know when reading the results

- **Lowest reasoning setting.** The Claude models ran at Claude Code's lowest setting (`low`),
  which still uses some reasoning tokens. The GPT models ran with reasoning off.
- **Two oracle agents.** The "GP-UCB, oracle" row of the performance table is a Gaussian-process
  agent with the true length-scale and reward statistics and a tuned exploration weight. The
  oracle in the robustness figure, and the loss of 0.204 quoted for it, is a simpler agent with
  the true length-scale, a fixed exploration weight of 0.5 and the prior of Wu et al.
- **Reference bars in the robustness figure.** The heights of the human-model and random bars
  come from the reference run folders. Their error bars come from a separate simulation of the
  same agents (`results/reference_gaps/`); the two agree within 0.01.
- **Humans on the last click.** The 69% of last clicks on which humans opened a new tile covers
  all 20-click rounds of the 41 participants, not only the 150 boards shown to the models.
- **Tuned exploration weight.** The table's Gaussian-process agents use the best of twelve
  exploration weights on the same rounds, which favours them. `results/baselines/sweep.csv` has
  every weight.

## Repository layout

| Path | Contents |
|---|---|
| `paper/` | LaTeX source, bibliography, style file, generated exhibits and the PDF |
| `runs/` | The run folders and their manifest |
| `data/wu2018/` | Human data, environments and published model fits of Wu et al. (2018) |
| `analysis/` | From run folders to exhibits; `reproduce.py` runs every step in order |
| `results/` | Tables written by the analysis |
| `pipeline/` | The task, prompts, agents, runner and verification |
| `experiment/` | The plan of the 36 arms, the four model configurations, and the rerun guide |
| `tests/` | Tests of the pipeline and the analysis |

## Licence and citation

- Code: MIT ([`LICENSE`](LICENSE)).
- Run folders: CC BY 4.0. The model outputs in them are also subject to the providers' terms;
  see [`runs/MANIFEST.md`](runs/MANIFEST.md).
- `data/wu2018/`: MIT, Copyright (c) 2017 Charley M. Wu and Eric Schulz
  ([`data/wu2018/LICENSE`](data/wu2018/LICENSE)). If you use it, cite
  Wu, C. M., Schulz, E., Speekenbrink, M., Nelson, J. D., and Meder, B. (2018). Generalization
  guides human exploration in vast decision spaces. *Nature Human Behaviour*, 2, 915–924.
