# Running the experiments again

The published run folders in `runs/` hold every model call of the paper. You do not need to run
anything to check or analyse them (see "Checking run folders" below). This section is for
anyone who wants to collect the data again with the same code, prompts, seeds and settings.

### What a rerun reproduces, and what it cannot

A rerun builds the same prompts. The landscapes, the human rounds and boards, the payoff noise
and the order of everything asked are fixed by seeds and by the data in `data/wu2018/`. The
model's replies will differ, because the subscription programs give no control over sampling
(temperature, seed). In the play experiments every prompt contains the earlier choices of the
round, so a rerun's rounds diverge from the published ones after the first different reply.
Expect the same statistics within sampling error, not the same files.

The four reference-agent folders make no model calls and are reproduced exactly: rerunning them
gives byte-identical `trials.csv` files (their SHA-256 values are in `runs/MANIFEST.md`).

### Prerequisites

- Python 3.11 or later and the packages of `pyproject.toml` (`pip install -e .`, or
  `pip install -r requirements.lock` for the exact versions), plus `git`.
- A git checkout of this repository. A run refuses to start if `pipeline/` or `experiment/`
  has uncommitted changes, or files that git is told to ignore (`assume-unchanged`,
  `skip-worktree`), and it records the commit in every run folder. Commit any change you make
  first.
- The two command-line programs the models were called through, installed and logged in to a
  subscription. No API key is used.
  - **Claude Code** (`claude`), logged in to a Claude subscription, for Claude Sonnet 5.5 and
    Claude Haiku 5.5. The published data used version 2.1.322.
  - **Codex CLI** (`codex`), logged in to a ChatGPT subscription, for GPT-6 Luna and GPT-6.1
    Terra. The published data used version 0.174.0-alpha.17.

  Each run folder records the program version and the exact command-line arguments in
  `config.json` (`catalogue`). Before a rerun, check what each program adds around the prompt:

  ```bash
  python -m pipeline.cli context sonnet-5.5-sub-low    # also haiku-5.5-sub-low, luna-sub, terra-sub
  ```

  This command points the program at a local server that records the request and refuses it.
  No model is called.

Environment variables (all optional):

| Variable | Purpose |
|---|---|
| `PIPELINE_CLAUDE_BIN`, `PIPELINE_CODEX_BIN` | Path of the program, if it is not on `PATH` |
| `PIPELINE_WORK_DIR` | Folder in which each call's program process runs. The model is shown this folder's path, so on Windows set it to a neutral folder outside the repository (for example `C:\work`), so that no user name appears in it |
| `PIPELINE_FIVE_HOUR_CAP`, `PIPELINE_SEVEN_DAY_CAP` | Share of the Claude usage windows at which a run pauses (default 0.70 and 0.90) |
| `QUEUE_CODEX_FIVE_HOUR_CAP`, `QUEUE_CODEX_WEEK_CAP`, `QUEUE_POLL_S` | Queue only: percent of the ChatGPT usage windows at which the queue waits (default 85 and 85), and seconds between usage checks (default 900) |

### Start from an empty `runs/` folder

The runner writes new run folders into `runs/` next to the published ones and reads that
folder to find pilots and earlier rounds. An arm that already has a main run folder is refused,
and the single-peak record arms would pick up the published single-peak folders. So move the
published folders out of `runs/` before a full rerun, and keep them for comparison:

```bash
mkdir ../published-runs
mv runs/2026* ../published-runs/
```

Only `pipeline/` and `experiment/` have to be committed, so the run folders themselves may stay
uncommitted.

### Arms and order

`experiment/plan.toml` declares 36 arms, named `<experiment>-<model>`. The model part is
`sonnet`, `haiku`, `luna` or `terra`.

| Paper experiment | Arms | Calls per arm (pilot + main) |
|---|---|---|
| Matched rounds, reward accumulation | `paper-*` (4) | 4,800 (20 people x 8 rounds x 30 clicks) |
| Matched rounds, maximization | `maxgoal-*` (4) | 4,800 |
| New grids | `new-*` (4) | 4,800 |
| Shuffled grids | `shuffled-*` (4) | 4,800 |
| Drawn board | `board-*` (4) | 4,800 |
| Earlier rounds in prompt | `memory-*` (4) | 4,800; `memory-sonnet` 2,880 (12 people) |
| Single-peak play (source of the record) | `peak-haiku`, `peak-luna` | 1,200 (5 participants) |
| Single-peak record | `unrelated-haiku`, `unrelated-luna` | 4,800 |
| One or 21 clicks left: choices | `clicksleft-*` (4) | 1,200 (150 boards x 2 deadlines x 4 asks) |
| One or 21 clicks left: forecasts | `clicksleft-beliefs-*` (4) | 600 (150 boards x 2 deadlines x 2 asks) |

These figures are the counts without retries. A reply that names no valid tile is asked again,
at most three times per decision, so the logged totals can be a few calls higher. The published
totals were up to 4 calls higher per arm and 132,490 in all.

There is one ordering constraint. `peak-haiku` and `peak-luna` must be finished, pilot and main
run, before `unrelated-haiku` and `unrelated-luna` start. Those arms show the single-peak rounds
as the record of earlier rounds, and the run fixes which folders it borrows from when it starts
(`memory_source` in its `config.json`). All other arms are independent, and arms may run at the
same time in separate processes. Each arm takes a lock of its own, so an arm cannot be played
twice at once.

### One arm by hand: pilot, main run, resume

```bash
python -m pipeline.pilot --arm paper-haiku --subscription-only
python -m pipeline.run   --arm paper-haiku --subscription-only
```

- **Pilot.** The pilot plays the arm's first unit: one participant, or one board under one
  deadline. It then checks the call log, including the served model, reasoning tokens, readable
  replies and the reply form. If the checks pass, it writes `pilot_ok.json`. The pilot unit is
  part of the data (`pilot_counts = true`), so the main run plays only the remaining units.
- **Main run.** The main run starts only if a passed pilot with the same settings exists.
- **`--subscription-only`.** This flag refuses any arm whose configuration is not on a
  subscription program, so an unattended command can never use a paid API.
- **Pause and resume.** A run pauses by itself when the Claude account reaches the usage caps
  above, when Codex reports a usage limit, or when replies stop coming for a long time. Every
  call made so far is on disk. Continue the run with:

  ```bash
  python -m pipeline.run --resume runs/<run folder>     # also for an interrupted pilot folder
  ```

  On resume, every logged request is rebuilt and must match exactly. New calls are made only for
  questions that have no logged reply.
- **Stops that need a person.** Some stops are not resumed automatically. One is a reply from
  another model or provider. Another is a Codex reply that reports reasoning tokens although
  reasoning is set to `none`; such a call is logged as void. Look at the message before you
  resume.

### Unattended: the queue

`python -m pipeline.run_queue <chain> <arm> [<arm> ...]` plays a list of arms in order. For
each arm it runs the pilot, the main run and any resumes. It waits out usage caps, checking the
usage every 15 minutes, and logs progress to `runs/_queue/<chain>.log`. It adds
`--subscription-only` itself. Several queues can run at the same time. The published data was
collected this way, with chains per model. For example:

```bash
python -m pipeline.run_queue sonnet paper-sonnet maxgoal-sonnet new-sonnet shuffled-sonnet board-sonnet memory-sonnet clicksleft-sonnet clicksleft-beliefs-sonnet
python -m pipeline.run_queue haiku  peak-haiku unrelated-haiku paper-haiku maxgoal-haiku new-haiku shuffled-haiku board-haiku memory-haiku clicksleft-haiku clicksleft-beliefs-haiku
python -m pipeline.run_queue luna   peak-luna unrelated-luna paper-luna maxgoal-luna new-luna shuffled-luna board-luna memory-luna clicksleft-luna clicksleft-beliefs-luna
python -m pipeline.run_queue terra  paper-terra maxgoal-terra new-terra shuffled-terra board-terra memory-terra clicksleft-terra clicksleft-beliefs-terra
```

Within one chain the arms run in the listed order, so each chain above keeps `peak-*` before
`unrelated-*`.

### Reference agents (no model calls)

The robustness comparison also uses two reference agents on the new grids, each structured and
shuffled. Run these commands one after another: a folder name contains the start time to the
second.

```bash
for agent in human-model random; do
  for structure in structured shuffled; do
    python -m pipeline.run --agent $agent --task wu2018-new --classes rough smooth \
      --goals accumulation --participants 10 --first-participant 0 --structure $structure --tag final
  done
done
```

### Checking run folders

```bash
python -m pipeline.verify runs/<run folder> [runs/<run folder> ...]   # new or published folders
python -m pipeline.verify runs/2026*                                  # every folder in runs/
python -m pipeline.manifest --check                                   # runs/MANIFEST.md against the folders
```

`pipeline.verify` calls nothing and writes nothing. For each folder it checks the following:

- the landscapes, regenerated from the seeds or the human data;
- the hash of every stored prompt part;
- the units the arm declares;
- every logged request, rebuilt and compared exactly;
- every reply, parsed again;
- the served model and the reasoning tokens of every call;
- the tables, rebuilt character by character;
- `summary.json`.

Its exit code is 0 only if every folder passes. Verifying a single-peak record folder needs the
`peak-*` folders it borrows from in the same `runs/`. Verifying all 76 published folders took
about 90 seconds in one process (about 45 seconds with 8 parallel processes) on a desktop
machine.

To check new folders, verify them, then regenerate the listing with `python -m pipeline.manifest`.
To analyse a rerun instead of the published data, point the analysis at the new folders in
`runs/`.

### Time and usage

The published data was collected on 5 and 6 December 2026 with several queues in parallel,
including pauses at usage caps, over about one day of wall time. Times at the plan's worker
counts were as follows:

- Pilots took 10 to 40 minutes.
- Main runs of play arms took 1 to 5 hours each.
- The click and forecast experiments took under 3 hours each.

All calls went through the subscriptions and are logged at a cost of 0. There is no measured
cost for doing the same through paid APIs. Claude Code reports a list-price estimate per call,
which includes its own wrapper tokens. Summed, it gives about $216 for the Sonnet calls and $21
for the Haiku calls (`notional_cost` in `summary.json`). Codex reports no such figure. The
runner also has an OpenRouter API route, but none of the paper's configurations uses it. A
configuration on that route has different request settings, and so would be a different
experiment.

### Limits

- **Model availability.** The models may no longer be served under the same ids, or the same
  id may now serve a different model. Claude Code reports the model that answered, and the
  runner stops if it differs from the one requested. Codex does not report it
  (`model_reported: false` in the logs), so for `gpt-6-luna` and `gpt-6.1-terra` the published
  folders, and any rerun, record the requested id, not a confirmed one.
- **Program versions.** Newer program versions may add different text around the prompt, or
  may reject some of the command-line options the runner passes. In the second case the program
  fails to start and the run stops, and `pipeline/cli.py` has to be adapted. Compare
  `python -m pipeline.cli context <configuration>` and the logged `arguments` with the published
  folders before you treat a rerun as the same experiment.
- **Reasoning settings.** Claude Code cannot switch reasoning off, so the Claude models ran at
  its lowest setting, `low`, and their reasoning tokens are logged. The GPT models ran with
  reasoning `none`.
- **Plan hash.** The published folders record the `plan_hash` of the larger plan they were
  played under, which also contained arms not used in the paper. That value is never checked.
  The arm, configuration and settings hash of each published folder equal those of this
  repository's `experiment/plan.toml`, and the test suite checks this
  (`tests/test_plan.py`).
