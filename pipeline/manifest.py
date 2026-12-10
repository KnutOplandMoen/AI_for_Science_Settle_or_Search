"""`runs/MANIFEST.md`: one row per run folder, with the paper experiment it belongs to.

    python -m pipeline.manifest            # write runs/MANIFEST.md
    python -m pipeline.manifest --check    # recompute it and compare; exit 1 if it differs

Reads only the run folders (`config.json`, `summary.json`, file sizes, the main table) and
calls nothing. Whether the folders themselves are intact is checked by `pipeline.verify`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from .run import RUNS

EXPERIMENTS = (  # arm-name prefix -> the paper's name of the experiment; first match wins
    ("paper-", "Matched rounds, reward accumulation"),
    ("maxgoal-", "Matched rounds, maximization"),
    ("new-", "New grids"),
    ("shuffled-", "Shuffled grids"),
    ("board-", "Drawn board"),
    ("memory-", "Earlier rounds in prompt"),
    ("unrelated-", "Single-peak record"),
    ("peak-", "Single-peak play (source of that record)"),
    ("clicksleft-beliefs-", "One or 21 clicks left: forecasts"),
    ("clicksleft-", "One or 21 clicks left: choices"),
)
TABLES = ("trials.csv", "replays.csv", "probes.csv")  # the main table of a folder: the first present

HEAD = """# Run folders

Every run folder of the paper's experiments, as played (5 and 6 December 2026). Each folder is
checked against the code and the seeds of this repository by `python -m pipeline.verify
runs/<run_id>`, which calls no model. This file is written by `python -m pipeline.manifest`;
`python -m pipeline.manifest --check` recomputes it and compares.

Every arm was first piloted on one unit (one participant, or one board) and then run on the
others. The pilot unit counts as data (`pilot_counts = true` for every arm), so an arm's data
are its pilot folder and its main folder together. The reference folders hold agents that make
no model calls. The arms of `peak-haiku` and `peak-luna` are not analysed in the paper: their
rounds are the record shown in the arms `unrelated-haiku` and `unrelated-luna`, and those
folders name them in `config.json` (`memory_source`); verifying them needs both peak folders.

Model ids are as the run requested them. Claude Code reports the model that answered and it is
logged with every call (`models_used`); Codex does not report it (`model_reported: false`), so
for `gpt-6-luna` and `gpt-6.1-terra` the id is the one requested, not one the service confirmed.

## Folders

Calls: model calls logged (void calls included; `summary.json`). Files and bytes: the whole
folder. SHA-256: of the folder's main table (`trials.csv`, `replays.csv` or `probes.csv`).

| Run folder | Paper experiment | Model | Reasoning | Kind | Calls | Files | Bytes | SHA-256 of main table |
|---|---|---|---|---|---:|---:|---:|---|
"""

TAIL = """
## What a run folder holds

    config.json      what was run: the arm and the model configuration as declared, the
                     program and its exact command-line arguments (`catalogue`), the task, the
                     units, the prompt version and its hash, the settings hash, the code commit
                     and package versions; a memory arm with a borrowed record also names the
                     folders it was taken from (`memory_source`)
    calls/<unit>.jsonl   every model call of one unit, in the order made (schema below)
    prefixes/<sha256>.txt   the fixed part of the prompt (instructions and goal) and, for memory
                     arms, every record block of earlier rounds; each file is named by the
                     SHA-256 of its text, and the call logs refer to it by that name
    landscapes.npz   the landscapes of the folder as arrays
    trials.csv       play arms and reference agents: one row per choice
    replays.csv      "One or 21 clicks left: choices": one row per ask
    probes.csv, probe_states.csv   "One or 21 clicks left: forecasts": one row per judged tile,
                     and the boards they were asked on
    summary.json     counts of the finished run; pilot folders also hold `pilot_ok.json`, the
                     pilot's checks

A unit is a participant (`rough_accumulation_p002`) in play arms and a board with its stated
round length (`rough_accumulation_s012_short` / `_long`) in the other arms.

## One call in `calls/<unit>.jsonl`

One JSON record per call (the full format is in the docstring of `pipeline/run.py`):

    time, kind, unit, round, click, attempt   when and which question: `kind` is decision,
                     replay or probe; for a decision `click` is the click being chosen and
                     `attempt` the number of the reply (a reply that names no valid tile is
                     asked again, at most three times)
    request          backend, model, reasoning, max_tokens, the program's arguments and
                     environment, `instructions` (empty for Claude Code; Codex receives one
                     neutral line) and `messages`: the user content blocks, in which the fixed
                     part is replaced by `{sha256, file: "prefixes/<sha256>.txt"}` and the state
                     of the round is given inline
    response         the program's response reduced to the model, the reply text and finish
                     reason, token usage and content blocks; Claude Code also reports
                     `notional_cost`, `models_used`, `turns` and the account's usage shares
                     (`account_usage`); Codex adds `model_reported: false` and its `notices`
    provider, model, tokens {prompt, cached, output, reasoning}, cost (0.0: subscription
                     calls are not billed), finish_reason, seconds, retries
    parse            what the reply was read as: the tile (or the forecasts) and whether the
                     reply was in the requested form
    void, guard      whether the call was not served as asked (it is then asked again and is
                     not data), and the reason the run stopped after it, if it did

## Licence and terms

The run folders are licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/);
the code of this repository is under the MIT licence (`LICENSE`).

The folders contain prompts written by the authors, task landscapes generated by the authors'
code, logs and derived tables, and text generated by third-party language models: Claude Sonnet
5.5 (`claude-sonnet-5-5`) and Claude Haiku 5.5 (`claude-haiku-5-5`), called through Claude Code
on a Claude subscription, and GPT-6 Luna (`gpt-6-luna`) and GPT-6.1 Terra (`gpt-6.1-terra`),
called through the Codex command-line program on a ChatGPT subscription, between 5 and 6 December
2026 (the dates in the run folders' names). Every model reply is logged as such in the call logs;
none of it was written by people. The licence covers only rights the authors hold; no rights are
claimed in model outputs to the extent that they are not protected by copyright.

Independently of this licence, use of the model outputs may be subject to the terms of the
provider that generated them, which restrict using outputs to develop competing models: for
Anthropic the Consumer Terms (https://www.anthropic.com/legal/consumer-terms, effective
8 October 2025) and Usage Policy (https://www.anthropic.com/legal/aup); for OpenAI the Terms of
Use (https://openai.com/policies/terms-of-use/, effective 1 January 2026) and Usage Policies
(https://openai.com/policies/usage-policies/). Users are responsible for complying with any such
terms. This notice is informational and adds no conditions to the licence.

Folders of arms that play the recorded rounds of the participants of Wu et al. (2018) hold that
study's landscapes, and replays of those participants' boards hold their clicks. That material
stays under its own MIT licence: Copyright (c) 2017 Charley M. Wu & Eric Schulz, full text in
`data/wu2018/LICENSE`, which must accompany it.
"""


def experiment(config: dict) -> str:
    """The paper's name of the experiment a run folder belongs to."""
    if config["arm"] is None:
        grids = "shuffled new grids" if config["structure"] == "shuffled" else "new grids"
        agent = {"human-model": "human model"}.get(config["agent"], config["agent"])
        return f"Reference agent ({agent}, {grids})"
    name = config["arm"]["name"]
    return next(label for prefix, label in EXPERIMENTS if name.startswith(prefix))


def row(folder: Path) -> tuple[list[str], int, int, int]:
    """The table row of a run folder, with its calls, files and bytes."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    files = [path for path in folder.rglob("*") if path.is_file()]
    size = sum(path.stat().st_size for path in files)
    table = next(folder / name for name in TABLES if (folder / name).exists())
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    model = config["configuration"]
    kind = {"pilot": "pilot (data)", "reference": "reference"}.get(config["kind"], "main")
    calls = int(summary["calls"])
    cells = [f"`{folder.name}`", experiment(config), model["slug"] if model else "none",
             model["reasoning"] if model else "-", kind, str(calls), str(len(files)), str(size),
             f"`{table.name}` `{digest}`"]
    return cells, calls, len(files), size


def build(runs_dir: Path = RUNS) -> str:
    """The text of `runs/MANIFEST.md` for the run folders in `runs_dir`."""
    lines, totals = [], [0, 0, 0]
    folders = sorted(path.parent for path in runs_dir.glob("*/config.json"))
    for folder in folders:
        cells, *counts = row(folder)
        lines.append("| " + " | ".join(cells) + " |")
        totals = [a + b for a, b in zip(totals, counts)]
    total = f"| {len(folders)} folders | | | | | {totals[0]} | {totals[1]} | {totals[2]} | |"
    return HEAD + "\n".join(lines) + "\n" + total + "\n" + TAIL


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare with the file instead of writing it")
    parser.add_argument("--runs", default=str(RUNS), help="the runs folder (default: runs/)")
    args = parser.parse_args(argv)
    runs_dir = Path(args.runs)
    path = runs_dir / "MANIFEST.md"
    text = build(runs_dir)
    if not args.check:
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path}")
        return
    stored = path.read_text(encoding="utf-8") if path.exists() else ""
    if stored != text:
        old, new = set(stored.splitlines()), set(text.splitlines())
        differing = sorted((old ^ new))[:10]
        sys.exit(f"{path} differs from the run folders; lines that differ (up to 10):\n" + "\n".join(differing))
    print(f"{path} matches the {text.count(chr(10) + '| `')} run folders")


if __name__ == "__main__":
    main()
