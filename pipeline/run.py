"""Play the task and log everything.

    python -m pipeline.run --arm <name>              # a paid arm of experiment/plan.toml
    python -m pipeline.run --resume runs/<run_id>    # continue an interrupted run
    python -m pipeline.run --agent random --task wu2018 --classes rough smooth \
        --goals accumulation --structure structured --participants 10 --tag reference
    python -m pipeline.run --agent human-model --rounds human --first-participant 1 \
        --participants 80        # a free agent on the recorded rounds of the human participants

A run consists of units. In a play arm a unit is a participant: one environment class, one
goal and one seed `k`; participant `k` of a class meets the same rounds whatever the agent,
the goal and the prompt. A round is the human procedure: see the revealed tiles, choose a
tile, see its points, choose again, until the clicks are used up. A reply that names no valid
tile is asked again; after three invalid replies in a row the round ends early and is
flagged. With `rounds = "human"` the participants are human participants of Wu et al. (2018)
and the model plays their recorded rounds; its prompt shows no example grids, because which
ones a participant saw was not recorded. A memory arm (`memory`, see `Memory`) shows the
record of earlier grids with every decision of a grid, as a context block of the request.

Arms of other kinds have other units and are played by their own module through the same
call path, budget, guards, logs and resume: belief probes and replays (`pipeline.probes`, a
unit is a state of a round).

A configuration with a subscription backend (`pipeline.cli`) is played the same way; its
calls are not billed, are booked at a cost of 0, and its responses are logged as the program
records them (`cli.read_claude`, `cli.read_codex`).

A run of an arm needs the arm in `experiment/plan.toml`, committed code (`pipeline/` and
`experiment/` without uncommitted changes) and a passed pilot of the same settings
(`python -m pipeline.pilot --arm <name>`).

Budgets. An arm may spend its budget, summed over all its run folders. All arms together may
spend the project limit; arms started from one process share one guarded project budget.
Every amount booked is also appended to `runs/ledger.jsonl` (time, arm, run folder, unit,
dollars). The ledger only grows: if a log or a unit is removed from a run folder, the arm's
spending is still what the ledger says (`spending`). Calls of a subscription backend cost 0
and are not booked (`book_call`). Every append holds the lock file `runs/ledger.lock`, so
that processes booking at the same time never interleave their lines (`book`).

Locks. While a run folder is played, the process holds an operating-system lock on its file
`lock`, so no second process can write to the folder. While any paid run is played, the
process also holds the lock of the runs folder (`runs/lock`): paid arms of a second process
are refused, because each process would count the project's spending on its own. The locks
end with the process, so a crash leaves nothing to clean up. Arms of a subscription backend
cost nothing and do not take the lock of the runs folder: several processes may play them
(and their pilots) in one runs folder at the same time, each in run folders of its own. Every
arm, of any backend, takes a lock of its own (`runs/_locks/<arm>.lock`, `arm_played`) while its
pilot or main run is started or played, so that one arm is never played by two processes.

Crashes. Every line of a call log is flushed and synced to disk when it is written; every
other file is written under a temporary name and then renamed, so it is either absent or
whole. Before a request is sent, an intent line with the amount reserved for it is written;
whatever comes back is written after it. If the process dies while the request is in flight,
or while the line of its outcome is being written, the intent has no outcome in the log: it
then counts as a void call at the reserved amount, because the provider may have served and
billed the request. A line cut while being written leaves the log with an unterminated last
line; every reader tolerates it and never takes it for data, and on resume the fragment is
moved to `calls/<unit>.torn` (one JSON line: time, fragment) and the question is asked again.

Run folder `runs/<run_id>/`
    config.json      what was run: arm, configuration, the endpoint's catalogue entry at the
                     start, task, units, git commit, hashes of prompt, plan, settings and
                     of the human data in `data/wu2018/`, package versions
    prefixes/        the fixed part of each unit's prompt, and every context block (the record
                     of earlier grids of a memory arm), stored once, named by its SHA-256
    calls/<unit>.jsonl   the API calls of the unit, in the order made (schema below)
    landscapes.npz   the landscapes of every class played, as arrays `[pool, *shape]`
    trials.csv       play arms: one row per choice (`TRIAL_COLUMNS`); click 0 is the free
                     start tile. If a round ended early, its last row is the click that got
                     no valid reply (no tile, `valid` false) and all its rows are flagged
    probes.csv, probe_states.csv, replays.csv   the tables of the other kinds
    summary.json     counts, cost and shares of the finished run
    lock             held while the folder is played (see Locks)

A call in `calls/<unit>.jsonl` is written in steps, so that a paid call is on disk before
anything is done with its reply. Before every request that is sent, the intent line:
    intent         [kind, round, click, attempt] of the question
    time, reserved UTC time, and the dollars reserved for the request
After a request that failed and was not billed as far as can be known (no response, an error
status or a body without tokens or cost), the line that ends it at no cost:
    unbilled       the same [kind, round, click, attempt]
    why            the category of the failure, e.g. "HTTP 503"
After a request that was answered, the record line, as soon as the response has arrived:
    time           UTC, ISO 8601
    kind           decision | probe | replay
    unit, round, click, attempt   which question of the unit this is. For decisions: the
                   round, the click being chosen and the number of the reply (1..3). Other
                   kinds: the round and number of revealed tiles of the state, and the number
                   of the ask or item
    request        the complete request body; the text of the fixed part and of a context
                   block is replaced by its SHA-256 and the path of the stored prefix file
    response       the response body reduced to the fields listed in `llm.scrub`: model,
                   provider, the choices' messages and finish reasons, the usage numbers
    provider, model   as the response names them
    tokens         prompt, cached, output, reasoning
    cost           dollars, as billed. If the response reports no positive cost: the amount
                   reserved for the call (`guard` then says so)
    reserved       dollars reserved in the budget before the call (`reservation`): an upper
                   bound on its price
    finish_reason, seconds, retries (transient failures before the reply; never data)
Then, once the reply has been parsed and checked, the completion line:
    completes      [kind, round, click, attempt] of the record line directly before it
    parse          what the parser made of the reply
    void           true if the call was not served as asked (wrong provider or model,
                   reasoning although switched off). Such a call records the spending, is
                   not data, and its question is asked again when the run resumes
    guard          the reason the run stopped after this call, if it did
A response that is not a model reply but was billed (`llm.Failure`, e.g. a call the provider
ended with `finish_reason` "error", or an error status that reports tokens) is written as one
line that has both parts, `void` true, `parse` null and a field `failure` with the reason; the
question is then asked again. A request whose response never arrived, or arrived with status
200 and a body that is not JSON, is written the same way, with an empty response and the
amount reserved for the call as its cost, because the provider may have billed it.
`read_calls` returns the two lines as one record. If the process dies between them, the
record has no completion (`parse`, `void` and `guard` are None): its cost counts, and the
next resume parses and checks the logged reply and writes the completion; the reply is never
asked for again and never lost.

A run also stops when `NO_ANSWER_PATIENCE` replies in a row of a unit hold text but no answer
line: the replies stay data, and a person looks at them before more is paid for.

`call_and_log` is the only function that calls the API. Parsing and guards run after the
record line is written, so every paid call is on record before a run stops, whatever the
reply contains. A reply cut off at the output limit is data like any reply; the run stops at
such a reply only when more than 1% of the arm's calls so far (and at least three) ended at
the limit, because the limit then shapes the data.

Resuming replays the run from the start: every logged request is rebuilt from the seeds and
must equal the logged one exactly, every logged reply is parsed again, and new calls are made
only for questions that have no logged reply, and only once every logged reply of the unit
has been used (a unit asks its questions in a fixed order, so a gap in a log is damage). `pipeline.verify` does the same with no client
at all.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from . import agents, llm, prompt
from .plan import (CLI_BACKENDS, EXPERIMENT, PLAY_KINDS, PROJECT_LIMIT, ROUNDS, Arm, Model, Plan, PlanError,
                   arm_from_record, load_plan, model_from_record, plan_hash)
from .task import STRUCTURES, TASKS, ParticipantPlan, Round, TaskSpec, make_participant, pool, stream

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
MAX_ATTEMPTS = 3  # replies per decision before the round is ended
CACHE_PATIENCE = 12  # calls of a unit without a cache hit before the run stops
NO_ANSWER_PATIENCE = 12  # replies in a row with text but no answer line before the run stops
LIMIT_SHARE = 0.01  # share of an arm's calls that may end at the output limit
LIMIT_MIN_CALLS = 3  # calls at the limit below which the run never stops for it
RESERVED_TOKENS_PER_CHARACTER = 1.0  # prompt tokens assumed per character when reserving for a call
RESERVED_EXTRA_TOKENS = 64  # and for what the provider wraps around the message
LOST = "no outcome on record: the process ended while the request was in flight"
CALL_KINDS = ("decision", "probe", "replay")
TRIAL_COLUMNS = ["participant", "env_class", "goal", "structure", "round", "horizon", "click", "tile",
                 "shape", "z_true", "z", "shown", "env_id", "scale", "valid", "attempts",
                 "round_ended_early", "agent"]


class RunStopped(RuntimeError):
    """Another unit of the run hit a fatal error; this one stops before its next call."""


class ResumeMismatch(RuntimeError):
    """A logged call differs from what the current code and seeds would send or read, or a
    call is needed that the log does not hold and no client is available."""


class DamagedLog(ResumeMismatch):
    """A call log is not a sequence of record lines, each followed by its completion."""


class Locked(RuntimeError):
    """Another process is using the run folder, or playing paid arms in the runs folder."""


# --------------------------------------------------------------------------------------
# The one call path
# --------------------------------------------------------------------------------------


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def question_key(line: dict) -> tuple[str, int, int, int]:
    """What identifies the question of a logged call within its unit."""
    return line["kind"], line["round"], line["click"], line["attempt"]


REPLACE_WAITS_S = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)  # waits between tries of a refused replace


def write_atomic(path: Path, data: bytes) -> None:
    """Write a file so that it is either absent (or as before) or complete: the bytes go to
    a temporary file in the same folder, are synced to disk, and the file is renamed.

    The temporary name holds the process and the thread, so that writers of the same file in
    several threads or processes (units that share a fixed part of their prompt, runs of
    subscription arms in one runs folder) never write into each other's temporary file.

    Windows refuses to replace a file that is open elsewhere (another thread writing the same
    stored prefix, a reader, a spreadsheet program). If the file there already holds exactly
    these bytes, nothing is left to do. Otherwise the replace is tried again for about a
    second, and then `PermissionError` is raised: a file is never silently left as it was."""
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    with temporary.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    for wait in (*REPLACE_WAITS_S, None):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if _holds(path, data):
                temporary.unlink(missing_ok=True)
                return
            if wait is None:
                temporary.unlink(missing_ok=True)
                raise
            time.sleep(wait)


def _holds(path: Path, data: bytes) -> bool:
    """True if the file at `path` exists and holds exactly `data`."""
    try:
        return path.read_bytes() == data
    except OSError:
        return False


def append_line(path: Path, record: dict) -> None:
    """Append one JSON line and sync it to disk. The line is ASCII with escapes, so that any
    text a model returns, half characters included, is stored and read back unchanged."""
    with path.open("a", encoding="ascii", newline="\n") as file:
        file.write(json.dumps(record) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _lost_call(path: Path, intent: dict) -> dict:
    """The record of a request whose outcome is not in the log: a void call that cost what
    was reserved for it."""
    kind, round_index, click, attempt = intent["intent"]
    return {"time": intent["time"], "kind": kind, "unit": path.stem, "round": round_index, "click": click,
            "attempt": attempt, "request": None, "response": {}, "provider": "", "model": "",
            "tokens": {"prompt": 0, "cached": 0, "output": 0, "reasoning": 0}, "cost": intent["reserved"],
            "reserved": intent["reserved"], "finish_reason": "None", "seconds": 0.0, "retries": [],
            "failure": LOST, "lost": True, "parse": None, "void": True, "guard": None}


def read_log(path: Path) -> tuple[list[dict], str]:
    """The calls of a log, oldest first, and its unterminated last line ("" if it has none).

    Each call is returned as one record: its record line with `parse`, `void` and `guard`
    from its completion line. A call without completion has None in the three fields; it can
    only be the last call of a log. An intent line whose request has no outcome in the log
    (the process ended, or the outcome's line was cut, while the request was in flight) is
    returned as a void call that cost the reserved amount (`lost` true). A last line without
    a line end was being written when the process died; it is returned as text and is not a
    line of the log. Raises `DamagedLog` for anything else that is not the sequence
    described in the module text.
    """
    if not path.exists():
        return [], ""
    body, _, tail = path.read_bytes().decode("utf-8", errors="replace").rpartition("\n")
    calls: list[dict] = []
    intent: dict | None = None  # a request sent whose outcome has not been read yet
    for number, text in enumerate(body.split("\n"), start=1):
        if not text.strip():
            continue
        where = f"{path.name}, line {number}"
        try:
            record = json.loads(text)
        except ValueError as error:
            raise DamagedLog(f"{where}: not a JSON record") from error
        if not isinstance(record, dict):
            raise DamagedLog(f"{where}: not a JSON record")
        last_open = bool(calls) and calls[-1]["void"] is None
        if "completes" in record:
            if not last_open or list(question_key(calls[-1])) != record["completes"]:
                raise DamagedLog(f"{where}: a completion without its record line")
            calls[-1].update(parse=record["parse"], void=record["void"], guard=record["guard"])
        elif last_open:
            raise DamagedLog(f"{where}: the call before it has no completion")
        elif "intent" in record:
            if intent is not None:
                calls.append(_lost_call(path, intent))
            intent = record
        elif "unbilled" in record:
            if intent is None or intent["intent"] != record["unbilled"]:
                raise DamagedLog(f"{where}: the end of a request that was never begun")
            intent = None
        elif "kind" in record:
            if intent is not None and intent["intent"] != list(question_key(record)):
                raise DamagedLog(f"{where}: the record of another request than the one begun")
            intent = None
            calls.append({"parse": None, "void": None, "guard": None, **record})
        else:
            raise DamagedLog(f"{where}: not a line of a call log")
    if intent is not None:
        calls.append(_lost_call(path, intent))
    return calls, tail


def read_calls(path: Path) -> list[dict]:
    """The calls of a log, oldest first (see `read_log`)."""
    return read_log(path)[0]


def read_torn(path: Path) -> list[dict]:
    """The fragments set aside from a call log (`<unit>.torn` next to it), oldest first."""
    torn = path.with_suffix(".torn")
    if not torn.exists():
        return []
    return [json.loads(line) for line in torn.read_text(encoding="ascii").splitlines() if line]


def unreadable_lines(run_dir: Path) -> int:
    """Number of log lines of a run folder that were cut while being written: the fragments
    set aside, and unterminated last lines that are still in a log."""
    count = 0
    for log in sorted((run_dir / "calls").glob("*.jsonl")):
        tail = read_log(log)[1]
        aside = read_torn(log)
        count += len(aside) + bool(tail and not (aside and aside[-1]["fragment"] == tail))
    return count


class Lock:
    """An operating-system lock on a file, held from `acquire` to `release` or to the end of
    the process, whichever comes first. A second holder, in this or another process, is
    refused with `Locked`."""

    def __init__(self, path: Path, what: str) -> None:
        self.path, self.what = path, what
        self._file: io.BufferedRandom | None = None

    def acquire(self, wait: float = 0.0) -> None:
        """Take the lock. While another holder has it, try again for up to `wait` seconds;
        then raise `Locked`."""
        deadline = time.monotonic() + wait
        file = self.path.open("a+b")
        while True:
            try:
                file.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                if time.monotonic() < deadline:
                    time.sleep(0.002)
                    continue
                file.close()
                raise Locked(f"{self.what} is in use by another run (lock file {self.path.name})") from error
            self._file = file
            return

    def release(self) -> None:
        if self._file is not None:
            self._file.close()  # closing the file ends the lock
            self._file = None

    def __enter__(self) -> Lock:
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


def at_limit(line: dict, max_tokens: int) -> bool:
    """True if a logged reply ended at the output limit.

    Codex takes no output limit (the configured value is only recorded), so there the token
    count says nothing and only the reported reason counts.
    """
    if line["finish_reason"] == "length":
        return True
    return (line.get("request") or {}).get("backend") != "codex-cli" and line["tokens"]["output"] >= max_tokens


class LimitCounter:
    """Counts the calls of an arm and those that ended at the output limit, across threads."""

    def __init__(self, calls: int = 0, limited: int = 0) -> None:
        self.calls, self.limited = calls, limited
        self._lock = threading.Lock()

    def add(self, limited: bool) -> tuple[int, int]:
        with self._lock:
            self.calls += 1
            self.limited += limited
            return self.calls, self.limited


_PREFIX_LOCK = threading.Lock()


@dataclasses.dataclass
class Unit:
    """What every call of one unit shares: where it is logged, who is asked, the fixed part
    of the prompt, and the budget it draws on. `client` is None when a run is only replayed
    from its logs."""

    run_dir: Path
    name: str
    model: Model
    entry: dict  # catalogue entry of the endpoint (prices)
    client: llm.Client | None
    budget: llm.Budget
    prefix: str
    stop: threading.Event = dataclasses.field(default_factory=threading.Event)
    limits: LimitCounter = dataclasses.field(default_factory=LimitCounter)
    calls: int = 0  # calls made in this process, for the cache guard
    cache_hits: int = 0
    unanswered: int = 0  # replies in a row, in this process, with text but without an answer line
    arm: str = ""  # the arm's name, for the ledger

    def __post_init__(self) -> None:
        self.prefix_sha = sha256(self.prefix)
        self.prefix_file = f"prefixes/{self.prefix_sha}.txt"
        self.log_path = self.run_dir / "calls" / f"{self.name}.jsonl"
        stored = self.run_dir / self.prefix_file
        with _PREFIX_LOCK:  # units of one run that share a fixed part store it once
            if not stored.exists():
                if self.client is None:
                    raise ResumeMismatch(f"{self.name}: the fixed part of its prompt is not among the "
                                         f"stored prefixes ({self.prefix_file})")
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                stored.parent.mkdir(parents=True, exist_ok=True)
                write_atomic(stored, self.prefix.encode("utf-8"))
            elif stored.read_bytes() != self.prefix.encode("utf-8"):
                raise ResumeMismatch(f"{self.name}: the stored prefix {self.prefix_file} is not the fixed "
                                     f"part of the prompt it is named after")
        self.logged: dict[tuple[str, int, int, int], dict] = {}
        self.open: dict[tuple[str, int, int, int], dict] = {}  # paid, not yet parsed and checked
        calls, tail = read_log(self.log_path)
        if tail:
            if self.client is None:
                raise ResumeMismatch(f"{self.name}: the call log ends in an unterminated line; resuming "
                                     f"the run sets it aside")
            self._set_aside(tail)
        self.order: dict[tuple[str, int, int, int], int] = {}  # position of each logged reply in the log
        self.position = -1  # position of the last reply replayed
        for position, line in enumerate(calls):
            key = question_key(line)
            if line["void"]:
                continue
            self.order[key] = position
            if key in self.logged:
                raise ResumeMismatch(f"{self.name}: two logged replies to one question ({key[0]}, round "
                                     f"{key[1]}, click {key[2]}, attempt {key[3]})")
            (self.open if line["void"] is None else self.logged)[key] = line
        self.replayed: set[tuple[str, int, int, int]] = set()

    def _set_aside(self, tail: str) -> None:
        """Move the unterminated last line of the log to `<unit>.torn`. What the cut line
        may have cost is counted through the intent line before it (`read_log`)."""
        aside = read_torn(self.log_path)
        if not (aside and aside[-1]["fragment"] == tail):  # else: set aside before a crash
            append_line(self.log_path.with_suffix(".torn"), {"time": utc_now(), "fragment": tail})
        whole = self.log_path.read_bytes()
        write_atomic(self.log_path, whole[: whole.rindex(b"\n") + 1] if b"\n" in whole else b"")

    def write(self, record: dict) -> None:
        """Append one line to the unit's call log."""
        append_line(self.log_path, record)

    def logged_request(self, body: dict) -> dict:
        """The request body as it is logged: the fixed part by hash and file, not by text.

        The same holds for a context block (every text block between the first and the last):
        it is stored once among the prefixes and logged by hash and file.
        """
        logged = json.loads(json.dumps(body))
        blocks = logged["messages"][0]["content"]
        first = blocks[0]
        del first["text"]
        first.update(sha256=self.prefix_sha, file=self.prefix_file)
        for block in blocks[1:-1]:
            digest = sha256(block.pop("text"))
            block.update(sha256=digest, file=f"prefixes/{digest}.txt")
        return logged

    def store_context(self, context: str) -> None:
        """Keep a context text among the stored prefixes (once; it is named by its hash)."""
        stored = self.run_dir / "prefixes" / f"{sha256(context)}.txt"
        with _PREFIX_LOCK:
            if stored.exists():
                return
            if self.client is None:
                raise ResumeMismatch(f"{self.name}: a context of its prompt is not among the stored prefixes "
                                     f"(prefixes/{stored.name})")
            write_atomic(stored, context.encode("utf-8"))

    def ask(self, kind: str, state: str, *, round_index: int, click: int, attempt: int,
            parse: Callable[[str], dict], context: str = "") -> dict:
        """The log line of one question: from the log if it is there, else from a new call.

        A logged line is used only if its request equals the request that would be sent now
        and its reply is parsed as it was; otherwise `ResumeMismatch`. `context` is text that
        stands between the fixed part and the state (see `llm.request_body`).
        """
        key = (kind, round_index, click, attempt)
        where = f"{self.name}, {kind}, round {round_index}, click {click}, attempt {attempt}"
        if context:
            self.store_context(context)
        if key in self.open:
            if self.client is None:
                raise ResumeMismatch(f"{where}: the logged reply was never parsed and checked; resume "
                                     f"the run to complete it")
            line = self.open.pop(key)
            if line["request"] != self.logged_request(llm.request_body(self.model, self.prefix, state, context)):
                raise ResumeMismatch(f"{where}: the logged request differs from the request rebuilt from "
                                     f"the seeds and the current code")
            try:
                complete(self, line, parse)
            finally:
                if line["void"] is False:
                    self.logged[key] = line
        line = self.logged.get(key)
        if line is None:
            if self.client is None:
                raise ResumeMismatch(f"{where}: the log holds no reply to this question")
            ahead = len(self.logged) - len(self.replayed) + len(self.open)
            if ahead:
                raise ResumeMismatch(f"{where}: the log holds no reply to this question but {ahead} "
                                     f"to questions that come after it; a log is only ever continued "
                                     f"at its end")
            return call_and_log(kind, self, state, round_index=round_index, click=click, attempt=attempt,
                                parse=parse, context=context)
        expected = self.logged_request(llm.request_body(self.model, self.prefix, state, context))
        if line["request"] != expected:
            raise ResumeMismatch(f"{where}: the logged request differs from the request rebuilt from "
                                 f"the seeds and the current code")
        if parse(reply_text(line)) != line["parse"]:
            raise ResumeMismatch(f"{where}: the logged reply is parsed differently now")
        if self.order[key] < self.position:
            raise ResumeMismatch(f"{where}: the logged reply stands before the reply to an earlier question; "
                                 f"a log holds its calls in the order they were made")
        self.position = self.order[key]
        self.replayed.add(key)
        return line


def logged_reply(response: dict, seconds: float = 0.0, retries: Sequence[str] = ()) -> llm.Reply:
    """The reply in a logged response, read as it was read when the call was made: an API
    response by `llm.read_reply`, the record of a subscription program by `cli.logged_reply`."""
    if isinstance(response, dict) and response.get("backend") in CLI_BACKENDS:
        from . import cli

        return cli.logged_reply(response, seconds, retries)
    return llm.read_reply(response, seconds, retries)


def provider_name(model: Model, entry: dict) -> str:
    """The provider a reply must name: the catalogue's name of the pinned endpoint, or for a
    subscription backend the vendor (also where an older entry does not record it)."""
    return str(entry.get("provider_name") or (model.provider if model.subscription else ""))


def reply_text(line: dict) -> str:
    """The model's text in a logged call."""
    return logged_reply(line["response"]).text


def reservation(entry: dict, model: Model, prefix: str, state: str, context: str = "") -> float:
    """Dollars reserved for one call: an upper bound on what it can cost.

    The prompt is counted as one token per character plus `RESERVED_EXTRA_TOKENS` (a token
    is at least one character; prompts of numbers and coordinates come close to that, far
    above the usual one token per four characters), every prompt token at the dearer of the
    plain and the cache-writing price, and the whole output limit at the output price. A
    call that costs more than this was not priced as the catalogue says; a guard stops the
    run when that happens.
    """
    characters = len(prefix) + len(context) + len(state)
    prompt_tokens = math.ceil(RESERVED_TOKENS_PER_CHARACTER * characters) + RESERVED_EXTRA_TOKENS
    return llm.list_price(entry, prompt_tokens, model.max_tokens)


def _guards(unit: Unit, reply: llm.Reply, limited: bool, cost: float,
            reserved: float | None) -> tuple[bool, str | None]:
    """Check a reply against what was asked and expected. Returns (void, reason to stop).
    `cost` is what was booked for the call and `reserved` what had been reserved for it."""
    try:
        llm.check_reply(unit.model, reply, provider_name(unit.model, unit.entry))
    except llm.FatalAPIError as error:
        return True, str(error)
    if reserved is not None and cost > reserved + 1e-9:
        return False, (f"{unit.model.name}: a call cost ${cost:.6f}, more than the ${reserved:.6f} reserved "
                       f"for it; the reservation is meant as an upper bound, so the budget is not safe")
    overdrawn = unit.budget.overdrawn()
    if overdrawn is not None:
        return False, f"{unit.model.name}: {overdrawn}"
    if not reply.cost_known and not unit.model.subscription:  # a subscription call costs nothing
        return False, (f"{unit.model.name}: the response reports no cost ({reply.prompt_tokens} prompt "
                       f"tokens, cost {reply.cost}); the amount reserved for the call was booked instead, "
                       f"and the run stops because spending cannot be counted without cost reports")
    listed = llm.list_price(unit.entry, reply.prompt_tokens, reply.output_tokens)
    if reply.cost > llm.COST_TOLERANCE * listed + 1e-6:
        return False, (f"{unit.model.name}: a call cost ${reply.cost:.6f}, more than "
                       f"{llm.COST_TOLERANCE} times its list price ${listed:.6f}")
    calls, limited_calls = unit.limits.add(limited)
    if limited and limited_calls >= LIMIT_MIN_CALLS and limited_calls > LIMIT_SHARE * calls:
        return False, (f"{unit.model.name}: {limited_calls} of {calls} calls of the arm ended at the "
                       f"output limit of {unit.model.max_tokens} tokens")
    if unit.model.cache != "none":
        unit.calls += 1
        unit.cache_hits += reply.cached_tokens > 0
        if unit.calls >= CACHE_PATIENCE and unit.cache_hits == 0:
            return False, (f"{unit.model.name}: no prompt-cache hit in {unit.calls} calls of {unit.name}; "
                           f"every call is billed in full")
    if reply.stop is not None:  # a subscription backend: the account's usage reached its cap (checked last)
        return False, f"{unit.model.name}: {reply.stop}"
    return False, None


def call_and_log(kind: str, unit: Unit, state: str, *, round_index: int, click: int, attempt: int,
                 parse: Callable[[str], dict], context: str = "") -> dict:
    """Make one API call, write its log line, apply the guards, and return the line.

    `state` is the changing part of the prompt and `context` what stands between the fixed
    part and the state, if anything; `parse` turns the reply text into the JSON-ready record
    stored under `parse`. The record line is written before the reply is
    parsed or checked. Before the call an upper bound on its price is reserved in the budget
    (`reservation`); after it the reported cost is booked, or the reserved amount if the
    response reports no cost. Raises `FatalAPIError` (after logging) if a guard fires,
    `BudgetExceeded` before the call if a budget could be exceeded, `RunStopped` if the run
    is already stopping.
    """
    if kind not in CALL_KINDS:
        raise ValueError(f"unknown kind of call {kind!r}")
    if unit.client is None:
        raise ResumeMismatch(f"{unit.name}: no client to make a call with")
    if unit.stop.is_set():
        raise RunStopped(unit.name)
    body = llm.request_body(unit.model, unit.prefix, state, context)
    worst = reservation(unit.entry, unit.model, unit.prefix, state, context)

    def record(reply: llm.Reply, cost: float) -> dict:
        return {
            "time": utc_now(),
            "kind": kind,
            "unit": unit.name,
            "round": round_index,
            "click": click,
            "attempt": attempt,
            "request": unit.logged_request(body),
            "response": reply.raw if unit.model.subscription else llm.scrub(reply.raw),
            "provider": reply.provider,
            "model": reply.model,
            "tokens": {"prompt": reply.prompt_tokens, "cached": reply.cached_tokens,
                       "output": reply.output_tokens, "reasoning": reply.reasoning_tokens},
            "cost": cost,
            "reserved": worst,
            "finish_reason": reply.finish_reason,
            "seconds": round(reply.seconds, 3),
            "retries": list(reply.retries),
        }

    key = [kind, round_index, click, attempt]
    reserved = in_flight = False

    def send() -> None:
        """Put on record that a request is about to be sent, with what is reserved for it."""
        nonlocal in_flight
        unit.write({"intent": key, "time": utc_now(), "reserved": worst})
        in_flight = True

    def failed(failure: llm.Failure) -> None:
        """Put the end of a failed request on record. If it was or may have been billed:
        book it, log it as a void call, and reserve again for the retry."""
        nonlocal reserved, in_flight
        if failure.cost == 0:
            unit.write({"unbilled": key, "why": failure.why})
            in_flight = False
            return
        cost = worst if failure.cost is None else failure.cost
        unit.budget.commit(worst, cost)
        reserved = False
        unit.write({**record(llm.read_reply(failure.raw), cost), "failure": failure.why,
                    "parse": None, "void": True, "guard": None})
        book_call(unit, cost)
        in_flight = False
        unit.budget.reserve(worst)
        reserved = True

    unit.budget.reserve(worst)
    reserved = True
    try:
        reply = unit.client.complete(body, on_failure=failed, timeout_s=llm.timeout_for(unit.model), on_send=send)
    except BaseException:
        if reserved:  # a request still in flight counts as the log will count it: at the reserved amount
            unit.budget.commit(worst, worst if in_flight else 0.0)
        raise
    cost = reply.cost if reply.cost_known else worst
    unit.budget.commit(worst, cost)
    line = record(reply, cost)
    unit.write(line)
    book_call(unit, cost)
    line.update(parse=None, void=None, guard=None)
    complete(unit, line, parse)
    return line


def complete(unit: Unit, line: dict, parse: Callable[[str], dict]) -> None:
    """Parse and check the reply of a call whose record line is on disk, fill `parse`, `void`
    and `guard` into `line` and write the completion line. Raises `FatalAPIError` if a guard
    fires. Used right after a call and, for a call left without completion, on resume."""
    reply = logged_reply(line["response"], line["seconds"], line["retries"])
    parsed = parse(reply.text)
    void, guard = _guards(unit, reply, at_limit(line, unit.model.max_tokens), line["cost"], line.get("reserved"))
    # Text that never holds the answer line, reply after reply, more likely shows that the
    # replies are not read as the model wrote them (or that the model has not understood the
    # form) than a choice of the model: a person should look before more is paid for.
    silent = isinstance(parsed, dict) and parsed.get("reason") == "no_answer" and bool(reply.text.strip())
    unit.unanswered = unit.unanswered + 1 if silent else 0
    if guard is None and unit.unanswered >= NO_ANSWER_PATIENCE:
        guard = (f"{unit.model.name}: {unit.unanswered} replies in a row of {unit.name} hold text but no "
                 f"line with ANSWER:; look at the logged replies before the run goes on")
    unit.write({"completes": list(question_key(line)), "parse": parsed, "void": void, "guard": guard})
    line.update(parse=parsed, void=void, guard=guard)
    if guard is not None:
        raise llm.FatalAPIError(guard)


def decision_record(text: str, shape: Sequence[int]) -> dict:
    """The parse record of a decision reply."""
    parsed = prompt.parse_reply(text, shape)
    return {"tile": parsed.tile, "reason": parsed.reason, "strict": parsed.strict}


# --------------------------------------------------------------------------------------
# An arm in a run folder
# --------------------------------------------------------------------------------------


@dataclasses.dataclass
class ArmRun:
    """An arm being played into a run folder: what the units of the run share."""

    run_dir: Path
    arm: Arm
    model: Model
    entry: dict
    client: llm.Client | None  # None: replay from the logs only
    budget: llm.Budget
    stop: threading.Event = dataclasses.field(default_factory=threading.Event)
    limits: LimitCounter = dataclasses.field(default_factory=LimitCounter)
    opened: list[Unit] = dataclasses.field(default_factory=list)  # every unit opened so far

    def unit(self, name: str, prefix: str) -> Unit:
        unit = Unit(self.run_dir, name, self.model, self.entry, self.client, self.budget, prefix,
                    self.stop, self.limits, arm=self.arm.name)
        self.opened.append(unit)
        return unit


def rounds_plan(spec: TaskSpec, rounds: str, env_class: str, k: int, structure: str) -> ParticipantPlan:
    """The rounds of participant `k`: generated from the seeds (`rounds = "generated"`), or
    the recorded rounds of the human participant `k` (`rounds = "human"`), without example
    grids (which ones the participant saw was not recorded)."""
    if rounds != "human":
        return make_participant(spec, env_class, k, structure)
    from .human import human_plan

    plan = human_plan(k)
    if plan.env_class != env_class:
        raise ValueError(f"human participant {k} is of class {plan.env_class}, not {env_class}")
    return plan


def participant_plan(arm: Arm, env_class: str, k: int) -> ParticipantPlan:
    """The rounds of participant `k` of an arm (see `rounds_plan`)."""
    return rounds_plan(arm.spec, arm.rounds, env_class, k, arm.structure)


def human_units(seeds: Sequence[int], cells: Sequence[tuple[str, str]], who: str) -> list[list]:
    """The units `[class, goal, k]` of the human participants `seeds`, each with the class and
    goal that participant had; those whose class and goal are not among `cells` are left out."""
    from .human import participant_rounds

    people = participant_rounds().drop_duplicates("participant").set_index("participant")
    missing = [k for k in seeds if k not in people.index]
    if missing:
        raise ValueError(f"{who}: there is no human participant {missing[0]}")
    units = [[people.loc[k, "env_class"], people.loc[k, "goal"], int(k)] for k in seeds]
    units = [unit for unit in units if (unit[0], unit[1]) in [tuple(cell) for cell in cells]]
    if not units:
        raise ValueError(f"{who}: none of its human participants is in its cells")
    return units


def memory_source_folders(arm: str, runs_dir: Path) -> list[Path]:
    """The run folders whose rounds a memory arm borrows: the data folders of the source play
    arm (`data_folders`). `FileNotFoundError` if it has no finished run."""
    folders = data_folders(arm, runs_dir, "trials.csv")
    if not folders:
        raise FileNotFoundError(f"arm {arm} has no finished run in {runs_dir.name}/")
    return folders


@lru_cache(maxsize=None)
def memory_pool(runs_dir: Path, run_ids: tuple[str, ...], goal: str) -> dict[int, tuple[prompt.FinishedRound, ...]]:
    """The rounds a memory arm can show in place of a participant's own, by horizon.

    All rounds of the run folders `run_ids` (the finished runs of the source arm, as recorded
    in the memory run's `config.json`) played under `goal` that did not end early, ordered by
    class, participant and round, each as its participant saw it. Read once per process.
    """
    parts = []
    for run_id in run_ids:
        path = runs_dir / run_id / "trials.csv"
        if not path.exists():
            raise ResumeMismatch(f"the run folder {run_id} of the arm whose rounds are borrowed is not in "
                                 f"{runs_dir.name}/ (or has no trials.csv)")
        parts.append(pd.read_csv(path))
    trials = pd.concat(parts, ignore_index=True)
    kept = trials[(trials["goal"] == goal) & ~trials["round_ended_early"].astype(bool)]
    pools: dict[int, list[prompt.FinishedRound]] = {}
    for (_, _, _), rows in kept.groupby(["env_class", "participant", "round"], sort=True):
        rows = rows.sort_values("click")
        horizon = int(rows["horizon"].iloc[0])
        history = tuple((int(tile), int(shown)) for tile, shown in zip(rows["tile"], rows["shown"]))
        pools.setdefault(horizon, []).append(prompt.FinishedRound(horizon, history))
    return {horizon: tuple(rounds) for horizon, rounds in pools.items()}


class Memory:
    """The record of earlier grids shown to one participant of a play arm (`arm.memory`).

        none         nothing: every grid is the participant's first, as in the study's design
        own          the participant's own earlier grids of this run, complete, in order
        play:<arm>   in place of each own earlier grid, a round of the finished play arm
                     <arm> with the same number of clicks, shown as the participant's own.
                     <arm> is of the same configuration and on another task, so its grids
                     are never the participant's. A control: a record of the same length
                     and form about other grids. For participant `k` of a class the rounds
                     of each horizon are taken in an order drawn from the stream keyed by
                     (class, k, "memory", horizon), without repeats. If an own grid ended
                     early, the borrowed round is cut to as many clicks. Which run folders
                     of <arm> are drawn from is fixed when the run starts and recorded in
                     its `config.json` (`memory_source`), so that later runs of <arm> do
                     not change what a resumed or verified run rebuilds.

    The record is the same text for every click of a grid; it is sent as the context block
    of the request (between the fixed part and the state) and stored once by its hash.
    """

    def __init__(self, arm: Arm, plan: ParticipantPlan, goal: str, runs_dir: Path,
                 source_runs: Sequence[str] | None = None) -> None:
        """`source_runs` names the run folders a borrowed record draws from (default: the
        finished runs the source arm has now)."""
        self.arm, self.plan, self.goal, self.runs_dir = arm, plan, goal, runs_dir
        self._orders: dict[int, list[int]] = {}
        self.source_runs: tuple[str, ...] = ()
        if arm.memory_arm is not None:
            self.source_runs = tuple(source_runs) if source_runs is not None else tuple(
                folder.name for folder in memory_source_folders(arm.memory_arm, runs_dir))

    def _borrowed(self, earlier: Sequence[prompt.FinishedRound]) -> list[prompt.FinishedRound]:
        pools = memory_pool(self.runs_dir, self.source_runs, self.goal)
        taken: dict[int, int] = {}
        shown = []
        for own in earlier:
            horizon = own.horizon
            pool_h = pools.get(horizon, ())
            if horizon not in self._orders:
                keys = (self.plan.env_class, self.plan.participant, "memory", int(horizon))
                self._orders[horizon] = [int(i) for i in stream(self.plan.spec, *keys).permutation(len(pool_h))]
            position = taken.get(horizon, 0)
            if position >= len(pool_h):
                raise ValueError(
                    f"arm {self.arm.name}: {self.arm.memory_arm} has {len(pool_h)} complete rounds of {horizon} "
                    f"clicks under the goal {self.goal}; participant {self.plan.participant} needs more")
            borrowed = pool_h[self._orders[horizon][position]]
            shown.append(prompt.FinishedRound(horizon, borrowed.history[: len(own.history)]))
            taken[horizon] = position + 1
        return shown

    def context(self, earlier: Sequence[prompt.FinishedRound]) -> str:
        """The record to show on the next grid, given the participant's own earlier grids."""
        if self.arm.memory == "none" or not earlier:
            return ""
        shown = list(earlier) if self.arm.memory == "own" else self._borrowed(earlier)
        return prompt.memory_text(shown, self.plan.spec.shape)


class LLMAgent(agents.Agent):
    """A participant played by a language model: one stateless call per reply.

    Decisions that are already in the unit's call log are not asked again (`Unit.ask`). In a
    memory arm every call of a grid also carries the record of the earlier grids (`Memory`).
    """

    def __init__(self, session: ArmRun, unit_name: str) -> None:
        self.session = session
        self.unit_name = unit_name
        self.name = f"llm:{session.model.name}"

    def begin(self, plan: ParticipantPlan, goal: str) -> None:
        super().begin(plan, goal)
        self.unit = self.session.unit(self.unit_name, prompt.render_prefix(plan, goal, self.session.arm.prompt))
        self._attempts: dict[tuple[int, int], int] = {}
        source = read_config(self.session.run_dir).get("memory_source") or {}
        self._memory = Memory(self.session.arm, plan, goal, self.session.run_dir.parent, source.get("runs"))
        self._rounds: list[Round] = []  # the rounds met so far; the last one is in play
        self._context = ""

    def choose(self, round_state: Round) -> int | None:
        arm = self.session.arm
        shape = round_state.spec.shape
        if not self._rounds or self._rounds[-1] is not round_state:
            # A new grid. The rounds before it are over (their state holds every click).
            self._context = self._memory.context([prompt.finished(earlier) for earlier in self._rounds])
            self._rounds.append(round_state)
        key = (round_state.plan.index, len(round_state.history))
        attempt = self._attempts[key] = self._attempts.get(key, 0) + 1
        state = prompt.render_state(round_state, self.goal, arm.prompt, arm.reply, arm.think_words)
        line = self.unit.ask("decision", state, round_index=key[0], click=key[1], attempt=attempt,
                             parse=lambda text: decision_record(text, shape), context=self._context)
        return line["parse"]["tile"]


def shape_text(shape: Sequence[int]) -> str:
    """A grid shape as stored in the `shape` column: `(11, 11)` -> `"11x11"`."""
    return "x".join(str(int(n)) for n in shape)


def play_participant(plan: ParticipantPlan, goal: str, agent: agents.Agent,
                     max_attempts: int = MAX_ATTEMPTS) -> list[dict]:
    """Play all rounds of a participant and return the trial rows (`TRIAL_COLUMNS`).

    Before every click the agent sees the round so far and chooses; the choice reveals one
    more value. An agent may answer None (no valid tile); it is then asked again, and after
    `max_attempts` such answers in a row the round ends early.
    """
    spec = plan.spec
    agent.begin(plan, goal)
    rows = []
    for round_plan in plan.rounds:
        round_state = Round(spec, round_plan)
        attempts = [0]  # per click; the start tile needs no reply
        failed = False
        while not round_state.done:
            tile = None
            for attempt in range(1, max_attempts + 1):
                tile = agent.choose(round_state)
                if tile is not None:
                    break
            attempts.append(attempt)
            if tile is None:
                failed = True
                break
            round_state.choose(tile)
        common = {"participant": plan.participant, "env_class": plan.env_class, "goal": goal,
                  "structure": plan.structure, "round": round_plan.index, "horizon": round_plan.horizon,
                  "shape": shape_text(spec.shape), "env_id": round_plan.env_id, "scale": round_plan.scale,
                  "round_ended_early": failed, "agent": agent.name}
        for click, observation in enumerate(round_state.history):
            rows.append({**common, "click": click, "tile": observation.tile,
                         "z_true": round(observation.z_true, 4), "z": observation.z,
                         "shown": observation.shown, "valid": True, "attempts": attempts[click]})
        if failed:
            rows.append({**common, "click": len(round_state.history), "tile": None, "z_true": None,
                         "z": None, "shown": None, "valid": False, "attempts": attempts[-1]})
    return rows


def trials_frame(rows: list[dict]) -> pd.DataFrame:
    """Trial rows as a table with stable column types (integers stay integers next to gaps)."""
    frame = pd.DataFrame(rows, columns=TRIAL_COLUMNS)
    for column in ("tile", "z", "shown"):
        frame[column] = frame[column].astype("Int64")
    return frame


def unit_name(env_class: str, goal: str, participant: int) -> str:
    return f"{env_class}_{goal}_p{participant:03d}"


# --------------------------------------------------------------------------------------
# Kinds of arms. Each kind says what its units are, how one is played and what it costs.
# --------------------------------------------------------------------------------------


class Play:
    """Arms of kind `play`: a unit is a participant, `[class, goal, k]`."""

    @staticmethod
    def units(arm: Arm, runs_dir: Path) -> list:
        """The units of the arm, in playing order.

        Generated rounds: every seed in every cell. Human rounds: the human participants
        `first_participant .. first_participant + participants - 1` whose class and goal are
        among the arm's cells, each with the class and goal that participant had.
        """
        if arm.rounds != "human":
            return [list(unit) for unit in arm.units]
        return human_units(arm.seeds, arm.cells, f"arm {arm.name}")

    @staticmethod
    def label(unit: Sequence) -> str:
        return unit_name(*unit)

    @staticmethod
    def n_calls(arm: Arm, unit: Sequence) -> int:
        """Decisions of a participant if every reply is valid: the clicks of its rounds."""
        return sum(round_plan.horizon for round_plan in participant_plan(arm, unit[0], unit[2]).rounds)

    @staticmethod
    def dry_prompts(arm: Arm, unit: Sequence, runs_dir: Path = RUNS) -> tuple[str, list[str]]:
        """The fixed part and the states of a participant with a random agent in the model's
        seat; for cost estimates. In a memory arm the record of earlier grids is counted with
        each state."""
        env_class, goal, k = unit
        plan = participant_plan(arm, env_class, k)
        agent = agents.RandomAgent()
        agent.begin(plan, goal)
        memory = Memory(arm, plan, goal, runs_dir)
        states, earlier = [], []
        for round_plan in plan.rounds:
            round_state = Round(arm.spec, round_plan)
            context = memory.context(earlier)  # counted with the state: it changes from grid to grid
            while not round_state.done:
                states.append(context + prompt.render_state(round_state, goal, arm.prompt, arm.reply,
                                                            arm.think_words))
                round_state.choose(agent.choose(round_state))
            earlier.append(prompt.finished(round_state))
        return prompt.render_prefix(plan, goal, arm.prompt), states

    @staticmethod
    def answer_tokens(arm: Arm) -> int:
        """Assumed tokens of the answer line of a decision."""
        return 6 + 3 * len(arm.spec.shape)

    @staticmethod
    def settings(arm: Arm) -> list:
        """What, besides request, prompt and task, decides what a unit is asked."""
        memory = [] if arm.memory == "none" else [arm.memory, prompt.memory_hash()]
        return [arm.reply, arm.think_words, arm.rounds, MAX_ATTEMPTS, *memory]

    @staticmethod
    def play(session: ArmRun, unit: Sequence) -> list[dict]:
        env_class, goal, k = unit
        return play_participant(participant_plan(session.arm, env_class, k), goal,
                                LLMAgent(session, unit_name(*unit)))

    @staticmethod
    def tables(arm: Arm, rows: list[dict]) -> dict[str, pd.DataFrame]:
        return {"trials.csv": trials_frame(rows)}


def kind_of(arm: Arm) -> Any:
    """The object that plays arms of this kind (`Play`, `probes.Probe`, `probes.Replay`); all
    offer the functions of `Play`."""
    if arm.kind in PLAY_KINDS:
        return Play
    from . import probes
    return {"probe": probes.Probe, "replay": probes.Replay}[arm.kind]


def unit_class(unit: Any) -> str:
    """The environment class of a unit of any kind."""
    return unit["env_class"] if isinstance(unit, dict) else unit[0]


# --------------------------------------------------------------------------------------
# Run folders
# --------------------------------------------------------------------------------------


def git_commit() -> str:
    """The short hash of the current commit, or "unknown" outside a repository."""
    try:
        done = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return "unknown"
    return done.stdout.strip() or "unknown"


def uncommitted_changes() -> str:
    """What stands between `pipeline/` and `experiment/` and the current commit (empty if
    nothing): git's list of uncommitted changes, and the files that git has been told not to
    look at (`assume-unchanged`, `skip-worktree`), whose changes that list would not show."""
    status = subprocess.run(["git", "status", "--porcelain", "--", "pipeline", "experiment"],
                            cwd=ROOT, capture_output=True, text=True)
    if status.returncode != 0:
        return status.stderr.strip() or "git status failed"
    listed = subprocess.run(["git", "ls-files", "-v", "--", "pipeline", "experiment"],
                            cwd=ROOT, capture_output=True, text=True)
    if listed.returncode != 0:
        return listed.stderr.strip() or "git ls-files failed"
    return "\n".join(filter(None, [status.stdout.strip(), hidden_from_git(listed.stdout)]))


def hidden_from_git(listing: str) -> str:
    """The lines of `git ls-files -v` for files whose changes git does not report: a tag in
    lower case (`assume-unchanged`) or `S` (`skip-worktree`); as a message, or "" if none."""
    hidden = [line[2:] for line in listing.splitlines() if line[:1].islower() or line[:1] == "S"]
    return "\n".join(f"hidden from git status (assume-unchanged or skip-worktree): {path}" for path in hidden)


@lru_cache(maxsize=1)
def data_hash() -> str:
    """SHA-256 of the human data and published fits under `data/wu2018/` (every file, by
    relative path and content), recorded in every run's `config.json`: plans built from
    recorded human rounds and the human-model agent depend on them. Files are taken in the order
    of their relative paths as strings, the same on every system (Windows compares paths without
    case), and the folder's `README.md`, documentation added on 6 December 2026, is left out."""
    folder = ROOT / "data" / "wu2018"
    names = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    digest = hashlib.sha256()
    for name in names:
        if name == "README.md":
            continue
        digest.update(name.encode("utf-8") + b"\0" + (folder / name).read_bytes() + b"\0")
    return digest.hexdigest()


def _task_record(spec: TaskSpec) -> dict:
    return {"name": spec.name, "shape": list(spec.shape), "classes": dict(spec.classes),
            "rounds": spec.rounds, "horizons": list(spec.horizons), "reward_max": spec.reward_max,
            "scale_range": list(spec.scale_range), "pool_size": spec.pool_size,
            "n_examples": spec.n_examples, "goals": list(spec.goals),
            **({} if spec.generator == "gp" else {"generator": spec.generator})}


def settings_hash(arm: Arm, model: Model) -> str:
    """SHA-256 of everything that decides what the model is sent and how: the request
    settings, the prompt, the task, the structure condition and the kind's own settings.
    A pilot covers a run, and a run can be resumed, only under the same value."""
    blob = {
        "request": llm.request_settings(model),
        "prompt": [arm.prompt, prompt.prompt_hash(arm.prompt)],
        "task": _task_record(arm.spec),
        "structure": arm.structure,
        "kind": [arm.kind, kind_of(arm).settings(arm)],
    }
    return sha256(json.dumps(blob, sort_keys=True))


def _versions() -> dict:
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "httpx": httpx.__version__}


def _new_run_dir(runs_dir: Path, spec: TaskSpec, label: str, tag: str) -> Path:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = runs_dir / f"{stamp}_{spec.name}_{label}_{tag}"
    if run_dir.exists():
        raise RuntimeError(f"run folder {run_dir.name} exists already; wait a second or use another tag")
    (run_dir / "calls").mkdir(parents=True)
    (run_dir / "prefixes").mkdir()
    return run_dir


def _write_json(path: Path, data: dict) -> None:
    write_atomic(path, (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def read_config(run_dir: Path) -> dict:
    return json.loads((run_dir / "config.json").read_text(encoding="utf-8"))


def arm_folders(runs_dir: Path, arm: str | None = None) -> list[tuple[Path, dict]]:
    """Run folders with their configs, oldest first: of one arm (pilots included) or all."""
    out = []
    for config_path in sorted(runs_dir.glob("*/config.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if arm is None or (config.get("arm") or {}).get("name") == arm:
            out.append((config_path.parent, config))
    return out


def run_calls(run_dir: Path) -> list[dict]:
    """All logged calls of a run folder, unit by unit."""
    return [line for log in sorted((run_dir / "calls").glob("*.jsonl")) for line in read_calls(log)]


LEDGER = "ledger.jsonl"
LEDGER_LOCK = "ledger.lock"  # lock file next to the ledger, held while a line is appended
LEDGER_WAIT_S = 60.0  # seconds a booking waits for the append of another process
_LEDGER_LOCK = threading.Lock()


def book(run_dir: Path, arm: str, unit: str, cost: float) -> None:
    """Append an amount that was booked for a call to the ledger of the runs folder.

    Several processes may book into one ledger at the same time (paid runs of one process,
    pilots and runs of subscription arms in others), and an append is not one indivisible
    write on every system (on Windows it is a seek to the end and a write). So every append
    holds an operating-system lock on `runs/ledger.lock` (and, within the process, a thread
    lock): a line is never written into the middle of another."""
    with _LEDGER_LOCK:
        held = Lock(run_dir.parent / LEDGER_LOCK, "the ledger")
        held.acquire(wait=LEDGER_WAIT_S)
        try:
            append_line(run_dir.parent / LEDGER, {"time": utc_now(), "arm": arm, "run_id": run_dir.name,
                                                  "unit": unit, "cost": cost})
        finally:
            held.release()


def book_call(unit: Unit, cost: float) -> None:
    """Book the cost of a call of `unit` in the ledger (`book`).

    A call of a subscription backend is not billed and costs 0. It is not an amount spent,
    so it is not booked: the ledger holds the project's spending only, and the processes
    that play subscription arms side by side do not write to it. Their calls are on record
    in their call logs (`pipeline.verify` compares ledger and logs; both say 0 for such a
    run)."""
    if unit.model.subscription and cost == 0:
        return
    book(unit.run_dir, unit.arm, unit.name, cost)


def read_ledger(runs_dir: Path) -> list[dict]:
    """The lines of the ledger, oldest first. An unterminated last line is left out (it was
    being written when a process died); any other line that is not a JSON record raises
    `ValueError`: the ledger is then damaged, and spending cannot be counted from it."""
    path = runs_dir / LEDGER
    if not path.exists():
        return []
    body = path.read_bytes().decode("ascii", errors="replace").rpartition("\n")[0]
    lines = []
    for number, text in enumerate(body.split("\n"), start=1):
        if not text.strip():
            continue
        try:
            lines.append(json.loads(text))
        except ValueError as error:
            raise ValueError(f"{path.name}, line {number}: not a JSON record; the ledger is damaged") from error
    return lines


def spending(runs_dir: Path, arm: str | None = None) -> float:
    """Dollars spent in `runs_dir`: by one arm (its pilots included), or by every run.

    Two records are kept and the larger total counts. The call logs: every logged call, and
    every request without an outcome on record at the amount reserved for it (`read_log`).
    The ledger: every amount booked when it was booked, to which the requests without an
    outcome are added, since nothing could be booked for them. They agree unless a log has
    lost lines or a run folder a unit; then the ledger still holds what was spent.
    """
    calls = [line for run_dir, _ in arm_folders(runs_dir, arm) for line in run_calls(run_dir)]
    logged = sum(line["cost"] for line in calls)
    lost = sum(line["cost"] for line in calls if line.get("lost"))
    booked = sum(line["cost"] for line in read_ledger(runs_dir) if arm is None or line["arm"] == arm)
    return max(logged, booked + lost)


_PROJECT_LOCK = threading.Lock()
_PROJECT_BUDGETS: dict[Path, llm.Budget] = {}
_PROJECT_HOLDS: dict[Path, tuple[Lock, int]] = {}  # the lock of a runs folder and its paid runs in play


def project_budget(runs_dir: Path) -> llm.Budget:
    """The one budget of the whole project for this process and runs folder.

    Created at first use from the logged spending and then shared by every arm started from
    this process, so that arms running at the same time cannot pass the project limit
    together. Another process would not see it; `paid_runs` keeps other processes out.
    """
    key = runs_dir.resolve()
    with _PROJECT_LOCK:
        if key not in _PROJECT_BUDGETS:
            _PROJECT_BUDGETS[key] = llm.Budget(PROJECT_LIMIT, spending(runs_dir), label="project limit")
        return _PROJECT_BUDGETS[key]


@contextlib.contextmanager
def paid_runs(runs_dir: Path, exclusive: bool = True):
    """Hold the lock of the runs folder (`runs/lock`) while a paid run of this process is in
    play. Runs of one process share the lock; a second process is refused with `Locked`.
    When the first run takes the lock, the project budget is read again from the logs, so
    that spending of other processes in the meantime is counted.

    `exclusive=False` (a subscription arm, which costs nothing) takes no lock: such runs of
    several processes may share the runs folder."""
    if not exclusive:
        yield
        return
    key = runs_dir.resolve()
    with _PROJECT_LOCK:
        lock, holders = _PROJECT_HOLDS.get(key) or (Lock(runs_dir / "lock", "the runs folder"), 0)
        if holders == 0:
            lock.acquire()
            if key in _PROJECT_BUDGETS:
                _PROJECT_BUDGETS[key].spent = spending(runs_dir)
        _PROJECT_HOLDS[key] = (lock, holders + 1)
    try:
        yield
    finally:
        with _PROJECT_LOCK:
            lock, holders = _PROJECT_HOLDS[key]
            _PROJECT_HOLDS[key] = (lock, holders - 1)
            if holders == 1:
                lock.release()


_ARM_LOCK = threading.Lock()
_ARM_HOLDS: dict[Path, tuple[Lock, int, int]] = {}  # lock file of an arm: (lock, holding thread, depth)


ARM_LOCKS = "_locks"  # folder of the arms' lock files in a runs folder


def arm_lock_path(runs_dir: Path, arm: str) -> Path:
    """The lock file of an arm in a runs folder (`runs/_locks/<arm>.lock`; the folder is made
    if it is missing). A folder of their own keeps an arm's lock apart from the lock files of
    the runs folder (`lock`, `ledger.lock`) whatever the arm is called."""
    (runs_dir / ARM_LOCKS).mkdir(parents=True, exist_ok=True)
    return runs_dir / ARM_LOCKS / f"{arm}.lock"


@contextlib.contextmanager
def arm_played(runs_dir: Path, arm: str):
    """Hold the lock of an arm (`arm_lock_path`) while its pilot or main run is started or
    played. A second process, or another thread of this one, is refused with `Locked`, so
    that the check that an arm has no main run (or no pilot) yet and the creation of its
    folder cannot be passed by two at once. Several arms, also of a subscription backend
    without the lock of the runs folder, may be played side by side. Within one thread the
    lock is re-entrant (`run_arm` holds it and `play_run` takes it again)."""
    path = arm_lock_path(runs_dir, arm).resolve()
    me = threading.get_ident()
    with _ARM_LOCK:
        lock, holder, depth = _ARM_HOLDS.get(path) or (Lock(path, f"arm {arm}"), me, 0)
        if depth and holder != me:
            raise Locked(f"arm {arm} is in use by another run of this process")
        if depth == 0:
            lock.acquire()
        _ARM_HOLDS[path] = (lock, me, depth + 1)
    try:
        yield
    finally:
        with _ARM_LOCK:
            lock, holder, depth = _ARM_HOLDS.pop(path)
            if depth == 1:
                lock.release()
            else:
                _ARM_HOLDS[path] = (lock, holder, depth - 1)


def units_hash(arm: Arm, runs_dir: Path) -> str:
    """SHA-256 of the arm's units (its cells and participants, or its states): what a pilot
    is a sample of. A pilot covers the arm only as long as this value is the same."""
    return sha256(json.dumps(kind_of(arm).units(arm, runs_dir), sort_keys=True))


def find_pilot(runs_dir: Path, arm: Arm, model: Model, as_declared: bool = True) -> dict | None:
    """The newest passed pilot of this arm with the arm's current settings and units.

    A pilot record opens the gate only if its run folder backs it: `pilot.confirm_pilot`
    verifies the folder and applies the pilot checks to its logs again, and raises
    `FatalAPIError` if they do not hold. With `as_declared`, a pilot that was run under the
    other value of `pilot_counts` is passed over.
    """
    from .pilot import confirm_pilot

    wanted = settings_hash(arm, model)
    units = units_hash(arm, runs_dir)
    for path in sorted(runs_dir.glob("*/pilot_ok.json"), reverse=True):
        try:
            pilot = json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise llm.FatalAPIError(f"{path.parent.name}/pilot_ok.json is not a pilot record") from error
        if not isinstance(pilot, dict) or pilot.get("arm") != arm.name or pilot.get("settings_hash") != wanted:
            continue
        if pilot.get("units_hash") != units:
            continue  # the arm's cells, participants or states changed since: another arm, as far as the pilot goes
        confirm_pilot(path.parent, pilot, arm, model, runs_dir)
        if not as_declared or pilot["counts_as_data"] == arm.pilot_counts:
            return pilot
    return None


def start_arm_run(arm: Arm, model: Model, entry: dict, *, runs_dir: Path = RUNS,
                  plan_dir: Path = EXPERIMENT, tag: str = "main", kind: str | None = None,
                  units: Sequence | None = None, budget_cap: float | None = None,
                  pilot: dict | None = None) -> Path:
    """Create the run folder of a paid run and write its `config.json`.

    `units` defaults to all units of the arm, `kind` to the arm's kind, and `budget_cap` (the
    highest total the arm may have spent when this run ends) to the arm's budget. `pilot` is
    the pilot record the run relies on.
    """
    all_units = kind_of(arm).units(arm, runs_dir) if units is None else [
        unit if isinstance(unit, dict) else list(unit) for unit in units]
    run_dir = _new_run_dir(runs_dir, arm.spec, arm.name, tag)
    config = {
        "run_id": run_dir.name,
        "kind": kind or arm.kind,
        "started": utc_now(),
        "arm": dataclasses.asdict(arm),
        "configuration": dataclasses.asdict(model),
        "catalogue": entry,
        "agent": f"llm:{model.name}",
        "task": _task_record(arm.spec),
        "structure": arm.structure,
        "units": all_units,
        "prompt": {"version": arm.prompt, "sha256": prompt.prompt_hash(arm.prompt), "reply": arm.reply,
                   "think_words": arm.think_words},
        "max_attempts": MAX_ATTEMPTS,
        "budget_cap": arm.budget if budget_cap is None else min(budget_cap, arm.budget),
        "pilot": pilot and {key: pilot[key] for key in ("run_id", "unit", "counts_as_data")},
        **({} if arm.memory_arm is None else {"memory_source": {
            "arm": arm.memory_arm, "runs": [folder.name for folder in memory_source_folders(arm.memory_arm, runs_dir)]}}),
        "settings_hash": settings_hash(arm, model),
        "plan_hash": plan_hash(plan_dir),
        "data_hash": data_hash(),
        "git_commit": git_commit(),
        "versions": _versions(),
    }
    _write_json(run_dir / "config.json", config)
    return run_dir


def start_reference_run(agent: str, spec: TaskSpec, classes: Sequence[str], goals: Sequence[str],
                        structure: str, participants: int, first_participant: int = 0, *,
                        runs_dir: Path = RUNS, tag: str = "reference", rounds: str = "generated") -> Path:
    """Create the run folder of a free reference agent and write its `config.json`.

    With `rounds = "human"` the agent plays the recorded rounds of the human participants
    `first_participant .. first_participant + participants - 1` (numbers 1..80) whose class
    and goal are among `classes` and `goals`; task `wu2018`, structured landscapes only.
    """
    agents.make_agent(agent)
    if rounds not in ROUNDS:
        raise ValueError(f"rounds must be one of {ROUNDS}, not {rounds!r}")
    if rounds == "human" and (spec is not TASKS["wu2018"] or structure != "structured"):
        raise ValueError("human rounds need task wu2018 and structure structured")
    for env_class in classes:
        if env_class not in spec.classes:
            raise ValueError(f"task {spec.name} has no class {env_class!r}")
    for goal in goals:
        if goal not in spec.goals:
            raise ValueError(f"task {spec.name} has no goal {goal!r}")
    if structure not in STRUCTURES:
        raise ValueError(f"structure must be one of {STRUCTURES}, not {structure!r}")
    run_dir = _new_run_dir(runs_dir, spec, agent, tag)
    seeds = range(first_participant, first_participant + participants)
    if rounds == "human":
        units = human_units(seeds, [(c, g) for c in classes for g in goals], f"agent {agent}")
    else:
        units = [[env_class, goal, k] for env_class in classes for goal in goals for k in seeds]
    config = {
        "run_id": run_dir.name,
        "kind": "reference",
        "started": utc_now(),
        "arm": None,
        "configuration": None,
        "catalogue": None,
        "agent": agent,
        "task": _task_record(spec),
        "structure": structure,
        "rounds": rounds,
        "units": units,
        "prompt": None,
        "max_attempts": MAX_ATTEMPTS,
        "data_hash": data_hash(),
        "git_commit": git_commit(),
        "versions": _versions(),
    }
    _write_json(run_dir / "config.json", config)
    return run_dir


def _counts(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[str(value)] = out.get(str(value), 0) + 1
    return dict(sorted(out.items()))


CRASH_COUNTERS = ("open_calls", "unreadable_lines", "lost_calls")
"""Counts in `summary.json` of calls a crash left without outcome, completion or whole line.
Summaries written before the counters existed (those of the published run folders) do not have
them."""


def summarise(run_dir: Path, tables: dict[str, pd.DataFrame] | None = None) -> dict:
    """Counts, cost and shares of a run, from its call logs and (if finished) its tables."""
    calls = run_calls(run_dir)
    data = [line for line in calls if line["void"] is False]
    choices = [line for line in data if line["kind"] in ("decision", "replay")]
    summary: dict[str, Any] = {"finished": tables is not None}
    if tables is not None:
        summary["rows"] = {name: int(len(frame)) for name, frame in tables.items()}
    if tables is not None and "trials.csv" in tables:
        trials = tables["trials.csv"]
        rounds = trials.drop_duplicates(["env_class", "goal", "participant", "round"])
        summary.update(
            units=int(len(trials.drop_duplicates(["env_class", "goal", "participant"]))),
            rounds=int(len(rounds)),
            rounds_ended_early=int(rounds["round_ended_early"].sum()),
            choices=int((trials["valid"] & (trials["click"] > 0)).sum()),
        )
    config = read_config(run_dir)
    unreadable = unreadable_lines(run_dir) if config["arm"] is not None else 0
    summary.update(calls=len(calls), void_calls=sum(line["void"] is True for line in calls),
                   open_calls=sum(line["void"] is None for line in calls), unreadable_lines=unreadable,
                   lost_calls=sum(bool(line.get("lost")) for line in calls),
                   cost=round(sum(line["cost"] for line in calls), 6))
    notional = [line["response"]["notional_cost"] for line in calls
                if isinstance(line.get("response"), dict) and "notional_cost" in line["response"]]
    if notional:  # subscription calls: what the program reports as their list price; not billed
        summary["notional_cost"] = round(sum(notional), 6)
    if choices:
        invalid = sum(line["parse"]["tile"] is None for line in choices)
        summary.update(
            invalid_share=round(invalid / len(choices), 4),
            strict_share=round(sum(line["parse"]["strict"] for line in choices) / len(choices), 4),
            replies_by_reason=_counts(line["parse"]["reason"] for line in choices),
        )
    if calls:
        summary.update(
            cache_hit_share=round(sum(line["tokens"]["cached"] > 0 for line in calls) / len(calls), 4),
            mean_prompt_tokens=round(sum(line["tokens"]["prompt"] for line in calls) / len(calls), 1),
            mean_output_tokens=round(sum(line["tokens"]["output"] for line in calls) / len(calls), 1),
            reasoning_tokens=sum(line["tokens"]["reasoning"] for line in calls),
            providers=_counts(line["provider"] for line in calls),
            models=_counts(line["model"] for line in calls),
            finish_reasons=_counts(line["finish_reason"] for line in calls),
            transient_failures_retried=sum(len(line["retries"]) for line in calls),
        )
    return summary


# --------------------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------------------


class Session:
    """A run folder opened for playing, resuming or replaying.

    Everything is taken from `config.json`: the task, the units, and for a paid run the arm
    and configuration as they were when the run started. With `client=None` nothing can be
    called and the units can only be replayed from their logs (`pipeline.verify`).
    """

    def __init__(self, run_dir: Path, client: llm.Client | None = None, budget: llm.Budget | None = None,
                 limits: LimitCounter | None = None) -> None:
        self.run_dir = run_dir
        self.config = read_config(run_dir)
        name = self.config["task"]["name"]
        if name not in TASKS or _task_record(TASKS[name]) != self.config["task"]:
            raise ResumeMismatch(f"task {name!r} is not the task this run was started with")
        self.spec = TASKS[name]
        self.structure: str = self.config["structure"]
        self.units: list = self.config["units"]
        self.stop = threading.Event()
        self.arm_run: ArmRun | None = None
        if self.config["arm"] is not None:
            arm = arm_from_record(self.config["arm"])
            model = model_from_record(self.config["configuration"])
            self.arm_run = ArmRun(run_dir, arm, model, self.config["catalogue"], client,
                                  budget or llm.Budget(0.0), self.stop, limits or LimitCounter())
            self.kind = kind_of(arm)

    def label(self, unit: Any) -> str:
        return unit_name(*unit) if self.arm_run is None else self.kind.label(unit)

    def play(self, unit: Any) -> list[dict]:
        """Play or replay one unit and return its rows."""
        if self.arm_run is not None:
            return self.kind.play(self.arm_run, unit)
        env_class, goal, k = unit
        plan = rounds_plan(self.spec, self.config.get("rounds", "generated"), env_class, k, self.structure)
        return play_participant(plan, goal, agents.make_agent(self.config["agent"]))

    def tables(self, rows: list[dict]) -> dict[str, pd.DataFrame]:
        """The run's tables (file name -> table) from the rows of all its units."""
        if self.arm_run is not None:
            return self.kind.tables(self.arm_run.arm, rows)
        return {"trials.csv": trials_frame(rows)}

    def landscapes(self) -> dict[str, np.ndarray]:
        """The landscapes of every class of the run, regenerated: `class -> [pool, *shape]`."""
        classes = list(dict.fromkeys(unit_class(unit) for unit in self.units))
        human = self.config.get("rounds") == "human" or self.arm_run is not None and (
            self.arm_run.arm.rounds == "human" or any(
                isinstance(unit, dict) and unit.get("rounds") == "human" for unit in self.units))
        if human:
            from .human import load_environments

            environments = load_environments()
            return {env_class: environments[env_class] for env_class in classes}
        return {env_class: pool(self.spec, env_class, self.structure) for env_class in classes}


def play_run(run_dir: Path, *, plan: Plan | None = None, client: llm.Client | None = None,
             runs_dir: Path | None = None, workers: int | None = None) -> pd.DataFrame:
    """Play (or finish playing) the run described by `run_dir/config.json`.

    For a paid run, `plan` must still declare the arm with the settings the run started with,
    and `client` makes the calls; the arm's spending so far is summed over `runs_dir` (default:
    the folder that contains `run_dir`). Writes the run's tables and `summary.json` when every
    unit is complete and returns the first table (the trials of a play arm). On a fatal error
    the remaining units stop before their next call and the error is raised; the call logs
    keep what was paid for.
    """
    config = read_config(run_dir)
    with contextlib.ExitStack() as held:
        held.enter_context(Lock(run_dir / "lock", f"run folder {run_dir.name}"))
        if config["arm"] is not None:
            if plan is None or client is None:
                raise ValueError("a paid run needs the plan and a client")
            runs_dir = run_dir.parent if runs_dir is None else runs_dir
            held.enter_context(paid_runs(runs_dir, exclusive=not model_from_record(config["configuration"]).subscription))
            held.enter_context(arm_played(runs_dir, config["arm"]["name"]))
        return _play_run(run_dir, config, plan, client, runs_dir, workers)


def _play_run(run_dir: Path, config: dict, plan: Plan | None, client: llm.Client | None,
              runs_dir: Path | None, workers: int | None) -> pd.DataFrame:
    """`play_run` with the locks held."""
    if config["arm"] is None:
        session = Session(run_dir)
        workers = workers or 1
    else:
        arm = plan.arm(config["arm"]["name"])
        model = plan.models[arm.model]
        if settings_hash(arm, model) != config["settings_hash"]:
            raise ResumeMismatch(f"the settings of arm {arm.name} (request, prompt, task or what is "
                                 f"asked) changed since {run_dir.name} started; a changed arm needs a new run")
        require_units_of_the_arm(config, arm, runs_dir)
        require_pilot(config, arm, model, runs_dir)
        budget = llm.Budget(min(config["budget_cap"], arm.budget), spending(runs_dir, arm.name),
                            parent=project_budget(runs_dir), label=f"budget of arm {arm.name}")
        logged = [line for folder, _ in arm_folders(runs_dir, arm.name) for line in run_calls(folder)
                  if line["void"] is False]
        limits = LimitCounter(len(logged), sum(at_limit(line, model.max_tokens) for line in logged))
        session = Session(run_dir, client, budget, limits)
        workers = workers or arm.workers

    landscapes = run_dir / "landscapes.npz"
    if not landscapes.exists():
        packed = io.BytesIO()
        np.savez_compressed(packed, **session.landscapes())
        write_atomic(landscapes, packed.getvalue())

    def play(unit: Any) -> list[dict]:
        try:
            return session.play(unit)
        except BaseException:
            session.stop.set()
            raise

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(play, unit) for unit in session.units]
        try:
            wait(futures)
        except BaseException:  # an interrupt: let the units stop before their next call
            session.stop.set()
            raise
    errors = [future.exception() for future in futures if future.exception() is not None]
    if errors:
        raise next((error for error in errors if not isinstance(error, RunStopped)), errors[0])

    tables = session.tables([row for future in futures for row in future.result()])
    for name, frame in tables.items():
        write_atomic(run_dir / name, frame.to_csv(index=False, lineterminator="\n").encode("utf-8"))
    _write_json(run_dir / "summary.json", summarise(run_dir, tables))
    return next(iter(tables.values()))


def require_units_of_the_arm(config: dict, arm: Arm, runs_dir: Path) -> None:
    """Raise `ResumeMismatch` unless the units of a paid run folder are units of its arm, and
    a pilot folder holds exactly one. A run folder cannot play what the plan does not declare."""
    declared = [json.dumps(unit, sort_keys=True) for unit in json.loads(json.dumps(kind_of(arm).units(arm, runs_dir)))]
    units = [json.dumps(unit, sort_keys=True) for unit in config["units"]]
    foreign = [unit for unit in units if unit not in declared]
    if foreign or len(set(units)) != len(units):
        raise ResumeMismatch(f"{config['run_id']}: its units are not units of arm {arm.name} as the plan "
                             f"declares it" + (f" (first: {foreign[0]})" if foreign else " (a unit is listed twice)"))
    if config["kind"] == "pilot" and len(units) != 1:
        raise ResumeMismatch(f"{config['run_id']}: a pilot plays exactly one unit, this folder lists {len(units)}")


def require_pilot(config: dict, arm: Arm, model: Model, runs_dir: Path) -> None:
    """Raise `FatalAPIError` unless a paid run folder that is not itself a pilot relies on a
    passed pilot that still holds.

    The folder's `config.json` must name the pilot; that pilot's record must cover the arm's
    current settings and units, be backed by its folder (`pilot.confirm_pilot`) and agree
    with the plan and the folder on whether the pilot unit counts as data; and a counting
    pilot's unit must not be played again here. Checked every time a run folder is played,
    so no folder is played without the gate, however it came to be.
    """
    from .pilot import confirm_pilot

    if config["kind"] == "pilot":
        return

    def refuse(why: str) -> None:
        raise llm.FatalAPIError(f"{config['run_id']} cannot be played: {why}")

    named = config.get("pilot")
    if not isinstance(named, dict) or not named.get("run_id"):
        refuse(f"it names no pilot; an arm is started with: python -m pipeline.run --arm {arm.name}")
    path = runs_dir / str(named["run_id"]) / "pilot_ok.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        refuse(f"its pilot {named['run_id']} has no readable record of a passed pilot")
    if (not isinstance(record, dict) or record.get("arm") != arm.name
            or record.get("settings_hash") != settings_hash(arm, model)
            or record.get("units_hash") != units_hash(arm, runs_dir)):
        refuse(f"its pilot {named['run_id']} does not cover the arm's current settings and units")
    confirm_pilot(path.parent, record, arm, model, runs_dir)
    if not record["counts_as_data"] == named.get("counts_as_data") == arm.pilot_counts:
        refuse("the plan, the run folder and the pilot disagree on whether the pilot unit counts as data")
    kind = kind_of(arm)
    if arm.pilot_counts and record["unit"] in [kind.label(unit) for unit in config["units"]]:
        refuse(f"the pilot unit {record['unit']} counts as data and would be played a second time")


def run_arm(arm_name: str, *, plan: Plan, client: llm.Client, entry: dict, runs_dir: Path = RUNS,
            plan_dir: Path = EXPERIMENT, tag: str = "main") -> Path:
    """Start and play the main run of an arm.

    Requires a passed pilot with the same settings and the same declaration of whether the
    pilot unit counts as data. If the plan says that the pilot unit
    counts as data, that unit is not played again; its rows are in the pilot's run folder
    (`load_arm_trials` reads both).
    """
    arm = plan.arm(arm_name)
    model = plan.models[arm.model]
    # before anything is created: a refused process leaves no folder behind
    with paid_runs(runs_dir, exclusive=not model.subscription), arm_played(runs_dir, arm.name):
        return _run_arm(arm, model, plan, client, entry, runs_dir, plan_dir, tag)


def _run_arm(arm: Arm, model: Model, plan: Plan, client: llm.Client, entry: dict, runs_dir: Path,
             plan_dir: Path, tag: str) -> Path:
    """`run_arm` with the locks of the runs folder and of the arm held."""
    kind = kind_of(arm)
    units = kind.units(arm, runs_dir)
    started = [folder.name for folder, config in arm_folders(runs_dir, arm.name) if config["kind"] != "pilot"]
    if started:
        raise llm.FatalAPIError(f"arm {arm.name} already has a main run folder ({started[0]}); an arm is "
                                f"played once. Continue it with: python -m pipeline.run --resume "
                                f"runs/{started[0]}")
    pilot = find_pilot(runs_dir, arm, model)
    if pilot is None:
        other = find_pilot(runs_dir, arm, model, as_declared=False)
        if other is not None:
            said, says = (str(flag).lower() for flag in (other["counts_as_data"], arm.pilot_counts))
            raise llm.FatalAPIError(
                f"arm {arm.name}: its pilot {other['run_id']} was run under pilot_counts = {said}, the "
                f"plan now says pilot_counts = {says}. Whether the pilot unit is data is declared "
                f"before the pilot is seen; restore the declaration, or run a new pilot under the "
                f"new one: python -m pipeline.pilot --arm {arm.name}")
        raise llm.FatalAPIError(f"arm {arm.name} has no passed pilot with its current settings; "
                                f"run: python -m pipeline.pilot --arm {arm.name}")
    if arm.pilot_counts:
        units = [unit for unit in units if kind.label(unit) != pilot["unit"]]
    run_dir = start_arm_run(arm, model, entry, runs_dir=runs_dir, plan_dir=plan_dir, tag=tag,
                            units=units, pilot=pilot)
    play_run(run_dir, plan=plan, client=client, runs_dir=runs_dir)
    return run_dir


def data_folders(arm: str, runs_dir: Path, table: str) -> list[Path]:
    """The run folders that hold the data of an arm: its finished main run folders (those
    with the file `table`) and, where the plan declared that the pilot unit counts as data,
    the pilot folder those runs rely on. Raises `ValueError` if such a pilot's unit is not
    one of the units the main run's arm declares: it would bring a unit into the data that
    the arm does not have."""
    wanted = []
    folders = dict((folder.name, (folder, config)) for folder, config in arm_folders(runs_dir, arm))
    for folder, config in folders.values():
        if config["kind"] != "pilot" and (folder / table).exists():
            wanted.append(folder)
            pilot = config.get("pilot")
            if pilot and pilot["counts_as_data"] and pilot["run_id"] in folders:
                declared = arm_from_record(config["arm"])
                kind = kind_of(declared)
                if pilot["unit"] not in [kind.label(unit) for unit in kind.units(declared, runs_dir)]:
                    raise ValueError(f"arm {arm}: the pilot unit {pilot['unit']} of {pilot['run_id']} is not "
                                     f"a unit of the arm as {folder.name} declares it")
                wanted.append(folders[pilot["run_id"]][0])
    return sorted(set(wanted))


def load_arm_trials(arm: str, runs_dir: Path = RUNS) -> pd.DataFrame:
    """All trials of a play arm, with a `run_id` column.

    Reads the folders `data_folders` names. Raises if the arm has no finished run or if a
    participant appears twice.
    """
    parts = [pd.read_csv(folder / "trials.csv").assign(run_id=folder.name)
             for folder in data_folders(arm, runs_dir, "trials.csv")]
    if not parts:
        raise FileNotFoundError(f"arm {arm} has no finished run in {runs_dir.name}/")
    trials = pd.concat(parts, ignore_index=True)
    repeated = trials.drop_duplicates(["env_class", "goal", "participant", "run_id"]).duplicated(
        ["env_class", "goal", "participant"])
    if repeated.any():
        raise ValueError(f"arm {arm}: a participant was played in more than one run folder")
    return trials


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------


def require_committed_code() -> None:
    """Exit unless `pipeline/` and `experiment/` are committed and no file in them is hidden
    from git's status: a paid run must be reproducible from the commit recorded in its
    `config.json`."""
    changes = uncommitted_changes()
    if changes:
        sys.exit("commit pipeline/ and experiment/ before a paid run; uncommitted:\n" + changes)


def checked_entry(model: Model) -> dict:
    """The endpoint's catalogue entry; exits if the configuration disagrees with it.

    For a subscription backend the entry describes the program in place of an endpoint."""
    if model.subscription:
        from . import cli

        problems = cli.settings_problems(model)
        if problems:
            sys.exit(f"configuration {model.name} does not fit its backend:\n  " + "\n  ".join(problems))
        # What the program adds to the prompt, recorded with the run (`cli.context_record`).
        return {**cli.entry(model), "program_context": cli.context_record(model)}
    entry = llm.catalogue_entry(model.slug, model.provider)
    problems = llm.settings_problems(model, entry)
    if problems:
        sys.exit(f"configuration {model.name} does not fit its endpoint:\n  " + "\n  ".join(problems))
    return entry


def require_subscription(model: Model) -> None:
    """Refuse (`PlanError`) a configuration that is not on a subscription backend: what
    `--subscription-only` asks for, so that a command started unattended never pays."""
    if not model.subscription:
        raise PlanError(f"configuration {model.name} is not on a subscription backend "
                        f"({', '.join(CLI_BACKENDS)}); refused (--subscription-only)")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", help="play an arm of experiment/plan.toml (paid)")
    parser.add_argument("--resume", help="run folder of an interrupted run")
    parser.add_argument("--agent", choices=sorted(agents.REFERENCE_AGENTS), help="play a free reference agent")
    parser.add_argument("--task", choices=sorted(TASKS), default="wu2018")
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--goals", nargs="+")
    parser.add_argument("--structure", choices=STRUCTURES, default="structured")
    parser.add_argument("--participants", type=int, default=2, help="per class and goal")
    parser.add_argument("--first-participant", type=int, default=0)
    parser.add_argument("--rounds", choices=ROUNDS, default="generated",
                        help="with --agent: generated rounds, or the recorded rounds of human participants")
    parser.add_argument("--tag", help="last part of the run folder's name")
    parser.add_argument("--subscription-only", action="store_true",
                        help="refuse an arm whose configuration is not on a subscription backend")
    parser.add_argument("--plan", default=str(EXPERIMENT),
                        help="the folder of models.toml and plan.toml (default: experiment/)")
    args = parser.parse_args(argv)
    if sum(option is not None for option in (args.arm, args.resume, args.agent)) != 1:
        parser.error("give exactly one of --arm, --resume and --agent")

    if args.agent:
        spec = TASKS[args.task]
        run_dir = start_reference_run(
            args.agent, spec, args.classes or list(spec.classes), args.goals or list(spec.goals),
            args.structure, args.participants, args.first_participant, runs_dir=RUNS,
            tag=args.tag or "reference", rounds=args.rounds)
        play_run(run_dir)
    else:
        try:
            plan = load_plan(Path(args.plan))
            for warning in plan.warnings:
                print(f"note: {warning}")
            if args.arm:
                require_committed_code()
                model = plan.models[plan.arm(args.arm).model]
                if args.subscription_only:
                    require_subscription(model)
                run_dir = run_arm(args.arm, plan=plan, client=llm.client_for(model), entry=checked_entry(model),
                                  runs_dir=RUNS, plan_dir=Path(args.plan), tag=args.tag or "main")
            else:
                run_dir = Path(args.resume)
                config = read_config(run_dir)
                if config["arm"] is None:
                    play_run(run_dir)
                else:
                    require_committed_code()
                    model = plan.models[plan.arm(config["arm"]["name"]).model]
                    if args.subscription_only:
                        require_subscription(model)
                    client = llm.client_for(model)
                    if config["kind"] == "pilot":
                        from .pilot import complete_pilot, report

                        report(complete_pilot(run_dir, plan=plan, client=client))
                    else:
                        play_run(run_dir, plan=plan, client=client)
        except PlanError as error:
            sys.exit(str(error))
        except (llm.FatalAPIError, llm.GaveUp, ResumeMismatch, Locked) as error:
            sys.exit(f"RUN STOPPED: {error}\nEvery call made is logged; nothing invalid was recorded as a "
                     f"choice. Fix the cause, then: python -m pipeline.run --resume runs/<run_id>")
    print(json.dumps(json.loads((run_dir / "summary.json").read_text(encoding="utf-8")), indent=2))
    print(f"run folder: runs/{run_dir.name}")


if __name__ == "__main__":
    main()
