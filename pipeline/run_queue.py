"""Play a list of arms one after another through the pipeline's own commands, unattended.

    python -m pipeline.run_queue <chain name> <arm> [<arm> ...]

e.g. python -m pipeline.run_queue haiku-a paper-haiku new-haiku memory-haiku peak-haiku

Only arms of a subscription backend (Claude Code, Codex) are played: a queue whose list
names any other arm is refused before anything runs, since arms that cost money should be
played one process at a time and with a person watching. The plan is read again before
every command, and an arm whose configuration is no longer on a subscription backend is given
up; every `pipeline.run` and `pipeline.pilot` is started with `--subscription-only`, so the
command itself refuses such an arm too.

Several queues can run at once, also for the same configuration (to play several arms in
parallel). An arm is never played by two processes: a queue holds an operating-system lock
for the arm (runs/_queue/locks/<arm>.lock) while it plays it, and also checks that no other
process holds the arm's own lock of the pipeline (runs/_locks/<arm>.lock, `run.arm_played`),
which every `pipeline.run` and `pipeline.pilot` of the arm takes (one left over from a
stopped queue, say). A busy arm is waited for, so the arms of one queue are played in its order.

For every arm, in order: if it has a finished main run, skip it. Otherwise make sure it has a
passed pilot (start one with `python -m pipeline.pilot --arm <arm>`, or finish an interrupted
one with `python -m pipeline.run --resume`), then play the main run (`python -m pipeline.run
--arm <arm>`, or `--resume` for an interrupted one). Nothing here calls a model itself: every
call goes through `pipeline.run` and `pipeline.pilot`, which log it in the run folders.

When a command stops:
    a stop that is never resumed          a response from another provider or of another model,
                                          reasoning although switched off, a response without
                                          a cost, a key, credit or refused request: record it
                                          and go on to the next arm (a person looks first)
    the account's usage reached a cap     wait, reading the usage every 15 minutes, until it
                                          is low again (Claude: five-hour window below
                                          WAIT_FIVE_HOUR and week below the cap; ChatGPT:
                                          five-hour window below CODEX_FIVE_HOUR_CAP and
                                          week below CODEX_WEEK_CAP), then resume
    no usable reply for a long time       wait 10 minutes and resume, at most 6 times
    a reply that called a tool            the call is void; resume, at most 5 times
    the pilot did not pass                record it and go on to the next arm
    anything else                         wait 5 minutes and try once more, then record it
                                          and go on to the next arm

Progress goes to runs/_queue/<chain>.log (one line per event) and runs/_queue/<chain>.json
(the state of every arm). The queue stops when every arm is done or given up.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import cli, llm, run
from . import plan as planning

ROOT = Path(__file__).resolve().parent.parent

PYTHON = sys.executable
QUEUE = run.RUNS / "_queue"
WAIT_FIVE_HOUR = 0.30  # resume a Claude chain when the five-hour window is below this
CODEX_WEEK_CAP = float(os.environ.get("QUEUE_CODEX_WEEK_CAP", "85"))  # percent of the ChatGPT week
CODEX_FIVE_HOUR_CAP = float(os.environ.get("QUEUE_CODEX_FIVE_HOUR_CAP", "85"))  # percent of its five-hour window
POLL_S = float(os.environ.get("QUEUE_POLL_S", 15 * 60))  # seconds between usage checks while waiting
USAGE = re.compile(r"usage window|extra usage|usage limit|usage status|hit your|out of .*usage", re.IGNORECASE)
GAVE_UP = re.compile(r"no usable (reply|response) after", re.IGNORECASE)
VOID = re.compile(r"called a tool", re.IGNORECASE)
# Stops that are never resumed by the queue: the call was not served as asked, or the request was refused.
FATAL = re.compile(r"although reasoning is switched off|\bserved by\b|the response names|reports no cost"
                   r"|HTTP 40[1-3]\b|insufficient credit|credit balance|api key|environment variable .* is not set"
                   r"|the request was refused|not on a subscription backend", re.IGNORECASE)


def refused_arms(plan: planning.Plan, arms: list[str]) -> list[str]:
    """Why each arm of `arms` that the queue may not play is refused: arms the plan does not
    list and arms whose configuration is not on a subscription backend."""
    problems = []
    for arm in arms:
        try:
            model = plan.models[plan.arm(arm).model]
        except (planning.PlanError, KeyError) as error:
            problems.append(f"{arm}: {error}")
            continue
        if not model.subscription:
            problems.append(f"{arm}: configuration {model.name} is not on a subscription backend "
                            f"({', '.join(planning.CLI_BACKENDS)}); paid arms are not played from a queue")
    return problems


def codex_windows(usage: dict) -> dict[str, float]:
    """The used percent of each ChatGPT usage window, named by its length: "five_hour" (300
    minutes or less) and "week" (longer). Which field (`primary`, `secondary`) holds which
    window depends on the plan, so the windows are told apart by their length."""
    out: dict[str, float] = {}
    for field in ("primary", "secondary"):
        window = usage.get(field) or {}
        if window.get("used_percent") is None:
            continue
        name = "five_hour" if float(window.get("window_minutes") or 0) <= 300 else "week"
        out[name] = max(out.get(name, 0.0), float(window["used_percent"]))
    return out


def now() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Chain:
    def __init__(self, name: str, arms: list[str]) -> None:
        self.name, self.arms = name, arms
        self.plan = planning.load_plan()
        problems = refused_arms(self.plan, arms)
        if problems:
            raise SystemExit("the queue plays only arms of a subscription backend:\n  " + "\n  ".join(problems))
        self._locks: dict[str, run.Lock] = {}
        QUEUE.mkdir(parents=True, exist_ok=True)
        self.log_path = QUEUE / f"{name}.log"
        self.state_path = QUEUE / f"{name}.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}

    def log(self, message: str) -> None:
        line = f"{now()} [{self.name}] {message}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def save(self, arm: str, status: str, detail: str = "") -> None:
        self.state[arm] = {"status": status, "detail": detail[-500:], "time": now()}
        self.state_path.write_text(json.dumps(self.state, indent=1) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- what the runs folder says

    def folders(self, arm: str) -> list[tuple[Path, dict]]:
        return run.arm_folders(run.RUNS, arm)

    def finished_main(self, arm: str) -> Path | None:
        for folder, config in self.folders(arm):
            if config["kind"] != "pilot" and (folder / "summary.json").exists():
                return folder
        return None

    def open_main(self, arm: str) -> Path | None:
        for folder, config in self.folders(arm):
            if config["kind"] != "pilot" and not (folder / "summary.json").exists():
                return folder
        return None

    def pilot_state(self, arm: str) -> tuple[str, Path | None]:
        """("passed" | "failed" | "open" | "none", folder)."""
        spec = self.plan.arm(arm)
        try:
            if run.find_pilot(run.RUNS, spec, self.plan.models[spec.model]) is not None:
                return "passed", None
        except llm.FatalAPIError as error:  # a pilot record that its folder no longer backs
            self.log(f"{arm}: {cli.scrub_message(str(error), 600)}")
            return "failed", None
        pilots = [(folder, config) for folder, config in self.folders(arm) if config["kind"] == "pilot"]
        wanted = run.settings_hash(spec, self.plan.models[spec.model])
        for folder, config in reversed(pilots):
            if config.get("settings_hash") != wanted:
                continue
            if (folder / "pilot_failed.json").exists():
                return "failed", folder
            if not (folder / "pilot_ok.json").exists():
                return "open", folder
        return "none", None

    # ---------------------------------------------------------------- running a command

    def command(self, arguments: list[str]) -> tuple[int, str]:
        if arguments[:2] in (["-m", "pipeline.run"], ["-m", "pipeline.pilot"]):
            arguments = [*arguments, "--subscription-only"]
        self.log("$ python " + " ".join(arguments))
        done = subprocess.run([PYTHON, *arguments], cwd=ROOT, capture_output=True, text=True)
        # What a program prints can hold local paths (a traceback); the log keeps none.
        tail = cli.scrub_message((done.stdout[-1500:] + "\n" + done.stderr[-2500:]).strip(), 4000)
        self.log(f"exit {done.returncode}: " + " | ".join(tail.splitlines()[-6:])[:900])
        return done.returncode, cli.scrub_message(done.stderr + done.stdout, 10**6)

    def usage(self, arm: str) -> dict:
        backend = self.plan.models[self.plan.arm(arm).model].backend
        done = subprocess.run([PYTHON, "-m", "pipeline.cli", "usage", backend], cwd=ROOT, capture_output=True, text=True)
        try:
            return json.loads(done.stdout)
        except ValueError:
            return {"error": (done.stderr or done.stdout)[-300:]}

    def low_enough(self, usage: dict) -> bool:
        if "error" in usage:
            return False
        if "five_hour" in usage or "seven_day" in usage:
            week_cap = float(os.environ.get("PIPELINE_SEVEN_DAY_CAP", "0.90"))
            return (not usage.get("overage") and usage.get("five_hour", 0.0) < WAIT_FIVE_HOUR
                    and usage.get("seven_day", 0.0) < week_cap - 0.02)
        windows = codex_windows(usage)
        return bool(windows) and (windows.get("five_hour", 0.0) < CODEX_FIVE_HOUR_CAP
                                  and windows.get("week", 0.0) < CODEX_WEEK_CAP)

    def wait_for_usage(self, arm: str) -> None:
        while True:
            usage = self.usage(arm)
            self.log(f"usage {json.dumps(usage)}")
            if self.low_enough(usage):
                return
            time.sleep(POLL_S)

    def attempt(self, arm: str, arguments: list[str], stage: str) -> str:
        """Run the pilot (`stage` "pilot") or the main run ("main") of an arm until it succeeds
        or is given up, resuming whatever is open after a stop. Returns "ok", "pilot-failed"
        or "failed"."""
        gave_up = other = void = 0
        while True:
            self.plan = planning.load_plan()  # the plan as it is now, not as it was at the start
            problems = refused_arms(self.plan, [arm])
            if problems:
                self.log(f"refused: {problems[0]}")
                self.save(arm, "failed", problems[0])
                return "failed"
            code, text = self.command(arguments)
            if code == 0:
                return "ok"
            if "the pilot did not pass" in text:
                return "pilot-failed"
            if FATAL.search(text):
                self.log("stopped by a failure that is never resumed; a person looks first")
                self.save(arm, "failed", text)
                return "failed"
            if USAGE.search(text):
                self.log("stopped by the account's usage; waiting")
                self.wait_for_usage(arm)
            elif GAVE_UP.search(text) and gave_up < 6:
                gave_up += 1
                self.log(f"no usable reply for a long time ({gave_up} of 6); waiting 10 minutes")
                time.sleep(600)
            elif VOID.search(text) and void < 5:
                # The call is logged as void and is asked again on resume.
                void += 1
                self.log(f"a reply was not served as asked ({void} of 5); resuming in 1 minute")
                time.sleep(60)
            elif other < 1:
                other += 1
                self.log("unexpected stop; waiting 5 minutes, then once more")
                time.sleep(300)
            else:
                self.save(arm, "failed", text)
                return "failed"
            # resume whatever is open now
            if stage == "pilot":
                state, folder = self.pilot_state(arm)
                if state == "passed":
                    return "ok"
                if state == "failed":
                    return "pilot-failed"
                arguments = (["-m", "pipeline.run", "--resume", str(folder.relative_to(ROOT))] if state == "open"
                             else ["-m", "pipeline.pilot", "--arm", arm])
            else:
                if self.finished_main(arm):
                    return "ok"
                open_main = self.open_main(arm)
                arguments = (["-m", "pipeline.run", "--resume", str(open_main.relative_to(ROOT))] if open_main
                             else ["-m", "pipeline.run", "--arm", arm])

    # ---------------------------------------------------------------- the queue

    def play(self, arm: str) -> None:
        if self.finished_main(arm):
            self.save(arm, "done", str(self.finished_main(arm).name))
            self.log(f"{arm}: done already")
            return
        if self.state.get(arm, {}).get("status") in ("failed", "pilot-failed"):
            self.log(f"{arm}: given up earlier, skipped")
            return
        state, folder = self.pilot_state(arm)
        if state == "failed":
            self.save(arm, "pilot-failed", str(folder))
            self.log(f"{arm}: pilot failed earlier ({folder.name}), skipped")
            return
        if state != "passed":
            self.save(arm, "pilot")
            arguments = (["-m", "pipeline.run", "--resume", str(folder.relative_to(ROOT))] if state == "open"
                         else ["-m", "pipeline.pilot", "--arm", arm])
            outcome = self.attempt(arm, arguments, "pilot")
            if outcome != "ok":
                self.save(arm, outcome, self.state.get(arm, {}).get("detail", ""))
                self.log(f"{arm}: pilot {outcome}")
                return
        self.save(arm, "running")
        open_main = self.open_main(arm)
        arguments = (["-m", "pipeline.run", "--resume", str(open_main.relative_to(ROOT))] if open_main
                     else ["-m", "pipeline.run", "--arm", arm])
        outcome = self.attempt(arm, arguments, "main")
        finished = self.finished_main(arm)
        if outcome == "ok" and finished:
            self.save(arm, "done", finished.name)
            self.log(f"{arm}: done ({finished.name})")
        else:
            self.save(arm, outcome if outcome != "ok" else "failed", self.state.get(arm, {}).get("detail", ""))
            self.log(f"{arm}: {outcome}")

    # ---------------------------------------------------------------- one process per arm

    def busy(self, arm: str) -> bool:
        """True if a pipeline process of this arm is alive (started by any queue or by hand):
        another process holds the arm's lock of the pipeline (`run.arm_played`). The lock is
        an operating-system lock, so this works alike on Windows and POSIX and a process that
        died holds nothing."""
        probe = run.Lock(run.arm_lock_path(run.RUNS, arm), f"arm {arm}")
        try:
            probe.acquire()
        except run.Locked:
            return True
        probe.release()
        return False

    def lock(self, arm: str) -> bool:
        """Take the queue's lock of the arm; False if another queue holds it. The lock ends
        with the process, so a stopped queue leaves nothing to clean up."""
        if arm in self._locks:
            return True
        locks = QUEUE / "locks"
        locks.mkdir(exist_ok=True)
        held = run.Lock(locks / f"{arm}.lock", f"the queue's lock of arm {arm}")
        try:
            held.acquire()
        except run.Locked:
            return False
        self._locks[arm] = held
        return True

    def unlock(self, arm: str) -> None:
        held = self._locks.pop(arm, None)
        if held is not None:
            held.release()

    def take(self, arm: str) -> None:
        """Wait until this queue may play the arm, then lock it."""
        announced = False
        while not self.lock(arm) or self.busy(arm):
            self.unlock(arm)
            if not announced:
                self.log(f"{arm}: busy in another process; waiting")
                announced = True
            time.sleep(60)

    def go(self) -> None:
        self.log(f"start: {', '.join(self.arms)}")
        for arm in self.arms:
            if self.plan.models[self.plan.arm(arm).model].backend == "codex-cli":
                usage = self.usage(arm)
                self.log(f"usage before {arm}: {json.dumps(usage)}")
                if not self.low_enough(usage):
                    self.log(f"the ChatGPT usage is at or above a cap (five-hour window {CODEX_FIVE_HOUR_CAP}%, "
                             f"week {CODEX_WEEK_CAP}%); waiting")
                    self.wait_for_usage(arm)
            self.take(arm)
            try:
                self.play(arm)
            finally:
                self.unlock(arm)
        self.log("queue finished: " + json.dumps({arm: self.state.get(arm, {}).get("status") for arm in self.arms}))
        (QUEUE / f"{self.name}.finished").write_text(now() + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] in ("-h", "--help"):
        sys.exit(__doc__)
    Chain(argv[0], argv[1:]).go()


if __name__ == "__main__":
    main()
