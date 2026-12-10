"""Shared test helpers: small tasks, a fake API and experiment folders. No network."""
import hashlib
import json
import re
import threading

import httpx

from pipeline import llm, plan, task
from pipeline.task import grid_task

SMALL = grid_task((6, 6), horizons=(14,), pool_size=12, name="small")
SMALL_3D = grid_task((4, 4, 4), horizons=(14,), pool_size=12, name="small-3d")
KEY = "sk-test-0123456789"
ENTRY = {"slug": "vendor/fake-1", "provider": "vendor", "tag": "vendor", "provider_name": "Vendor",
         "quantization": None, "context_length": 100000, "max_completion_tokens": 1000,
         "supported_parameters": ["max_tokens", "reasoning"],
         "pricing": {"prompt": 1e-6, "completion": 5e-6, "input_cache_read": 1e-7, "input_cache_write": 1.25e-6}}

MODELS = """
[fake]
slug = "vendor/fake-1"
provider = "vendor"
reasoning = "none"
max_tokens = 600
cache = "marker"
cache_key = true
"""

PLAY = """
[arm.{name}]
kind = "play"
model = "fake"
task = "{task}"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["rough/accumulation", "smooth/maximization"]
first_participant = 0
participants = 2
budget = 1.0
pilot_counts = true
workers = 2
"""

PROBE = """
[arm.{name}]
kind = "probe"
model = "fake"
task = "{task}"
prompt = "standard"
structure = "structured"
cells = ["rough/accumulation", "smooth/maximization"]
states = "{states}"
n_states = 3
asks = 2
tiles_per_bin = 2
budget = 1.0
pilot_counts = true
workers = 2
"""

REPLAY = """
[arm.{name}]
kind = "replay"
model = "fake"
task = "{task}"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["rough/accumulation", "smooth/maximization"]
states = "{states}"
n_states = 3
mode = "{mode}"
repeat = 3
budget = 1.0
pilot_counts = false
workers = 2
"""

def register_tasks(monkeypatch) -> None:
    """Make the small tasks known as presets for the duration of a test."""
    monkeypatch.setitem(task.TASKS, SMALL.name, SMALL)
    monkeypatch.setitem(task.TASKS, SMALL_3D.name, SMALL_3D)


def experiment(tmp_path, arms: str, models: str = MODELS):
    """An experiment folder with the given arms; returns (plan directory, runs directory, plan)."""
    plan_dir = tmp_path / "experiment"
    plan_dir.mkdir(exist_ok=True)
    (plan_dir / "models.toml").write_text(models, encoding="utf-8")
    (plan_dir / "plan.toml").write_text(arms, encoding="utf-8")
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(exist_ok=True)
    return plan_dir, runs_dir, plan.load_plan(plan_dir)


def listed_tiles(state: str) -> list[str]:
    """The coordinate tuples listed after `Tiles:` in a probe prompt."""
    return state.split("\nTiles:\n")[1].splitlines()


class FakeAPI:
    """A stand-in for the API whose reply depends only on the request.

    `reply(prefix, state)` may return the text of the reply; if it is absent or returns None,
    a decision question gets a valid tile derived from a hash of the request and a probe
    gets `estimate, low, high` = 40, 30, 50 for every listed tile. `fail_after` makes every
    call after that many answer 402.
    """

    def __init__(self, shape, reply=None, fail_after=None, cost=0.0001):
        self.shape, self.reply, self.fail_after, self.cost = shape, reply, fail_after, cost
        self.prefixes: set[str] = set()
        self.answered = 0
        self.lock = threading.Lock()
        self.transport = httpx.MockTransport(self.handle)

    def client(self) -> llm.Client:
        return llm.Client(key=KEY, transport=self.transport, sleep=lambda seconds: None)

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert KEY not in request.content.decode()
        (message,) = body["messages"]
        texts = [block["text"] for block in message["content"]]  # fixed part, (context,) state
        prefix, state = texts[0], texts[-1]
        with self.lock:
            if self.fail_after is not None and self.answered >= self.fail_after:
                return httpx.Response(402, json={"error": {"message": "Insufficient credits"}})
            self.answered += 1
            cached = prefix in self.prefixes
            self.prefixes.add(prefix)
        text = self.reply(prefix, state) if self.reply is not None else None
        if text is None and "\nTiles:\n" in state:
            text = "\n".join(f"{tile}: 40, 30, 50" for tile in listed_tiles(state))
        if text is None:
            h = int(hashlib.sha256("".join(texts).encode()).hexdigest()[:12], 16)
            text = "ANSWER: (" + ", ".join(str(1 + (h >> (8 * i)) % n) for i, n in enumerate(self.shape)) + ")"
        data = {"id": f"gen-{self.answered}", "model": body["model"], "provider": "Vendor",
                "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 8, "cost": self.cost,
                          "prompt_tokens_details": {"cached_tokens": 400 if cached else 0},
                          "completion_tokens_details": {"reasoning_tokens": 0}}}
        return httpx.Response(200, json=data)


def history_of(state: str) -> list[tuple[str, int]]:
    """The revealed tiles of a prompt's state part in click order: (coordinates, points)."""
    return [(tile, int(points)) for tile, points in re.findall(r": (\([\d, ]+\)) -> (\d+) points", state)]


def write_calls(log, calls) -> None:
    """Write call records (as `run.read_calls` returns them) back to a log: a record line and
    a completion line per call; a call without completion gets its record line only."""
    lines = []
    for call in calls:
        record = {key: value for key, value in call.items() if key not in ("parse", "void", "guard")}
        lines.append(json.dumps(record, ensure_ascii=False))
        if call["void"] is not None:
            completion = {"completes": [call["kind"], call["round"], call["click"], call["attempt"]],
                          "parse": call["parse"], "void": call["void"], "guard": call["guard"]}
            lines.append(json.dumps(completion, ensure_ascii=False))
    log.write_bytes("".join(line + "\n" for line in lines).encode("utf-8"))
