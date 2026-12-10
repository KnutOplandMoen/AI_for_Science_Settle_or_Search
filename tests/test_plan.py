"""The experiment files: loading, validation messages and the plan hash."""
import dataclasses
import json
import shutil

import pytest

from pipeline import plan

MODELS = """
[small]
slug = "vendor/small-1"
provider = "vendor"
reasoning = "none"
max_tokens = 200
cache = "marker"
cache_key = true
sampling = { temperature = { sent = 1.0 }, top_p = "not-settable", top_k = "default" }

[small-thinking]
slug = "vendor/small-1"
provider = "vendor"
reasoning = "medium"
reasoning_off = "disabled"
max_tokens = 4000
cache = "implicit"
cache_key = false

[unsettled]
slug = "vendor/other-1"
provider = "vendor"
reasoning = "none"
max_tokens = 200
cache = "none"
cache_key = false
sampling = { temperature = "unchecked" }
"""

ARM = """
[arm.{name}]
kind = "play"
model = "small"
task = "wu2018"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["rough/accumulation", "smooth/maximization"]
first_participant = 0
participants = 4
budget = 5.0
pilot_counts = true
"""

def write(tmp_path, arms="", models=MODELS):
    (tmp_path / "models.toml").write_text(models, encoding="utf-8")
    (tmp_path / "plan.toml").write_text(arms, encoding="utf-8")
    return tmp_path


def arm(name="main", **changes):
    """The text of an arm table; `changes` replace whole lines, None removes a line."""
    lines = ARM.format(name=name).strip().splitlines()
    for key, value in changes.items():
        lines = [line for line in lines if not line.startswith(f"{key} =")]
        if value is not None:
            lines.append(f"{key} = {value}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# The files in the repository
# --------------------------------------------------------------------------------------


EXPERIMENTS = ("paper", "maxgoal", "new", "shuffled", "board", "memory", "clicksleft", "clicksleft-beliefs")


def test_repository_plan_holds_the_36_arms_of_the_paper():
    loaded = plan.load_plan()
    expected = {f"{e}-{m}" for e in EXPERIMENTS for m in ("sonnet", "haiku", "luna", "terra")}
    expected |= {"unrelated-haiku", "unrelated-luna", "peak-haiku", "peak-luna"}
    assert set(loaded.arms) == expected and len(loaded.arms) == 36
    assert all(plan.ARM_NAME.fullmatch(name) for name in loaded.arms)  # names are checked as the plan is read
    for a in loaded.arms.values():
        assert a.model in loaded.models and a.budget > 0 and a.pilot_counts
    assert loaded.arm("unrelated-haiku").memory_arm == "peak-haiku"


def test_repository_models_are_the_four_subscription_configurations():
    models = plan.load_models()
    assert {name: (m.backend, m.slug, m.reasoning, m.max_tokens) for name, m in models.items()} == {
        "sonnet-5.5-sub-low": ("claude-cli", "claude-sonnet-5-5", "low", 8000),
        "haiku-5.5-sub-low": ("claude-cli", "claude-haiku-5-5", "low", 8000),
        "luna-sub": ("codex-cli", "gpt-6-luna", "none", 300),
        "terra-sub": ("codex-cli", "gpt-6.1-terra", "none", 300),
    }
    assert all(m.subscription and m.cache == "none" and not m.cache_key for m in models.values())


def test_repository_plan_is_the_plan_the_published_run_folders_were_played_under():
    """Every run folder in runs/ that played an arm records the arm, the configuration and the
    settings hash; the plan of this repository gives the same three for that arm."""
    from pipeline import run

    loaded = plan.load_plan()
    folders = [path.parent for path in sorted(run.RUNS.glob("*/config.json"))]
    if not folders:
        pytest.skip("no run folders in runs/")
    played = set()
    for folder in folders:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if not config.get("arm"):
            continue
        arm = loaded.arm(config["arm"]["name"])
        model = loaded.models[arm.model]
        assert json.loads(json.dumps(dataclasses.asdict(arm))) == config["arm"], folder.name
        assert dataclasses.asdict(model) == config["configuration"], folder.name
        assert run.settings_hash(arm, model) == config["settings_hash"], folder.name
        played.add(arm.name)
    assert played == set(loaded.arms)


def test_plan_hash_follows_the_files(tmp_path):
    for name in plan.FILES:
        shutil.copy(plan.EXPERIMENT / name, tmp_path / name)
    assert plan.plan_hash(tmp_path) == plan.plan_hash()
    text = (tmp_path / "plan.toml").read_text(encoding="utf-8")
    (tmp_path / "plan.toml").write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    assert plan.plan_hash(tmp_path) == plan.plan_hash()  # line ends do not matter
    (tmp_path / "plan.toml").write_text(text + "\n# a note\n", encoding="utf-8")
    assert plan.plan_hash(tmp_path) != plan.plan_hash()


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def test_models_are_typed(tmp_path):
    models = plan.load_models(write(tmp_path) / "models.toml")
    small = models["small"]
    assert small.sampling == {"temperature": 1.0}
    assert small.sampling_status == {"temperature": "sent", "top_p": "not-settable", "top_k": "default"}
    assert small.reasoning_off == "effort-none" and models["small-thinking"].reasoning_off == "disabled"
    assert models["small-thinking"].sampling == {}


def test_arm_is_typed(tmp_path):
    loaded = plan.load_plan(write(tmp_path, arm()))
    main = loaded.arm("main")
    assert main.cells == (("rough", "accumulation"), ("smooth", "maximization"))
    assert list(main.seeds) == [0, 1, 2, 3]
    assert main.units[:5] == [("rough", "accumulation", k) for k in range(4)] + [("smooth", "maximization", 0)]
    assert main.spec.name == "wu2018" and main.think_words == 100 and main.workers == 8
    assert main.budget == 5.0 and main.pilot_counts is True
    assert loaded.warnings == ()
    with pytest.raises(plan.PlanError, match="no arm 'other'"):
        loaded.arm("other")


@pytest.mark.parametrize("changes, message", [
    ({"model": '"large"'}, "unknown model 'large'"),
    ({"model": '"unsettled"'}, "unchecked sampling parameter"),
    ({"budget": None}, r"\[arm.main\]: missing budget"),
    ({"budget": "0"}, "budget must be above 0"),
    ({"budget": "80.0"}, "project limit"),
    ({"budget": '"5"'}, "budget has the wrong type"),
    ({"pilot_counts": None}, "missing pilot_counts"),
    ({"cells": '["rough/exploration"]'}, "cell 'rough/exploration' is not in task wu2018"),
    ({"cells": '["bumpy/accumulation"]'}, "cell 'bumpy/accumulation' is not in task wu2018"),
    ({"cells": '["rough/accumulation", "rough/accumulation"]'}, "listed twice"),
    ({"cells": "[]"}, "cells is empty"),
    ({"task": '"chess"'}, "unknown task 'chess'"),
    ({"prompt": '"missing"'}, "unknown prompt version 'missing'"),
    ({"reply": '"essay"'}, "reply must be one of"),
    ({"reply": '"think-aloud"'}, "needs an output limit of at least 300 tokens"),
    ({"structure": '"random"'}, "structure must be one of"),
    ({"kind": '"test"'}, "kind must be one of"),
    ({"kind": '"prompt-study"'}, "kind must be one of play, probe, replay, not 'prompt-study'"),
    ({"kind": '"check"'}, "kind must be one of play, probe, replay, not 'check'"),
    ({"participants": "0"}, "must be at least 1"),
    ({"participants": "true"}, "participants has the wrong type"),
    ({"colour": '"red"'}, "unknown field 'colour'"),
])
def test_arm_errors_name_the_problem(tmp_path, changes, message):
    with pytest.raises(plan.PlanError, match=message):
        plan.load_plan(write(tmp_path, arm(**changes)))


def test_think_aloud_is_accepted_with_room_to_think(tmp_path):
    loaded = plan.load_plan(write(tmp_path, arm(model='"small-thinking"', reply='"think-aloud"', think_words="50")))
    assert loaded.arm("main").think_words == 50


@pytest.mark.parametrize("models, message", [
    (MODELS.replace('cache = "marker"', 'cache = "always"'), "cache must be one of"),
    (MODELS.replace('reasoning = "medium"', 'reasoning = "extreme"'), "reasoning must be one of"),
    (MODELS.replace('provider = "vendor"\nreasoning = "none"\nmax_tokens = 200\ncache = "marker"',
                    'reasoning = "none"\nmax_tokens = 200\ncache = "marker"'), r"\[small\]: missing provider"),
    (MODELS.replace('top_p = "not-settable"', 'top_p = 0.9'), "sampling.top_p must be"),
    (MODELS.replace("max_tokens = 4000", "max_tokens = 0"), "max_tokens must be positive"),
    (MODELS + "\n[broken", "models.toml"),
    (MODELS.replace("temperature = { sent = 1.0 }", "max_tokens = { sent = 99999 }"),
     "sampling.max_tokens is not a sampling parameter"),
    (MODELS.replace("temperature = { sent = 1.0 }", "model = { sent = 1 }"), "sampling.model is not a sampling"),
    (MODELS.replace("temperature = { sent = 1.0 }", 'provider = "default"'), "sampling.provider is not a sampling"),
    (MODELS.replace("temperature = { sent = 1.0 }", "temperature = { sent = true }"), "must be sent as a number"),
    (MODELS.replace('provider = "vendor"\nreasoning = "none"', 'provider = ""\nreasoning = "none"'),
     r"\[small\]: provider must be a name"),
    (MODELS.replace('slug = "vendor/small-1"', 'slug = " "'), "slug must be a name"),
    (MODELS.replace('slug = "vendor/small-1"', 'slug = "vendor/small-1 "'), "slug must be a name"),
])
def test_model_errors_name_the_problem(tmp_path, models, message):
    with pytest.raises(plan.PlanError, match=message):
        plan.load_plan(write(tmp_path, models=models))


def test_budgets_together_stay_within_the_project_limit(tmp_path):
    arms = "".join(arm(f"a{i}", budget="20.0", first_participant=str(10 * i)) for i in range(3))
    with pytest.raises(plan.PlanError, match="add up to .60.00"):
        plan.load_plan(write(tmp_path, arms))


def test_overlapping_seeds_of_one_configuration_are_flagged(tmp_path):
    arms = (arm("main") + arm("control", structure='"shuffled"', first_participant="2")
            + arm("later", first_participant="6") + arm("other-model", model='"small-thinking"')
            + arm("other-cell", cells='["smooth/accumulation"]'))
    loaded = plan.load_plan(write(tmp_path, arms))
    assert len(loaded.warnings) == 1
    assert "main and control" in loaded.warnings[0] and "seeds 2..3" in loaded.warnings[0]
    assert "rough/accumulation, smooth/maximization" in loaded.warnings[0]


PROBE = """
[arm.beliefs]
kind = "probe"
model = "small-thinking"
task = "wu2018"
prompt = "standard"
structure = "structured"
cells = ["smooth/accumulation"]
states = "standard"
n_states = 6
asks = 2
tiles_per_bin = 3
budget = 2.0
pilot_counts = true
"""

REPLAY = """
[arm.again]
kind = "replay"
model = "small"
task = "wu2018"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["smooth/accumulation"]
states = "own-play:main"
n_states = 6
mode = "transplant"
repeat = 5
budget = 2.0
pilot_counts = false
"""

def test_probe_and_replay_arms_are_typed(tmp_path):
    loaded = plan.load_plan(write(tmp_path, arm() + PROBE + REPLAY))
    beliefs, again = (loaded.arm(name) for name in ("beliefs", "again"))
    assert (beliefs.states, beliefs.n_states, beliefs.asks, beliefs.tiles_per_bin) == ("standard", 6, 2, 3)
    assert beliefs.reply == "" and beliefs.source_arm is None and beliefs.participants == 0
    assert (again.states, again.source_arm, again.mode, again.repeat) == ("own-play:main", "main", "transplant", 5)
    assert loaded.warnings == ()
    record = __import__("dataclasses").asdict(again)
    assert plan.arm_from_record(__import__("json").loads(__import__("json").dumps(record))) == again
    model = loaded.models["small"]
    assert plan.model_from_record(__import__("dataclasses").asdict(model)) == model


@pytest.mark.parametrize("text, message", [
    (PROBE.replace('model = "small-thinking"', 'model = "small"'), "a probe of up to 17 tiles needs an output limit"),
    (PROBE.replace("asks = 2\n", ""), r"\[arm.beliefs\]: missing asks"),
    (PROBE.replace('states = "standard"', 'states = "random"'), "states must be"),
    (PROBE.replace('states = "standard"', 'states = "own-play:"'), "states must be"),
    (PROBE.replace('states = "standard"', 'states = "own-play:nobody"'), "needs a play arm 'nobody'"),
    (PROBE.replace('states = "standard"', 'states = "own-play:main"'), "of the same task and configuration"),
    (PROBE + 'reply = "answer-only"\n', "unknown field 'reply'"),
    (PROBE.replace("n_states = 6", "n_states = 0"), "n_states must be at least 1"),
    (REPLAY.replace('mode = "transplant"', 'mode = "swap"'), "mode must be one of repeat, transplant"),
    (REPLAY.replace("repeat = 5\n", ""), "missing repeat"),
    (REPLAY + "asks = 2\n", "unknown field 'asks'"),
    (REPLAY.replace('kind = "replay"\n', ""), "missing kind"),
])
def test_errors_of_the_other_kinds_name_the_problem(tmp_path, text, message):
    with pytest.raises(plan.PlanError, match=message):
        plan.load_plan(write(tmp_path, arm() + text))


def test_human_state_replays_are_declared_with_their_states(tmp_path):
    human = REPLAY.replace('states = "own-play:main"', 'states = "human"').replace('"transplant"', '"repeat"')
    loaded = plan.load_plan(write(tmp_path, human)).arms["again"]
    assert (loaded.mode, loaded.states, loaded.source_arm, loaded.cut) == ("repeat", "human", None, 0)
    horizon = plan.load_plan(write(tmp_path, human.replace('"repeat"', '"horizon"') + "cut = 19\n")).arms["again"]
    assert (horizon.mode, horizon.cut) == ("horizon", 19)
    beliefs = plan.load_plan(write(tmp_path, PROBE.replace('states = "standard"', 'states = "human"'))).arms
    assert next(iter(beliefs.values())).states == "human"  # probes may be asked on people's boards too
    with pytest.raises(plan.PlanError, match="needs task wu2018 and structure structured"):
        plan.load_plan(write(tmp_path, human.replace('structure = "structured"', 'structure = "shuffled"')))
    with pytest.raises(plan.PlanError, match="leaves no click"):
        plan.load_plan(write(tmp_path, human + "cut = 20\n"))


def test_human_rounds_need_the_human_task(tmp_path):
    loaded = plan.load_plan(write(tmp_path, arm(rounds='"human"', first_participant="1")))
    assert loaded.arm("main").rounds == "human"
    with pytest.raises(plan.PlanError, match="needs task wu2018 and structure structured"):
        plan.load_plan(write(tmp_path, arm(rounds='"human"', structure='"shuffled"')))
    with pytest.raises(plan.PlanError, match="rounds must be one of generated, human"):
        plan.load_plan(write(tmp_path, arm(rounds='"recorded"')))
    paired = arm(rounds='"human"', first_participant="1") + arm("generated")
    assert plan.load_plan(write(tmp_path, paired)).warnings == ()  # different rounds, no shared seeds


def test_workers_are_bounded(tmp_path):
    plan.load_plan(write(tmp_path, arm("main", workers="32")))
    with pytest.raises(plan.PlanError, match="workers must be at most 32"):
        plan.load_plan(write(tmp_path, arm("main", workers="1000")))


def test_own_play_states_come_from_a_play_arm_of_the_same_condition(tmp_path):
    probe = REPLAY  # a replay arm on the states of the play arm "main", same configuration, structured, standard
    plan.load_plan(write(tmp_path, arm("main") + probe))
    with pytest.raises(plan.PlanError, match="are states the model was in under structure 'shuffled' and prompt "
                                             "'standard'; the arm must have the same structure and prompt"):
        plan.load_plan(write(tmp_path, arm("main", structure='"shuffled"') + probe))
    with pytest.raises(plan.PlanError, match="the same structure and prompt, not 'structured' and 'standard'"):
        plan.load_plan(write(tmp_path, arm("main", prompt='"board"') + probe))
    plan.load_plan(write(tmp_path, arm("main", structure='"shuffled"') + probe.replace('"structured"', '"shuffled"')))
    with pytest.raises(plan.PlanError, match="needs a play arm 'main' of the same task and configuration"):
        plan.load_plan(write(tmp_path, arm("main", model='"small-thinking"') + probe))
    with pytest.raises(plan.PlanError, match="needs a play arm 'main'"):
        plan.load_plan(write(tmp_path, probe))


@pytest.mark.parametrize("name", ['"a/b"', '"a\\b"', '"main arm"', '".hidden"', '"a:b"', '"bü"', '""'])
def test_an_arm_name_is_a_plain_file_name(tmp_path, name):
    """An arm's name becomes part of file names (run folders, the arm's lock), so it is
    letters, digits, `_`, `.` and `-`, starting with a letter or digit."""
    with pytest.raises(plan.PlanError, match="arm name"):
        plan.load_plan(write(tmp_path, ARM.replace("[arm.{name}]", f"[arm.{name}]")))

