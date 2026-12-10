"""The prompt: coordinates round-trip, the parser, goal strings, shapes and the pinned text."""
import hashlib
import json
import re
from pathlib import Path

import pytest

from pipeline import prompt
from pipeline.task import WU2018, Round, grid_task, make_participant

GOLDEN = json.loads((Path(__file__).parent / "golden_prompt.json").read_text())
SHAPES = [(11, 11), (30, 30), (6, 6, 6), (5, 5, 5, 5)]
CUBE = grid_task((6, 6, 6))
TESSERACT = grid_task((5, 5, 5, 5), horizons=(10,), pool_size=12)
WIDE = grid_task((30, 30))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def played(spec, env_class="smooth", participant=0, round_index=0, clicks=(5, 5, 0)):
    plan = make_participant(spec, env_class, participant)
    round_state = Round(spec, plan.rounds[round_index])
    for tile in clicks:
        round_state.choose(tile)
    return plan, round_state


def golden_texts() -> dict[str, str]:
    """The rendered texts whose hashes are pinned: every goal and reply on several shapes."""
    texts = {}
    for spec in (WU2018, CUBE, TESSERACT, WIDE):
        for goal in spec.goals:
            plan, round_state = played(spec)
            texts[f"{spec.name}/{goal}/prefix"] = prompt.render_prefix(plan, goal)
            texts[f"{spec.name}/{goal}/answer-only"] = prompt.render_state(round_state, goal)
            texts[f"{spec.name}/{goal}/think-aloud"] = prompt.render_state(
                round_state, goal, reply="think-aloud", think_words=80)
            texts[f"{spec.name}/{goal}/probe"] = prompt.render_probe(round_state, [0, 7, 30], goal)
    return texts


# --------------------------------------------------------------------------------------
# Coordinates and the decision parser
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", SHAPES)
def test_every_tile_round_trips_through_text(shape):
    n_tiles = 1
    for size in shape:
        n_tiles *= size
    for tile in range(n_tiles):
        text = prompt.to_text(tile, shape)
        assert prompt.parse_reply(f"ANSWER: {text}", shape) == prompt.Parsed(tile, "ok", True)


def test_coordinates_are_one_based_and_row_major():
    assert prompt.to_text(0, (11, 11)) == "(1, 1)"
    assert prompt.to_text(10, (11, 11)) == "(1, 11)"
    assert prompt.to_text(11, (11, 11)) == "(2, 1)"
    assert prompt.to_text(215, (6, 6, 6)) == "(6, 6, 6)"
    assert prompt.axis_names(2) == ("row", "column")
    assert prompt.axis_names(3) == ("c1", "c2", "c3")
    assert prompt.answer_form((5, 5, 5, 5)) == "(c1, c2, c3, c4)"


def test_the_last_answer_line_decides():
    reply = "ANSWER: (1, 1)\nOn second thought:\nANSWER: (2, 3)"
    assert prompt.parse_reply(reply, (11, 11)) == prompt.Parsed(11 + 2, "ok", False)
    reply = "ANSWER: (2, 3)\nANSWER: (99, 1)"
    assert prompt.parse_reply(reply, (11, 11)).reason == "out_of_range"


@pytest.mark.parametrize("reply, reason", [
    ("", "no_answer"),
    (None, "no_answer"),
    ("I would click the corner.", "no_answer"),
    ("answer: (2, 3)", "no_answer"),
    ("ANSWER: 2, 3", "malformed"),
    ("ANSWER: (row, column)", "malformed"),
    ("ANSWER: (2, 3) because it is close to the best tile", "malformed"),
    ("ANSWER: (2.0, 3)", "malformed"),
    ("ANSWER: (2)", "wrong_arity"),
    ("ANSWER: (2, 3, 4)", "wrong_arity"),
    ("ANSWER: (0, 3)", "out_of_range"),
    ("ANSWER: (12, 3)", "out_of_range"),
    ("ANSWER: (-1, 3)", "out_of_range"),
    ("ANSWER: (3, 12)", "out_of_range"),
])
def test_invalid_replies_are_not_repaired(reply, reason):
    parsed = prompt.parse_reply(reply, (11, 11))
    assert parsed.tile is None and parsed.reason == reason


@pytest.mark.parametrize("reply, strict", [
    ("ANSWER: (2, 3)", True),
    ("  ANSWER: (2, 3)\n", True),
    ("ANSWER: (2,3)", False),
    ("ANSWER:(2, 3)", False),
    ("**ANSWER: (2, 3)**", False),
    ("ANSWER: (2, 3).", False),
    ("The area near the start looks good.\nANSWER: (2, 3)", False),
    ("ANSWER: (2, 3)\nI chose it because it is unexplored.", False),
])
def test_strict_flag_marks_exactly_the_requested_line(reply, strict):
    assert prompt.parse_reply(reply, (11, 11)) == prompt.Parsed(13, "ok", strict)


def test_wrong_arity_in_three_dimensions():
    assert prompt.parse_reply("ANSWER: (2, 3)", (6, 6, 6)).reason == "wrong_arity"
    assert prompt.parse_reply("ANSWER: (2, 3, 7)", (6, 6, 6)).reason == "out_of_range"
    assert prompt.parse_reply("ANSWER: (1, 1, 2)", (6, 6, 6)).tile == 1


# --------------------------------------------------------------------------------------
# The rendered text
# --------------------------------------------------------------------------------------


def test_goal_changes_only_its_named_strings():
    plan, round_state = played(WU2018)
    texts = {goal: prompt.render_prefix(plan, goal) + prompt.render_state(round_state, goal)
             for goal in WU2018.goals}
    shown = [observation.shown for observation in round_state.history]
    fill = {"n_rounds": WU2018.rounds, "score": sum(shown), "best": max(shown)}
    neutral = dict(texts)
    for goal, strings in prompt.GOALS.items():
        for key, string in strings.items():
            string = string.format(**fill)
            assert string in texts[goal]
            neutral[goal] = neutral[goal].replace(string, f"<{key}>")
    assert neutral["accumulation"] == neutral["maximization"]
    assert texts["accumulation"] != texts["maximization"]


def test_unknown_names_are_refused():
    plan, round_state = played(WU2018)
    with pytest.raises(ValueError, match="unknown goal"):
        prompt.render_prefix(plan, "exploration")
    with pytest.raises(ValueError, match="unknown reply instruction"):
        prompt.render_state(round_state, "accumulation", reply="essay")
    with pytest.raises(ValueError, match="unknown prompt version"):
        prompt.render_prefix(plan, "accumulation", version="missing")


def test_instructions_state_the_task_facts():
    plan, round_state = played(WU2018)
    prefix = prompt.render_prefix(plan, "accumulation")
    assert "a series of 8 different grids" in prefix
    assert "either 20 or 40 clicks" in prefix
    assert "can also be reselected" in prefix and "small changes in the point value" in prefix
    assert "121 tiles, arranged as 11 x 11" in prefix
    assert prompt.TEXT["structure_hint"] in prefix
    state = prompt.render_state(round_state, "accumulation")
    assert "This is grid 1 of 8." in state
    assert "Number of grids left: 8" in state
    assert f"Number of clicks left: {round_state.clicks_left}" in state
    assert state.endswith("ANSWER: (row, column)")


@pytest.mark.parametrize("spec", [WU2018, CUBE, TESSERACT, WIDE], ids=lambda spec: spec.name)
def test_text_has_no_forbidden_content(spec):
    plan, round_state = played(spec)
    for goal in spec.goals:
        prefix = prompt.render_prefix(plan, goal)
        text = prefix + prompt.render_state(round_state, goal, reply="think-aloud")
        for word in ("bandit", "gaussian", "length-scale", "lengthscale", "kernel", "generalization",
                     "generalisation", "$", "dollar", "usd"):
            assert word not in text.lower()
        assert not re.search(r"\bcents?\b", text.lower())
        assert "{" not in text and "}" not in text
        assert "\n\n\n" not in text
        # No coordinate is given as an example of an answer.
        assert not re.search(r"ANSWER: \(\d", text)
        instructions = prefix.split(prompt.TEXT["examples"])[0]
        assert not re.search(r"\(\d+(, \d+)+\)", instructions)


def test_grid_description_follows_the_shape():
    assert "(row, column)" in prompt.grid_text((11, 11))
    assert "row: from 1 to 11\ncolumn: from 1 to 11" in prompt.grid_text((11, 11))
    text = prompt.grid_text((6, 5, 4))
    assert "120 tiles, arranged as 6 x 5 x 4" in text
    assert "c1: from 1 to 6\nc2: from 1 to 5\nc3: from 1 to 4" in text
    assert prompt.TEXT["nearby"] in text and prompt.TEXT["nearby"] in prompt.grid_text((11, 11))


def test_example_grids_are_tables_in_two_dimensions():
    plan, _ = played(WU2018)
    prefix = prompt.render_prefix(plan, "accumulation")
    assert prefix.count("Example ") == WU2018.n_examples
    first = plan.examples[0].points
    rows = re.findall(r"^row \d+: +(.*)$", prefix, flags=re.M)
    assert len(rows) == 4 * 11
    assert [[int(v) for v in row.split()] for row in rows[:11]] == first.tolist()


def test_example_grids_are_lists_beyond_two_dimensions():
    plan, _ = played(CUBE)
    prefix = prompt.render_prefix(plan, "accumulation")
    lines = re.findall(r"^(\(\d+, \d+, \d+\)) -> (\d+)$", prefix, flags=re.M)
    assert len(lines) == 4 * 216
    points = plan.examples[0].points
    assert lines[:216] == [(prompt.to_text(t, CUBE.shape), str(int(points.flat[t]))) for t in range(216)]


@pytest.mark.parametrize("spec", [TESSERACT, WIDE], ids=lambda spec: spec.name)
def test_example_grids_are_omitted_when_too_large(spec):
    plan, _ = played(spec)
    assert spec.n_tiles * spec.n_examples > prompt.MAX_EXAMPLE_CELLS
    prefix = prompt.render_prefix(plan, "accumulation")
    assert "Example" not in prefix and prompt.TEXT["examples"] not in prefix
    assert prefix.endswith("differing between grids.\n\n")


def test_history_lists_clicks_in_order_with_repeats():
    _, round_state = played(WU2018, clicks=(5, 5, 0))
    shown = [observation.shown for observation in round_state.history]
    start = prompt.to_text(round_state.plan.start, (11, 11))
    assert prompt.history_text(round_state).splitlines() == [
        f"start (revealed for you): {start} -> {shown[0]} points",
        f"click 1: (1, 6) -> {shown[1]} points",
        f"click 2: (1, 6) -> {shown[2]} points",
        f"click 3: (1, 1) -> {shown[3]} points",
    ]


def test_prefix_is_the_same_for_every_state_of_a_participant():
    plan = make_participant(WU2018, "rough", 3)
    assert prompt.render_prefix(plan, "accumulation") == prompt.render_prefix(plan, "accumulation")
    other = make_participant(WU2018, "rough", 4)
    assert prompt.render_prefix(plan, "accumulation") != prompt.render_prefix(other, "accumulation")


def test_empty_slots_render_as_nothing():
    assert prompt._fill("a\n\n{x}\n\nb\n{y}\n", {"x": "", "y": ""}) == "a\n\nb"
    assert prompt._fill("a\n\n{x}\n\nb", {"x": "hint"}) == "a\n\nhint\n\nb"
    with pytest.raises(KeyError, match="slot"):
        prompt._fill("{unknown_slot}", {})


def test_template_has_a_fixed_and_a_state_part():
    fixed, state = prompt.load_template("standard")
    assert "{structure_hint}" in fixed and "{examples}" in fixed
    assert "{history}" in state and "{question}" in state
    assert "\r" not in fixed + state


# --------------------------------------------------------------------------------------
# Belief probes
# --------------------------------------------------------------------------------------


def test_probe_lists_the_tiles_and_the_reply_form():
    _, round_state = played(WU2018)
    text = prompt.render_probe(round_state, [0, 7, 120], "accumulation")
    assert text.endswith("(row, column): estimate, low, high\n\nTiles:\n(1, 1)\n(1, 8)\n(11, 11)")
    assert prompt.history_text(round_state) in text
    assert "ANSWER" not in text


def test_probe_reply_round_trip():
    tiles = [0, 7, 120]
    reply = "(1, 1): 40, 30, 50\n(1, 8): 35.5, 20, 60\n(11, 11): 10, 5, 15"
    parsed = prompt.parse_probe(reply, (11, 11), tiles)
    assert parsed.strict and parsed.missing == ()
    assert parsed.estimates[7] == prompt.ProbeEstimate(35.5, 20.0, 60.0)
    assert list(parsed.estimates) == tiles


def test_probe_reply_keeps_what_is_parseable():
    reply = ("Here are my estimates:\n(1, 1): 40, 30, 50\n(1, 8): about 35\n(3, 3): 1, 2, 3\n"
             "(12, 1): 1, 2, 3\n(11, 11): 10, 15, 5")
    parsed = prompt.parse_probe(reply, (11, 11), [0, 7, 120])
    assert not parsed.strict
    assert parsed.missing == (7,)
    assert set(parsed.estimates) == {0, 120}
    assert parsed.estimates[120] == prompt.ProbeEstimate(10.0, 15.0, 5.0)  # kept as written
    assert prompt.parse_probe(None, (11, 11), [0]).missing == (0,)


def test_probe_reply_in_three_dimensions():
    parsed = prompt.parse_probe("(1, 1, 2): 40, 30, 50", (6, 6, 6), [1])
    assert parsed.strict and parsed.estimates[1].estimate == 40.0
    assert prompt.parse_probe("(1, 2): 40, 30, 50", (6, 6, 6), [1]).missing == (1,)


# --------------------------------------------------------------------------------------
# Pinned text: a change of wording must be deliberate
# --------------------------------------------------------------------------------------


def test_prompt_hash_is_pinned():
    assert prompt.prompt_hash("standard") == GOLDEN["standard"]["prompt_hash"]


def test_rendered_prompts_are_pinned():
    assert {name: sha(text) for name, text in golden_texts().items()} == GOLDEN["standard"]["rendered"]


def test_a_number_too_long_to_convert_never_makes_a_parser_fail():
    # Python refuses to convert a string of more than 4300 digits to an integer; a reply may
    # hold one. Such a coordinate lies outside every grid; leading zeros are read as written.
    shape = (11, 11)
    assert prompt.parse_reply("ANSWER: (" + "7" * 5000 + ", 3)", shape) == prompt.Parsed(None, "out_of_range", True)
    assert prompt.parse_reply("ANSWER: (-" + "9" * 25 + ", 3)", shape).reason == "out_of_range"
    assert prompt.parse_reply("ANSWER: (" + "0" * 5000 + "5, 3)", shape) == prompt.parse_reply("ANSWER: (5, 3)", shape)
    reply = "(" + "4" * 5000 + ", 1): 40, 30, 50\n(" + "0" * 5000 + "1, 1): 41, 31, 51"
    parsed = prompt.parse_probe(reply, shape, [0])
    assert parsed.missing == () and parsed.estimates[0] == prompt.ProbeEstimate(41.0, 31.0, 51.0)
