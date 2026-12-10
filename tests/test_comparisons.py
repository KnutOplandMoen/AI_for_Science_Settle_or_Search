"""The paired comparisons (pipeline.comparisons) on a small play arm made with the fake API:
they read the folders of an arm, with its counting pilot, and the human data, and write the
tables the paper's numbers come from."""
import pandas as pd
import pytest

import fakes
from fakes import ENTRY, FakeAPI
from pipeline import analysis, comparisons, pilot, run
from pipeline.task import WU2018

PAPER = """
[arm.paper-sonnet]
kind = "play"
model = "fake"
task = "wu2018"
prompt = "standard"
reply = "answer-only"
structure = "structured"
cells = ["rough/accumulation", "smooth/accumulation"]
rounds = "human"
first_participant = 1
participants = 6
budget = 5.0
pilot_counts = true
workers = 2
"""


@pytest.fixture
def played(tmp_path):
    """A finished play arm on the recorded rounds of human participants 1 to 6 (their
    accumulation participants), with a counting pilot; returns the runs folder."""
    plan_dir, runs_dir, loaded = fakes.experiment(tmp_path, PAPER)
    api = FakeAPI(WU2018.shape)
    pilot.run_pilot("paper-sonnet", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir,
                    plan_dir=plan_dir)
    run.run_arm("paper-sonnet", plan=loaded, client=api.client(), entry=ENTRY, runs_dir=runs_dir, plan_dir=plan_dir)
    return runs_dir


def assert_line_ends(out):
    """Every file written ends its lines with a line feed alone, on every system."""
    written = [path for path in out.rglob("*") if path.is_file()]
    assert written and not [path.name for path in written if b"\r" in path.read_bytes()]


def test_an_arm_is_read_with_its_counting_pilot_and_compared_with_the_people(played, tmp_path):
    out = tmp_path / "comparisons"
    tables = comparisons.comparisons(played, out, ["sonnet"])
    assert set(tables) == {"matched_vs_people"}
    assert (out / "rounds" / "paper-sonnet.csv").exists() and (out / "rounds" / "people.csv").exists()
    folders = comparisons.data_folders("paper-sonnet", played)
    assert len(folders) == 2 and any(folder.name.endswith("_pilot") for folder in folders)
    trials = pd.concat([pd.read_csv(folder / "trials.csv") for folder in folders], ignore_index=True)
    model = analysis.game_rounds(trials)
    people = analysis.game_rounds(analysis.human_trials())
    expected = analysis.paired(model, people)
    written = pd.read_csv(out / "matched_vs_people.csv")
    assert written["participants"].iloc[0] == model.drop_duplicates(["env_class", "participant"]).shape[0]
    pd.testing.assert_series_equal(written.set_index("measure")["difference"],
                                   expected.set_index("measure")["difference"], check_names=False)
    assert_line_ends(out)


def test_missing_arms_leave_their_tables_out(played, tmp_path):
    out = tmp_path / "again"
    comparisons.main(["--out", str(out), "--runs", str(played), "--models", "sonnet", "haiku"])
    assert not (out / "rounds" / "paper-haiku.csv").exists()
    assert not (out / "shuffled.csv").exists() and (out / "matched_vs_people.csv").exists()
    assert_line_ends(out)
