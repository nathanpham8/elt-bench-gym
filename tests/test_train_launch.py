"""The settings of a long training run, with Tinker replaced by written replies: no Tinker call, no credentials.

- The reward trained on can be the cell rule; every report holds the reward under both rules.
- A group whose valid attempts all got the same reward can be left out of training: no training pass, no training
  cost, and it is not taken for a batch skipped for a failure of ours.
- The run can end itself after a number of solved batches in a row.
- A kept checkpoint every N batches, the training state alone after every other trained batch, and a resume starts
  from the last trained batch either way.

Needs tinker-cookbook (requirements-tinker.txt); skipped without it.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("tinker_cookbook")

sys.path.insert(0, str(Path(__file__).parent))
from test_train_loop import _run, _train, tinker_stand_in  # noqa: E402, F401  (the fixture)

from elt_rlvr import stand_in, train  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
NOTHING = ["I am done." + stand_in.END]


def written(attempt, name="oracle"):
    return stand_in.as_written_back(stand_in.project_turns(attempt, name))


def rows(out):
    return [json.loads(x) for x in (Path(out) / "cookbook" / "checkpoints.jsonl").read_text().splitlines() if x.strip()]


# ---- the reward trained on

def test_with_cell_credit_the_loop_trains_on_the_cell_rule_and_each_report_holds_both_rewards(tinker_stand_in, tmp_path):
    tinker_stand_in(lambda index, attempt: written(attempt, "broken" if index == 0 else "oracle"))
    out = tmp_path / "cell"
    (record,) = _train(_run(out, group_size=2, batches=1, cell_credit=True))
    reports = [a["report"] for a in record["groups"][0]["attempts"]]
    by_rule = [r["reward_by_rule"] for r in reports]
    assert all(set(x) == {"column_rule", "cell_rule"} for x in by_rule)
    assert all(r["settings"]["cell_credit"] is True for r in reports)
    # the loop was given the cell rule's reward, and for the partial attempt the two rules differ
    assert record["rewards"] == [[by_rule[0]["cell_rule"], 1.0]] and reports[0]["reward"] == by_rule[0]["cell_rule"]
    assert by_rule[0]["column_rule"] < by_rule[0]["cell_rule"] < 1 and by_rule[1] == {"column_rule": 1.0, "cell_rule": 1.0}
    assert json.loads((out / "run.json").read_text())["reward_settings"]["cell_credit"] is True

    tinker_stand_in(lambda index, attempt: written(attempt, "broken" if index == 0 else "oracle"))
    (record,) = _train(_run(tmp_path / "column", group_size=2, batches=1))  # the default: the column rule
    reports = [a["report"] for a in record["groups"][0]["attempts"]]
    assert record["rewards"] == [[by_rule[0]["column_rule"], 1.0]] and reports[0]["settings"]["cell_credit"] is False
    assert reports[0]["reward_by_rule"] == by_rule[0]  # the same attempt, the same two numbers, whichever rule is on


# ---- constant groups

def test_a_constant_group_skips_its_training_pass_and_is_not_counted_as_a_skipped_batch(tinker_stand_in, tmp_path):
    def script(index, attempt):  # batch 0: rewards differ. Batches 1 to 4: both attempts do nothing (constant at 0)
        return written(attempt) if stand_in.batch_of(attempt) == 0 and index == 0 else NOTHING

    state = tinker_stand_in(script)
    out = tmp_path / "run"
    records = _train(_run(out, group_size=2, batches=5, skip_constant_groups=True))
    assert [r["status"] for r in records] == ["trained"] + ["constant reward, not trained"] * 4
    assert len(state.training.sent) == 1 and len(state.training.adam) == 1  # one training pass in five batches
    # four in a row did not stop the run (max_skipped_batches is 3): they are not failures of ours
    summary = json.loads((out / "run.json").read_text())
    assert summary["stopped"] is None and summary["error"] is None and summary["batches_skipped"] == 0
    constant = records[1]
    group = constant["groups"][0]
    assert constant["rewards"] == [[0.0, 0.0]] and constant["training_signal"] is False and constant["solved"] is False
    assert constant["dropped_groups"] == [0] and "every advantage is 0" in group["not_trained"]
    assert any("NOT TRAINED" in n for n in constant["notes"]) and constant["training_metrics"] is None
    # it costs its sampling only
    assert constant["cost_at_list_price"] == pytest.approx(group["sampling"]["dollars_at_list_price"])
    assert records[0]["cost_at_list_price"] > records[0]["groups"][0]["sampling"]["dollars_at_list_price"]
    # nothing was saved after it, and the batches after it still sample from the weights saved after batch 0
    assert constant["sampler_path_after"] is None and constant["state_path_after"] is None
    assert {r["state_path_before"] for r in records[1:]} == {"tinker://stand-in/state/000001"}
    assert {r["weights_before_saved_after_batch"] for r in records[1:]} == {0}
    assert "CONSTANT REWARD, NOT TRAINED: batch 1 group 0" in (out / "cookbook" / "logs.log").read_text()
    assert not list(out.glob("batch_*/*/area"))

    # without the setting the loop trains on the constant group, as before
    state = tinker_stand_in(lambda index, attempt: NOTHING)
    (record,) = _train(_run(tmp_path / "kept", group_size=2, batches=1))
    assert record["status"] == "trained" and len(state.training.adam) == 1 and "not_trained" not in record["groups"][0]


# ---- solved batches

def test_the_run_ends_itself_after_solved_batches_in_a_row(tinker_stand_in, tmp_path):
    def script(index, attempt):  # batch 0 solved, batch 1 not, batches 2 and later solved
        return NOTHING if stand_in.batch_of(attempt) == 1 and index == 1 else written(attempt)

    state = tinker_stand_in(script)
    out = tmp_path / "run"
    records = _train(_run(out, group_size=2, batches=8, skip_constant_groups=True, stop_after_solved_batches=2))
    assert [r["solved"] for r in records] == [True, False, True, True]  # the streak starts again after batch 1
    assert [r["status"] for r in records] == ["constant reward, not trained", "trained", "constant reward, not trained",
                                              "constant reward, not trained"]
    summary = json.loads((out / "run.json").read_text())
    assert summary["stopped"].startswith("before batch 4: in each of the last 2 batches every valid attempt got reward 1")
    assert summary["error"] is None and not (out / "batch_000004").exists()
    assert sorted(set(state.sampler.batches)) == [f"batch_{i:06d}" for i in range(4)]
    # the weights of the one trained batch are saved: a resume would start there
    assert summary["last_saved_state_path"] == "tinker://stand-in/state/000002" and len(state.training.adam) == 1

    # a solved batch counts whether or not it was trained on
    state = tinker_stand_in(lambda index, attempt: written(attempt))
    out = tmp_path / "trained"
    records = _train(_run(out, group_size=2, batches=8, stop_after_solved_batches=3))
    assert [r["status"] for r in records] == ["trained"] * 3 and [r["solved"] for r in records] == [True] * 3
    assert json.loads((out / "run.json").read_text())["stopped"].startswith("before batch 3: in each of the last 3")


def test_a_batch_skipped_for_too_few_valid_attempts_is_not_solved():
    group = {"group": 0, "rewards": [1.0], "group_size": 1, "constant_reward": True, "advantages": [0.0],
             "skipped": "only 1 of 4 attempts were valid", "sampling": {"dollars_at_list_price": 0.1},
             "training": {"dollars_at_list_price": 0.1}}
    solved = {"batch": 0, "status": "trained", "solved": True}
    assert train.why_stop("/nonexistent", [solved, {**solved, "batch": 1}], 2, None, 3, 2).startswith("in each of the last 2")
    assert train.why_stop("/nonexistent", [solved, {"batch": 1, "status": "skipped", "solved": False}], 2, None, 3, 2) is None
    assert train.why_stop("/nonexistent", [solved, {**solved, "batch": 1}], 2, None, 3, None) is None
    assert train.group_cost(group) == 0.1 and train.group_cost({**group, "skipped": None, "not_trained": "constant"}) == 0.1
    assert train.group_cost({**group, "skipped": None}) == pytest.approx(0.2)


# ---- checkpoints and resuming

def test_save_every_sets_a_kept_checkpoint_every_n_batches_and_the_state_after_every_other(tmp_path):
    made = train.config(train.Run(out=str(tmp_path), task="wall_fasteners", kind="local_container", save_every=5))
    assert made.save_every == 5 and made.rolling_save_every == 1 and made.rolling_ttl_seconds == made.ttl_seconds
    made = train.config(train.Run(out=str(tmp_path), task="wall_fasteners", kind="local_container"))
    assert made.save_every == 1 and made.rolling_save_every == 0  # every batch a kept checkpoint: nothing else needed
    with pytest.raises(ValueError, match="save_every"):
        train.config(train.Run(out=str(tmp_path), task="wall_fasteners", kind="local_container", save_every=0))


class Killed(BaseException):
    """Stands for the process being stopped from outside in the middle of a batch."""


def test_with_a_checkpoint_every_second_batch_a_killed_run_resumes_from_the_state_saved_after_its_last_batch(tinker_stand_in, tmp_path):
    def script(index, attempt):
        if stand_in.batch_of(attempt) == 3 and index == 1 and not state.resumed_from:
            def killed():
                raise Killed()
            return [killed]
        return written(attempt) if index == 0 else NOTHING

    state = tinker_stand_in(script)
    out = tmp_path / "run"
    with pytest.raises(Killed):
        _train(_run(out, group_size=2, batches=5, save_every=2))
    assert len(state.training.adam) == 3
    # after batches 0 and 2 the state alone, after batch 1 a kept checkpoint with the sampler weights too
    assert [(r["name"], r["batch"], bool(r.get("state_path")), bool(r.get("sampler_path"))) for r in rows(out)] == [
        ("000001", 1, True, False), ("000002", 2, True, True), ("000003", 3, True, False)]
    summary = json.loads((out / "run.json").read_text())
    assert summary["last_saved_state_path"] == "tinker://stand-in/state/000003" and summary["last_saved_batch"] == 3
    assert summary["save_every"] == 2 and summary["rolling_save_every"] == 1

    state.sampler.batches.clear()
    state.asked = None  # a new adapter is asked for only at a first start
    records = _train(_run(out, group_size=2, batches=5, save_every=2), resume=True)
    # the resume loaded the state saved after batch 2, the latest, and sampled batches 3 and 4 from it and no other
    assert state.resumed_from == ["tinker://stand-in/state/000003"] and state.asked is None
    assert state.sampler.weights == "tinker://stand-in/state/000003"
    assert sorted(set(state.sampler.batches)) == ["batch_000003", "batch_000004"]
    assert [r["status"] for r in records] == ["trained"] * 5 and len(state.training.adam) == 2
    assert [r["state_path_before"] for r in records] == [None] + [f"tinker://stand-in/state/{i:06d}" for i in (1, 2, 3, 4)]
    # a sampler path is on record only where the save was a kept checkpoint
    assert [r["sampler_path_before"] for r in records] == [None, None, "tinker://stand-in/sampler/000002", None,
                                                           "tinker://stand-in/sampler/000004"]
    assert records[4]["sampler_path_after"] == "tinker://stand-in/sampler/final"
    summary = json.loads((out / "run.json").read_text())
    assert summary["resumed_at_batch"] == 3 and summary["set_aside_by_resume"] == ["not_resumed/batch_000003_0"]
    assert summary["final_state_path"] == "tinker://stand-in/state/final"


def test_a_clean_stop_waits_for_the_state_of_the_last_trained_batch(tinker_stand_in, tmp_path):
    """The state after a batch is saved in the background. A run that ends itself right after a training step (the
    spending cap here) must still leave that state: a resume starts from it."""
    tinker_stand_in(lambda index, attempt: written(attempt) if index == 0 else NOTHING)
    (one,) = _train(_run(tmp_path / "probe", group_size=2, batches=1))
    state = tinker_stand_in(lambda index, attempt: written(attempt) if index == 0 else NOTHING)
    out = tmp_path / "run"
    records = _train(_run(out, group_size=2, batches=5, save_every=5, max_run_dollars=1.5 * one["cost_at_list_price"]))
    assert [r["status"] for r in records] == ["trained"] and len(state.training.adam) == 1
    summary = json.loads((out / "run.json").read_text())
    assert summary["stopped"].startswith("before batch 1: the run has cost $")
    assert summary["last_saved_state_path"] == "tinker://stand-in/state/000001" and summary["last_saved_batch"] == 1
    assert records[0]["state_path_after"] == "tinker://stand-in/state/000001"


# ---- the launch command itself

def test_the_stand_in_switch_refuses_a_task_it_has_no_replies_for(tmp_path):
    done = subprocess.run([sys.executable, str(REPO / "scripts/train.py"), "--out", str(tmp_path / "run"), "--stand-in",
                           "--kind", "local_container", "--task", "human_resources"], capture_output=True, text=True)
    assert done.returncode == 2 and "written replies for wall_fasteners only" in done.stderr
    assert not (tmp_path / "run").exists()


def test_the_stand_in_plays_a_mixed_group_and_every_third_batch_a_solved_one():
    class At:
        def __init__(self, batch):
            self.area = type("Area", (), {"run_dir": Path(f"/runs/batch_{batch:06d}/attempt")})()

    def name(index, batch):  # which written attempt launch_script would play, without building its replies
        return "oracle" if batch % 3 == 2 else stand_in.MIX[(index + batch) % len(stand_in.MIX)]

    assert stand_in.batch_of(At(7)) == 7
    assert [name(i, 0) for i in range(8)] == ["oracle", "broken", "copy_only", "nothing"] * 2
    assert {name(i, 2) for i in range(8)} == {"oracle"} and {name(i, 5) for i in range(8)} == {"oracle"}
    assert stand_in.launch_script(3, At(0)) == NOTHING
