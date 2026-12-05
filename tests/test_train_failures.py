"""What a training run does when something goes wrong, through tinker-cookbook's real loop with only Tinker replaced
(the stand-in of test_train_loop.py): no Tinker call, no credentials, no cost.

- A sampled model is never given the backend that runs commands on this machine.
- An attempt is invalid only for a failure of ours (it cannot be started, it cannot be graded, its sampling call
  fails). It is marked with the reason, logged and left out of the group; the rest of the group trains.
- An attempt that causes an error with its own files keeps the reward for the state it reached.
- A batch with too few valid attempts is skipped; three skipped batches in a row stop the run cleanly.
- The spending cap for the whole run stops it cleanly before a batch.
- A stopped run is resumed from its saved weights.
"""

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("tinker_cookbook")

sys.path.insert(0, str(Path(__file__).parent))
import test_env_loop as loop  # noqa: E402
from test_train_loop import _run, _train, tinker_stand_in  # noqa: E402, F401  (the fixture)

from elt_rlvr import train  # noqa: E402
from elt_rlvr.backends import HostBackendRefused  # noqa: E402
from elt_rlvr.destinations.base import DestinationDown  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
NOTHING = ["I am done." + loop.END]


def oracle(attempt, before_submit=None):
    """The correct dbt project, with replies as the renderer writes them back; optionally one more command at the end."""
    turns = loop.oracle_turns(attempt)
    if before_submit:
        turns.insert(3, loop.turn("One more thing.", loop.call("bash", command=before_submit)))
    return [t.replace("\n\n</parameter>", "\n</parameter>") for t in turns]


def batch_of(attempt) -> int:
    return int(attempt.area.run_dir.parent.name.split("_")[1])


def report_of(out, attempt_id) -> dict:
    (path,) = Path(out).glob(f"batch_*/{attempt_id}/report.json")
    return json.loads(path.read_text())


# ---- a sampled model never gets the host

def test_kind_local_is_refused_for_a_sampled_model(tmp_path):
    run = _run(tmp_path / "run")  # wall_fasteners, kind local
    with pytest.raises(HostBackendRefused, match="for scripted attempts and tests only"):
        train.config(run)
    with pytest.raises(HostBackendRefused):
        import asyncio
        asyncio.run(train.train(run))
    assert not (tmp_path / "run").exists()  # refused before anything was made
    train.config(run, scripted_policy=True)  # written replies in place of a model: allowed
    train.config(train.Run(out=str(tmp_path / "run"), task="wall_fasteners", kind="local_container"))


@pytest.mark.parametrize("command", [
    ["scripts/train.py", "--kind", "local", "--task", "wall_fasteners", "--dry-run"],
    ["scripts/train.py", "--kind", "local", "--task", "wall_fasteners"],
    ["scripts/run_group.py", "--kind", "local", "--task", "wall_fasteners"],
    ["scripts/run_rollout.py", "--backend", "local", "--task", "wall_fasteners", "--dry-run"],
    ["scripts/run_rollout.py", "--backend", "local", "--task", "wall_fasteners"],
])
def test_the_scripts_refuse_kind_local(command, tmp_path):
    out = ["--runs" if "run_rollout" in command[0] else "--out", str(tmp_path / "run")]
    done = subprocess.run([sys.executable, str(REPO / command[0]), *command[1:], *out], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})  # no key, no .env values
    assert done.returncode == 2 and "runs the model's commands as plain processes on this machine" in done.stderr
    assert not (tmp_path / "run").exists()


# ---- one attempt's failure stays one attempt's

def test_an_attempt_our_side_cannot_grade_is_invalid_and_the_rest_of_the_group_trains(tinker_stand_in, tmp_path):
    def script(index, attempt):
        if index == 1 and batch_of(attempt) == 0:  # every read of this attempt's grading fails: ours, not its own
            def down(*_a, **_k):
                raise DestinationDown("simulated: warehouse unreachable while grading")
            attempt.grader.grade = down
        return oracle(attempt) if index == 0 else NOTHING

    state = tinker_stand_in(script)
    out = tmp_path / "run"
    first, second = _train(_run(out, group_size=4, batches=2))

    assert first["status"] == "trained" and first["valid_attempts"] == [3] and first["invalid_attempts"] == [1]
    assert first["rewards"] == [[1.0, 0.0, 0.0]]  # the group the loop trained on: the three valid attempts
    assert first["advantages"][0] == pytest.approx([2 / 3, -1 / 3, -1 / 3], abs=1e-6)
    group = first["groups"][0]
    assert [a["index"] for a in group["attempts"]] == [0, 2, 3] and group["attempts_started"] == 4
    (invalid,) = group["invalid_attempts"]
    assert invalid["index"] == 1 and invalid["reason"] == "grading: simulated: warehouse unreachable while grading"
    # marked: its own report says invalid, with the reason, and holds no reward
    report = report_of(out, invalid["attempt_id"])
    assert (report["status"], report["reward"], report["invalid_reason"]) == ("invalid", None, invalid["reason"])
    # logged: when it happened, in the batch record's notes and in the attempts log
    assert f"INVALID ATTEMPT: {invalid['attempt_id']} (position 1 of 4)" in (out / "cookbook" / "logs.log").read_text()
    assert any("INVALID ATTEMPT" in n and invalid["reason"] in n for n in first["notes"])
    lines = [json.loads(x) for x in (out / "batch_000000" / "run_log.jsonl").read_text().splitlines()]
    assert [x["invalid_reason"] for x in lines if x["status"] == "invalid"] == [invalid["reason"]]
    # left out: the optimizer got examples of three attempts, and what the invalid one sampled is still counted as cost
    assert len(state.training.sent[0][1]) == 3 and invalid["turns"] == 1 and invalid["sampled_tokens"] > 0
    assert group["sampling"]["invalid_attempts"]["dollars_at_list_price"] == invalid["dollars_at_list_price"] > 0
    assert not list(out.glob("batch_*/*/area"))  # every attempt freed, the invalid one too
    # the run went on: the second batch sampled and trained, all four attempts valid
    assert second["status"] == "trained" and second["valid_attempts"] == [4] and second["invalid_attempts"] == [0]
    summary = json.loads((out / "run.json").read_text())
    assert summary["error"] is None and summary["stopped"] is None and summary["invalid_attempts"] == 1
    assert len(state.training.adam) == 2


def test_a_failed_sampling_call_makes_only_that_attempt_invalid(tinker_stand_in, tmp_path):
    def script(index, attempt):
        if index in (1, 3) and batch_of(attempt) == 0:
            def api_error():
                raise RuntimeError("simulated Tinker API error on one sampling call")
            return [loop.turn("Look.", loop.call("bash", command="ls /workspace")), api_error, *NOTHING]
        return oracle(attempt) if index == 0 else [loop.turn("Look.", loop.call("bash", command="ls /workspace")), *NOTHING]

    state = tinker_stand_in(script)
    out = tmp_path / "run"
    first, second = _train(_run(out, group_size=4, batches=2))
    # two of four valid is exactly the floor (half the group): the batch trains
    assert first["status"] == "trained" and first["valid_attempts"] == [2] and first["rewards"] == [[1.0, 0.0]]
    group = first["groups"][0]
    assert [x["index"] for x in group["invalid_attempts"]] == [1, 3]
    for x in group["invalid_attempts"]:
        assert x["reason"] == "sampling: RuntimeError: simulated Tinker API error on one sampling call"
        assert report_of(out, x["attempt_id"])["status"] == "invalid" and x["turns"] == 1
    # the other attempts were not cut short: the oracle took all its turns and scored
    assert [a["turns"] for a in group["attempts"]] == [4, 2] and len(state.training.sent[0][1]) == 2
    assert second["status"] == "trained" and second["valid_attempts"] == [4]
    assert not list(out.glob("batch_*/*/area"))


def test_an_attempt_that_cannot_be_started_is_invalid_and_nothing_is_sampled_for_it(tinker_stand_in, tmp_path, monkeypatch):
    from elt_rlvr.sandbox import LocalSandbox
    real, doomed = LocalSandbox.start, []

    def start(self, area, task=None):  # every start asked by one thread of the first batch fails: the attempt's
        me = threading.get_ident()     # first try and its one retry
        if "batch_000000" in str(area.run_dir) and (not doomed or (me == doomed[0] and len(doomed) < 2)):
            doomed.append(me)
            raise DestinationDown("simulated: the container could not be started")
        return real(self, area, task)

    monkeypatch.setattr(LocalSandbox, "start", start)
    state = tinker_stand_in(lambda index, attempt: NOTHING)
    out = tmp_path / "run"
    first, second = _train(_run(out, group_size=4, batches=2))
    assert len(doomed) == 2  # tried, then retried once
    assert first["status"] == "trained" and first["valid_attempts"] == [3] and first["invalid_attempts"] == [1]
    (invalid,) = first["groups"][0]["invalid_attempts"]
    assert invalid["reason"] == "setup: simulated: the container could not be started"
    assert (invalid["turns"], invalid["sampled_tokens"], invalid["dollars_at_list_price"]) == (0, 0, 0)
    assert state.sampler.batches.count("batch_000000") == 3  # one sampling call each for the three that started
    assert second["status"] == "trained" and second["valid_attempts"] == [4]
    assert not list(out.glob("batch_*/*/area"))


def test_an_attempt_that_breaks_its_own_files_keeps_its_reward(tinker_stand_in, tmp_path):
    """The attempt scores 1, then makes one of its model files unreadable. The rebuild check cannot copy the project:
    that is the attempt's own doing, so it is not invalid, and the reward for the state it reached stands."""
    def script(index, attempt):
        if index == 0:
            return oracle(attempt, "chmod 000 /workspace/elt/project/models/wall_system_market.sql && echo ok")
        return NOTHING

    state = tinker_stand_in(script)
    out = tmp_path / "run"
    try:
        first, second = _train(_run(out, group_size=2, batches=2))
    finally:
        for path in out.rglob("wall_system_market.sql"):
            path.chmod(0o644)
    assert first["status"] == "trained" and first["rewards"] == [[1.0, 0.0]] and first["invalid_attempts"] == [0]
    report = first["groups"][0]["attempts"][0]["report"]
    assert (report["status"], report["reward"], report["stop_reason"]) == ("graded", 1.0, "submit")
    assert report["rebuild"]["status"] == "project_error" and "PermissionError" in report["rebuild"]["detail"]
    assert "same" not in report["rebuild"]
    assert second["status"] == "trained" and len(state.training.adam) == 2  # and the run went on
    assert not list(out.glob("batch_*/*/area"))


# ---- too few valid attempts: the batch is skipped; three in a row stop the run

def test_a_batch_with_too_few_valid_attempts_is_skipped_and_three_in_a_row_stop_the_run(tinker_stand_in, tmp_path):
    bad = {0, 2, 3, 4}  # in these batches three of the four sampling calls fail

    def script(index, attempt):
        if batch_of(attempt) in bad and index != 0:
            def api_error():
                raise RuntimeError("simulated outage")
            return [api_error]
        return oracle(attempt) if index == 0 else NOTHING

    state = tinker_stand_in(script)
    out = tmp_path / "run"
    records = _train(_run(out, group_size=4, batches=8))  # ends without an exception

    assert [r["status"] for r in records] == ["skipped", "trained", "skipped", "skipped", "skipped"]
    assert [r["valid_attempts"] for r in records] == [[1], [4], [1], [1], [1]]
    # a skipped batch trains nothing, keeps what its valid attempt scored, and says why
    assert len(state.training.sent) == 1 and len(state.training.adam) == 1
    skipped = records[0]
    assert skipped["rewards"] == [[1.0]] and skipped["training_signal"] is False and skipped["sampler_path_after"] is None
    assert any("SKIPPED, nothing trained: only 1 of 4 attempts were valid; at least 2 are needed" in n for n in skipped["notes"])
    assert skipped["groups"][0]["attempts"][0]["report"]["reward"] == 1.0
    assert "SKIPPED BATCH: only 1 of 4 attempts were valid" in (out / "cookbook" / "logs.log").read_text()
    # one skipped batch did not stop the run (batch 1 trained); three in a row did, before batch 5 sampled anything
    assert sorted(set(state.sampler.batches)) == [f"batch_{i:06d}" for i in range(5)]
    assert not (out / "batch_000005").exists()
    summary = json.loads((out / "run.json").read_text())
    assert summary["error"] is None and summary["batches_skipped"] == 4 and summary["invalid_attempts"] == 12
    assert summary["stopped"].startswith("before batch 5: the last 3 batches were skipped for too few valid attempts")
    # the weights of the one trained batch are saved, and say where a resume starts
    assert summary["last_saved_sampler_path"] == "tinker://stand-in/sampler/000002" and summary["last_saved_batch"] == 2
    assert summary["final_sampler_path"] is None
    assert not list(out.glob("batch_*/*/area"))


def test_the_spending_guard_still_ends_the_run_and_is_not_taken_for_a_skipped_batch(tinker_stand_in, tmp_path):
    """KeepValid leaves group-level errors alone, so a group that would cost too much to train still stops the run."""
    state = tinker_stand_in(["oracle", "nothing"])
    out = tmp_path / "run"
    with pytest.raises(train.TrainingBudgetExceeded):
        _train(_run(out, group_size=2, batches=3, max_training_dollars=0.001))
    assert state.training.sent == [] and sorted(set(state.sampler.batches)) == ["batch_000000"]


# ---- the spending cap of the whole run, and resuming

def test_the_run_cap_stops_cleanly_before_a_batch_and_the_run_resumes_from_its_saved_weights(tinker_stand_in, tmp_path):
    state = tinker_stand_in(["oracle", "nothing"])
    (one,) = _train(_run(tmp_path / "probe", group_size=2, batches=1))
    cost = one["cost_at_list_price"]  # sampling plus training of one such batch, at list price
    assert cost > 0 and cost == pytest.approx(one["groups"][0]["sampling"]["dollars_at_list_price"]
                                              + one["groups"][0]["training"]["dollars_at_list_price"])

    state = tinker_stand_in(["oracle", "nothing"])
    out = tmp_path / "run"
    cap = 2.5 * cost  # room for two batches, not for a third
    records = _train(_run(out, group_size=2, batches=5, max_run_dollars=cap))  # ends without an exception
    assert [r["status"] for r in records] == ["trained", "trained"] and len(state.training.adam) == 2
    assert sorted(set(state.sampler.batches)) == ["batch_000000", "batch_000001"]  # batch 2 sampled nothing
    summary = json.loads((out / "run.json").read_text())
    assert summary["error"] is None and summary["stopped"].startswith("before batch 2: the run has cost $")
    assert "would pass the cap" in summary["stopped"] and "max_run_dollars" in summary["stopped"]
    assert summary["spent"]["dollars_at_list_price"] <= cap and summary["spent"]["batches"] == 2
    assert summary["spent"]["dollars_at_list_price"] == pytest.approx(sum(r["cost_at_list_price"] for r in records))
    assert summary["last_saved_state_path"] == "tinker://stand-in/state/000002" and summary["final_state_path"] is None
    before = [json.loads((out / f"batch_{i:06d}" / "batch.json").read_text()) for i in (0, 1)]

    # a second start into the same folder is refused unless it is a resume
    with pytest.raises(SystemExit, match="already holds a training run"):
        _train(_run(out, group_size=2, batches=5, max_run_dollars=cap))
    # resumed with the same cap: it stops again at once, before sampling anything
    state = tinker_stand_in(["oracle", "nothing"])
    again = _train(_run(out, group_size=2, batches=5, max_run_dollars=cap), resume=True)
    assert [r["batch"] for r in again] == [0, 1] and state.sampler.calls == 0 and state.training.adam == []
    assert json.loads((out / "run.json").read_text())["stopped"].startswith("before batch 2: the run has cost $")

    # resumed with a higher cap, for three batches in all: batch 2 is sampled from the weights saved after batch 1
    state = tinker_stand_in(["oracle", "nothing"])
    records = _train(_run(out, group_size=2, batches=3, max_run_dollars=10 * cost), resume=True)
    assert state.resumed_from == ["tinker://stand-in/state/000002"] and state.asked is None  # no new adapter
    assert state.sampler.weights == "tinker://stand-in/state/000002"
    assert set(state.sampler.batches) == {"batch_000002"} and state.sampler.calls == 5  # batches 0 and 1 not sampled again
    assert [r["status"] for r in records] == ["trained"] * 3 and len(state.training.adam) == 1
    assert [json.loads((out / f"batch_{i:06d}" / "batch.json").read_text()) for i in (0, 1)] == before  # untouched
    third = records[2]
    assert third["sampler_path_before"] == "tinker://stand-in/sampler/000002"
    assert third["sampler_path_after"] == "tinker://stand-in/sampler/000003" and third["rewards"] == [[1.0, 0.0]]
    summary = json.loads((out / "run.json").read_text())
    assert summary["stopped"] is None and summary["resumed_at_batch"] == 2 and summary["set_aside_by_resume"] == []
    assert summary["final_sampler_path"] == "tinker://stand-in/sampler/final" and summary["spent"]["batches"] == 3


class Killed(BaseException):
    """Stands for the process being stopped from outside in the middle of a batch."""


def test_a_run_killed_in_its_third_batch_resumes_that_batch_from_the_weights_saved_after_the_second(tinker_stand_in, tmp_path):
    def script(index, attempt):
        if batch_of(attempt) == 2 and index == 1 and not state.resumed_from:
            def killed():
                raise Killed()
            return [killed]
        return oracle(attempt) if index == 0 else NOTHING

    state = tinker_stand_in(script)
    out = tmp_path / "run"
    with pytest.raises(Killed):
        _train(_run(out, group_size=2, batches=4))
    assert len(state.training.adam) == 2 and not list(out.glob("batch_*/*/area"))  # the half-done batch was freed
    summary = json.loads((out / "run.json").read_text())
    assert "Killed" in summary["error"] and summary["last_saved_state_path"] == "tinker://stand-in/state/000002"
    interrupted = sorted(p.name for p in (out / "batch_000002").iterdir())

    state.sampler.batches.clear()
    records = _train(_run(out, group_size=2, batches=4), resume=True)
    assert state.resumed_from == ["tinker://stand-in/state/000002"]
    # the resumed sampler stands for the saved state, and it served every call of batches 2 and 3 and no other
    assert state.sampler.weights == "tinker://stand-in/state/000002"
    assert sorted(set(state.sampler.batches)) == ["batch_000002", "batch_000003"]
    assert [r["status"] for r in records] == ["trained"] * 4 and len(state.training.adam) == 2
    assert records[2]["sampler_path_before"] == "tinker://stand-in/sampler/000002"
    assert records[2]["rewards"] == [[1.0, 0.0]] and len(records[2]["attempt_reports"]) == 2
    # what the killed start left of batch 2 was set aside, not mixed into the batch's record
    summary = json.loads((out / "run.json").read_text())
    assert summary["set_aside_by_resume"] == ["not_resumed/batch_000002_0"] and summary["resumed_at_batch"] == 2
    assert sorted(p.name for p in (out / "not_resumed" / "batch_000002_0").iterdir()) == interrupted
    assert summary["final_sampler_path"] == "tinker://stand-in/sampler/final"
