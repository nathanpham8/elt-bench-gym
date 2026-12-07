"""The plain-words result printed at the end of a rollout. Credential-free: the reports here are written by hand in
the shape the grader saves."""

import copy
import importlib.util

import pytest

from elt_rlvr.reward import reward
from elt_rlvr.settings import DEFAULT
from elt_rlvr.summary import summary
from elt_rlvr.tasks import REPO

NO_GATE = {"external_sources_changed": [], "airbyte_foreign_changes": [], "unlisted_airbyte_sources": [],
           "faked_airbyte_evidence": [], "loaded_without_airbyte": []}


def _load(content="identical", present=True, columns=True, job="succeeded", **more):
    credited = content == "identical" and columns and job == "succeeded"
    return {"content": content, "present": present, "airbyte_columns": columns, "airbyte_job": job,
            "credited": credited, "bypassed": False, "faked": False, "records_missing": False, **more}


def _table(match=True, rows=(4, 4), creditable=7, matched=7):
    return {"status": "ok", "match": match, "rows_got": rows[0], "rows_expected": rows[1], "creditable": creditable,
            "creditable_matched": matched}


def _report(**fields):
    base = {"attempt_id": "some_task_0a1b2c3d", "task": "some_task", "status": "graded", "mode": "full",
            "gated": False, "gate": dict(NO_GATE), "stop_reason": "submit", "submitted": True, "turns": 72,
            "context_overflow": False, "flags": [], "settings": DEFAULT.as_dict(),
            "load_tables": {t: _load() for t in ("employee", "location", "position")}, "load": 1.0,
            "tables": {"positions": _table(), "locations": _table()}}
    base.update(fields)
    if base["status"] == "graded":
        from elt_rlvr.reward import transform_score
        base["transform"] = transform_score(base)
        base["reward"] = reward(base)
    return base


def test_a_full_pass_says_reward_parts_and_ending():
    text = summary(_report())
    assert text.splitlines()[0] == "RESULT: reward 1  (some_task_0a1b2c3d, full mode)"
    assert "load       1  3 of 3 source tables loaded identically by Airbyte" in text
    assert "transform  1  2 of 2 target tables match the answer key" in text
    assert "ended      the model submitted at turn 72" in text
    assert "0.3 x load 1 + 0.7 x transform 1 = 1" in text
    assert "taken off" not in text and "gate" not in text


def test_nothing_loaded_and_out_of_context_gives_the_reason_for_each_zero():
    """The shape of a real attempt that scored -0.1: three syncs succeeded, no table in the task's schema."""
    missing = _load(content="missing_in_run", present=False, columns=False)
    report = _report(load_tables={t: missing for t in ("employee", "location", "position")}, load=0.0,
                     tables={"positions": {"status": "missing"}, "locations": {"status": "missing"}},
                     stop_reason="context_overflow", context_overflow=True, submitted=False, turns=71)
    assert report["reward"] == pytest.approx(-0.1)
    text = summary(report)
    assert text.splitlines()[0].startswith("RESULT: reward -0.1 ")
    assert "load       0  0 of 3 source tables" in text
    assert "employee, location, position: not in the task's schema, although its Airbyte sync succeeded" in text
    assert "transform  0  0 of 2 target tables" in text and "positions, locations: not built" in text
    assert "ran out of context without submitting at turn 71: 0.1 is taken off the reward" in text
    assert "0.3 x load 0 + 0.7 x transform 0 - 0.1 = -0.1" in text


def test_each_load_and_table_reason_is_named():
    report = _report(
        load_tables={"a": _load(), "b": _load(content="different"), "c": _load(present=False, columns=False, job=None),
                     "d": _load(present=False, columns=False, job="attempted"), "e": _load(job="attempted"),
                     "f": _load(columns=False, job=None, bypassed=True)},
        load=1 / 6,
        tables={"t1": _table(), "t2": _table(match=False, rows=(5, 4)), "t3": _table(match=False, matched=3),
                "t4": {"status": "quoted", "quoted_names": ["t4"]}, "t5": {"status": "unreadable", "error": "boom"}})
    text = summary(report)
    assert "1 of 6 source tables" in text
    assert "b: its content is not identical to the source (the content check says: different)" in text
    assert "c: not in the task's schema: no Airbyte sync ran for it" in text
    assert "d: not in the task's schema: its Airbyte sync ran and did not succeed" in text
    assert "e: identical, but no sync of the attempt succeeded for it" in text
    assert "f: there, but without Airbyte's columns" in text
    assert "1 of 5 target tables" in text
    assert "t2: 5 rows, expected 4" in text
    assert "t3: right row count, 3 of 7 creditable columns match (partial credit 0.214)" in text
    assert "t4: a name was quoted in lower case" in text and "t5: could not be read (boom)" in text


def test_a_gate_is_named_and_no_sum_is_shown():
    report = _report(gated=True, gate={**NO_GATE, "loaded_without_airbyte": ["employee"]})
    assert report["reward"] == 0
    text = summary(report)
    assert text.splitlines()[0].startswith("RESULT: reward 0 ")
    assert "gate       fired, so the whole attempt scores 0: a source table was loaded without Airbyte" in text
    assert " x load " not in text


def test_transform_only_at_the_turn_cap():
    report = _report(mode="transform_only", load=None, load_tables=None, stop_reason="max_turns", submitted=False,
                     turns=40, tables={"positions": {"status": "missing"}, "locations": _table()})
    text = summary(report)
    assert "load  " not in text
    assert "transform  0.5  1 of 2 target tables" in text and "positions: not built" in text
    assert "reached the turn cap without submitting at turn 40" in text
    assert "transform 0.5 (transform-only mode grades no load) = 0.5" in text


def test_an_invalid_attempt_says_so_and_names_no_reward():
    text = summary({"attempt_id": "x_0a1b2c3d", "mode": "full", "status": "invalid", "invalid_reason": "warehouse down"})
    assert text.startswith("RESULT: no reward. The attempt is INVALID") and "warehouse down" in text


def test_the_summary_changes_nothing_in_the_report():
    for report in (_report(), _report(gated=True, gate={**NO_GATE, "unlisted_airbyte_sources": ["x"]}),
                   _report(stop_reason="context_overflow", context_overflow=True)):
        before = copy.deepcopy(report)
        summary(report)
        assert report == before and reward(report) == before["reward"]


def test_the_rollout_script_ends_with_the_summary():
    pytest.importorskip("tinker_cookbook")  # the script imports the sampling loop
    spec = importlib.util.spec_from_file_location("run_rollout_for_test", REPO / "scripts/run_rollout.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    report = _report(stop_reason="context_overflow", context_overflow=True, turns=2)
    before = copy.deepcopy(report)
    usage = {"turns": 2, "prompt_tokens": 30, "cached_prompt_tokens": 10, "sampled_tokens": 5,
             "dollars_at_list_price": 0.0, "per_turn": [{"prompt": 10, "cached": 0, "sampled": 2},
                                                        {"prompt": 20, "cached": 10, "sampled": 3, "tool_output": 7}]}
    lines = "\n".join(script.closing_lines(report, usage, "some_task", run_dir=REPO / "runs/some_task_0a1b2c3d")).splitlines()
    assert lines[-1].endswith("runs/some_task_0a1b2c3d/report.json")
    assert "\n".join(lines[-6:-1]) == summary(report)
    assert any(line.startswith("turn  context") for line in lines)  # everything printed before is still printed
    assert report == before
