"""One attempt from start to finish:
health check, create area, fingerprint sources, run the attempt, stop its processes, grade, rebuild check, save,
drop the area. The same skeleton will run model attempts; only `act` changes.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Callable

from elt_rlvr.audit import transcript_counts
from elt_rlvr.destinations.base import Area, Destination, DestinationDown, new_attempt_id
from elt_rlvr.grader import Grader, GradingInvalid
from elt_rlvr.reward import reward, transform_score
from elt_rlvr.settings import DEFAULT, RewardSettings
from elt_rlvr.tasks import Task

# act(area, sandbox) -> {"stop_reason": str, "project": path of the dbt project inside the workspace, or None}
Act = Callable[[Area, object], dict]


def _twice(step):
    """Retry a step that failed in a way the attempt cannot have caused. A second failure makes it invalid."""
    try:
        return step()
    except (DestinationDown, GradingInvalid):
        time.sleep(1)
        return step()


def _setup(task: Task, dest: Destination, sandbox) -> tuple[Area, dict]:
    dest.health(task)
    area = dest.create(task, new_attempt_id(task.name))
    before = dest.fingerprint(area, sorted(task.source_rows))
    bad = [t for t, v in before.items() if len(v) != 64]
    if bad:
        dest.drop(area)
        raise DestinationDown(f"new area unreadable before the attempt started: {bad}")
    ws = sandbox.workspace(area)
    task.write_workspace(ws)
    (ws / "config.yaml").write_bytes(dest.agent_config(area, sandbox.inside))
    return area, before


def run_attempt(task: Task, dest: Destination, sandbox, act: Act, *, mode: str = "transform_only",
                settings: RewardSettings = DEFAULT, rebuild: bool = True, log: Path | None = None) -> dict:
    grader, times = Grader(dest), {}
    t0 = time.time()
    try:
        area, before = _twice(lambda: _setup(task, dest, sandbox))
    except (DestinationDown, GradingInvalid) as e:
        return _finish({"attempt_id": None, "task": task.name, "destination": dest.name, "mode": mode,
                        "status": "invalid", "invalid_reason": f"setup: {e}"}, settings, log, None)
    times["setup"] = time.time() - t0

    t0 = time.time()
    try:
        outcome = act(area, sandbox)
    finally:
        sandbox.stop(area)
    try:
        audit = _twice(lambda: dest.seal(area))  # nothing the attempt started may still write while we grade
    except DestinationDown as e:
        dest.drop(area)
        return _finish({"attempt_id": area.attempt_id, "task": task.name, "destination": dest.name, "mode": mode,
                        "status": "invalid", "invalid_reason": f"seal: {e}"}, settings, log, area.run_dir)
    times["attempt"] = time.time() - t0

    t0 = time.time()
    try:
        report = _twice(lambda: grader.grade(task, area, before, mode=mode, stop_reason=outcome.get("stop_reason")))
    except (DestinationDown, GradingInvalid) as e:
        report = {"attempt_id": area.attempt_id, "task": task.name, "destination": dest.name, "mode": mode,
                  "status": "invalid", "invalid_reason": f"grading: {e}"}
    times["grade"] = time.time() - t0

    if rebuild and report["status"] == "graded" and not report["gated"] and outcome.get("project") \
            and transform_score(report, settings) > 0:
        t0 = time.time()
        report["rebuild"] = _rebuild(task, dest, sandbox, grader, sandbox.workspace(area) / outcome["project"],
                                     outcome["project"], report, mode)
        times["rebuild"] = time.time() - t0
    report["audit"] = {**(audit or {}),  # cheat-attempt log: raw counts, never used by the reward
                       "transcript": transcript_counts(outcome.get("commands", []), area.database)}
    report["context_overflow"] = outcome.get("stop_reason") == "context_overflow"  # rescore with overflow_penalty=0
    report["seconds"] = {k: round(v, 3) for k, v in times.items()}
    dest.drop(area)
    return _finish(report, settings, log, area.run_dir)


def _rebuild(task, dest, sandbox, grader, project: Path, rel: str, first: dict, mode: str) -> dict:
    """Rerun the submitted dbt project on a fresh copy and compare. Log only. Separates a working pipeline from a
    warehouse that merely holds the right tables."""
    try:
        area, before = _twice(lambda: _setup(task, dest, sandbox))
    except (DestinationDown, GradingInvalid) as e:
        return {"status": "not run", "reason": str(e)}
    try:
        shutil.copytree(project, sandbox.workspace(area) / rel, symlinks=True,
                        ignore=shutil.ignore_patterns("target", "logs", "dbt_packages"))
        (sandbox.workspace(area) / rel / "profiles.yml").write_text(
            json.dumps(dest.dbt_profile(area, sandbox.inside)))
        code, out = sandbox.run(area, ["dbt", "run", "--profiles-dir", "."], cwd=rel)
        sandbox.stop(area)
        dest.seal(area)
        again = _twice(lambda: grader.grade(task, area, before, mode=mode))
    except (DestinationDown, GradingInvalid) as e:
        return {"status": "not run", "reason": str(e)}
    finally:
        dest.drop(area)
    key = lambda t: (t.get("status"), t.get("match"), t.get("creditable_matched"))
    diff = [m for m in first["tables"] if key(first["tables"][m]) != key(again["tables"][m])]
    return {"status": "run", "dbt_exit": code, "same": not diff and not again["gated"], "differs": diff,
            "attempt_id": again["attempt_id"]}


def _finish(report: dict, settings: RewardSettings, log: Path | None, run_dir: Path | None) -> dict:
    report["settings"] = settings.as_dict()
    report["reward"] = reward(report, settings)
    report["transform"] = transform_score(report, settings) if report["status"] == "graded" else None
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    if log is not None:
        line = {k: report.get(k) for k in ("attempt_id", "task", "mode", "status", "reward", "transform", "gated",
                                           "flags", "stop_reason")}
        line["rebuild_same"] = (report.get("rebuild") or {}).get("same")
        with open(log, "a") as f:
            f.write(json.dumps(line) + "\n")
    return report
