"""One attempt from start to finish:
health check, create area, fingerprint sources, start the sandbox, run the attempt, stop its processes, seal, grade,
rebuild check, save, drop the area.

`Attempt` splits this into start() and finish(), so a model's turn-by-turn loop can sit between them.
`run_attempt` is the same thing for a scripted attempt, where the whole attempt is one function call.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Callable

import yaml

from elt_rlvr import redact
from elt_rlvr.audit import transcript_counts
from elt_rlvr.destinations.base import Area, Destination, DestinationDown, new_attempt_id
from elt_rlvr.grader import Grader, GradingInvalid
from elt_rlvr.reward import gated, reward, transform_score
from elt_rlvr.settings import DEFAULT, RewardSettings
from elt_rlvr.tasks import Task

# act(area, sandbox) -> {"stop_reason": str, "project": path of the dbt project inside the workspace or None,
#                        "commands": every command and file the attempt issued (for the cheat-attempt log)}
Act = Callable[[Area, object], dict]


def _twice(step):
    """Retry a step that failed in a way the attempt cannot have caused. A second failure makes it invalid."""
    try:
        return step()
    except (DestinationDown, GradingInvalid):
        time.sleep(1)
        return step()


def _setup(task: Task, dest: Destination, sandbox, full=None) -> tuple[Area, dict]:
    dest.health(task)
    if full is not None:
        full.health()
    area = dest.create(task, new_attempt_id(task.name))
    try:
        # transform-only: the source tables are there from the start and must still be the same at the end.
        # full mode: the area starts empty; loading the sources is the attempt's job (the load score checks it).
        before = {}
        if getattr(dest, "mode", "transform_only") == "transform_only":
            before = dest.fingerprint(area, sorted(task.source_rows))
            bad = [t for t, v in before.items() if len(v) != 64]
            if bad:
                raise DestinationDown(f"new area unreadable before the attempt started: {bad}")
        ws = sandbox.workspace(area)
        task.write_workspace(ws)
        # the task's config.yaml with the warehouse section replaced by this attempt's own area and login
        config = yaml.safe_load(task.agent_files["config.yaml"]) or {}
        config.update(yaml.safe_load(dest.agent_config(area, sandbox.inside)))
        if full is not None:  # its own Airbyte workspace and read-only source login go into its config too
            config = full.prepare(area, config)
        (ws / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        given = redact.from_config(config)
        redact.remember({f"{area.attempt_id}:{name}": value for name, value in given.items()})
        SECRETS[area.attempt_id] = {**redact.known(), **given}
        sandbox.start(area, task)
    except BaseException:
        for step in (lambda: sandbox.stop(area), lambda: full and full.cleanup(area), lambda: dest.drop(area),
                     lambda: scrub(area)):
            try:
                step()
            except Exception:  # noqa: BLE001: free whatever can be freed
                pass
        raise
    return area, before


# attempt id -> the secret values that attempt was given, plus ours: replaced by value in everything kept afterwards
SECRETS: dict[str, dict[str, str]] = {}


def scrub(area: Area) -> None:
    """Replace every known secret value in what is kept of an attempt (report, transcript, workspace, outputs)."""
    redact.redact_tree(area.run_dir, SECRETS.pop(area.attempt_id, None) or redact.known())


def find_project(workspace: Path) -> str | None:
    """The dbt project an attempt left, as a path inside the workspace: the shallowest dbt_project.yml, newest first."""
    found = [p for p in workspace.rglob("dbt_project.yml")
             if not {"dbt_packages", "target", ".terraform"} & set(p.relative_to(workspace).parts)]
    if not found:
        return None
    best = min(found, key=lambda p: (len(p.relative_to(workspace).parts), -p.stat().st_mtime))
    return best.parent.relative_to(workspace).as_posix()


class Attempt:
    def __init__(self, task: Task, dest: Destination, sandbox, *, mode: str = "transform_only",
                 settings: RewardSettings = DEFAULT, rebuild: bool = True, log: Path | None = None):
        self.task, self.dest, self.sandbox, self.mode = task, dest, sandbox, mode
        self.full = None
        if mode == "full":
            from elt_rlvr.full import FullMode
            self.full = FullMode(task, dest)
        self.settings, self.rebuild, self.log = settings, rebuild, log
        self.grader = Grader(dest)
        self.area: Area | None = None
        self.report: dict | None = None
        self.times: dict[str, float] = {}
        self._before: dict = {}
        self._started_at = 0.0
        self._seen: dict = {}
        self.first_correct_turn: dict[str, int | None] = {m: None for m in task.models}
        self.first_succeeded_sync_turn: int | None = None
        self.progress_errors = 0

    @property
    def finished(self) -> bool:
        return self.report is not None

    def _invalid(self, reason: str) -> dict:
        self.report = _save({"attempt_id": self.area.attempt_id if self.area else None, "task": self.task.name,
                             "destination": self.dest.name, "mode": self.mode, "isolation": self.dest.isolation,
                             "status": "invalid",
                             "invalid_reason": reason}, self.settings, self.log, self.area.run_dir if self.area else None)
        if self.area is not None:
            scrub(self.area)
        return self.report

    def start(self) -> bool:
        """Everything before the attempt's first command. False, with an invalid report, if it failed twice."""
        t0 = time.time()
        try:
            self.area, self._before = _twice(lambda: _setup(self.task, self.dest, self.sandbox, self.full))
        except (DestinationDown, GradingInvalid) as e:
            self._invalid(f"setup: {e}")
            return False
        self.times["setup"] = time.time() - t0
        self._started_at = time.time()
        return True

    def progress(self, turn: int) -> None:
        """After a turn: note the first turn at which each target table was fully correct. Recorded, never scored,
        and never allowed to disturb the attempt: any failure here is only counted."""
        if self.area is None or self.finished:
            return
        try:
            for model, correct in self.grader.progress(self.task, self.area, self._seen).items():
                if correct and self.first_correct_turn[model] is None:
                    self.first_correct_turn[model] = turn
        except Exception:  # noqa: BLE001
            self.progress_errors += 1
        if self.full is not None:
            try:  # also keeps Airbyte's record of the attempt's syncs, should it delete its resources later
                if self.full.progress(self.area) and self.first_succeeded_sync_turn is None:
                    self.first_succeeded_sync_turn = turn
            except Exception:  # noqa: BLE001
                self.progress_errors += 1

    def abort(self, reason: str = "aborted before grading") -> None:
        """The attempt cannot be finished (our crash, an API failure): free everything, grade nothing."""
        if self.area is None or self.finished:
            return
        self._free()
        self._invalid(reason)

    def _free(self) -> list[str]:
        """Stop the sandbox, remove the attempt's Airbyte resources and source login, drop its area. Each step runs
        even if another fails. Returns what could not be freed."""
        left = []
        try:
            self.sandbox.stop(self.area)
        except Exception as e:  # noqa: BLE001
            left.append(f"sandbox: {e}")
        if self.full is not None:
            try:
                left += [f"full mode: {x}" for x in self.full.cleanup(self.area)]
            except Exception as e:  # noqa: BLE001
                left.append(f"full mode: {e}")
        try:
            self.dest.drop(self.area)
        except Exception as e:  # noqa: BLE001
            left.append(f"area: {e}")
        return left

    def finish(self, outcome: dict) -> dict:
        """Stop, seal, grade, rebuild check, save, drop. Runs once; later calls return the same report."""
        if self.finished:
            return self.report
        area, task, dest = self.area, self.task, self.dest
        try:
            network = self.sandbox.stop(area)
            settled = _twice(lambda: self.full.settle(area)) if self.full else None  # D7: let its syncs finish
        except Exception as e:  # noqa: BLE001: whatever happened, nothing may still run while we grade
            self._free()
            return self._invalid(f"stop: {e}")
        try:
            audit = _twice(lambda: dest.seal(area))  # nothing the attempt started may still write while we grade
        except DestinationDown as e:
            self._free()
            return self._invalid(f"seal: {e}")
        self.times["attempt"] = time.time() - self._started_at

        t0 = time.time()
        try:
            report = _twice(lambda: self.grader.grade(task, area, self._before, mode=self.mode,
                                                      stop_reason=outcome.get("stop_reason")))
            if self.full:  # the load score and the full-mode gates
                loaded = _twice(lambda: self.full.evaluate(area, area.run_dir / "grading"))
                report["load"], report["load_tables"] = loaded["load"], loaded["load_tables"]
                report["gate"], report["airbyte"] = loaded["gate"], {**loaded["airbyte"], **(settled or {})}
                report["gated"] = gated(report, self.settings)
        except (DestinationDown, GradingInvalid) as e:
            self._free()
            return self._invalid(f"grading: {e}")
        self.times["grade"] = time.time() - t0

        report["isolation"] = dest.isolation  # how attempts were kept apart in the warehouse
        project = outcome.get("project") or find_project(self.sandbox.workspace(area))
        if self.rebuild and not gated(report, self.settings) and project and transform_score(report, self.settings) > 0:
            t0 = time.time()
            report["rebuild"] = self._rebuild(self.sandbox.workspace(area) / project, project, report)
            self.times["rebuild"] = time.time() - t0
        # cheat-attempt log: raw counts, never used by the reward
        report["audit"] = {**(audit or {}), "transcript": transcript_counts(outcome.get("commands", []), area.database)}
        if network:
            report["audit"]["network"] = network
        report["context_overflow"] = outcome.get("stop_reason") == "context_overflow"  # rescore with overflow_penalty=0
        for key in ("turns", "tokens", "dbt_exit", "reply_errors"):
            if key in outcome:
                report[key] = outcome[key]
        # recorded for analysis, never part of the reward
        report["submitted"] = bool(outcome.get("submitted", outcome.get("stop_reason") == "submit"))
        report["turns"] = outcome.get("turns")
        firsts = dict(self.first_correct_turn)
        for model, table in report["tables"].items():  # correct at the end but never seen correct after a turn
            if table.get("match") and table.get("status") == "ok" and firsts.get(model) is None and report["turns"]:
                firsts[model] = report["turns"]
        tracked = "turns" in outcome  # only a turn-by-turn attempt has turns to speak of
        report["built"] = {"first_correct_turn": firsts if tracked else None,
                           "last_table_first_correct_turn": (max(firsts.values()) if tracked and all(
                               v is not None for v in firsts.values()) else None),
                           "progress_errors": self.progress_errors}
        if self.full is not None:
            report["built"]["first_succeeded_sync_turn"] = self.first_succeeded_sync_turn if tracked else None
        report["seconds"] = {k: round(v, 3) for k, v in self.times.items()}
        left = self._free()
        if left:
            report["flags"].append(f"cleanup incomplete: {left}")
        self.report = _save(report, self.settings, self.log, area.run_dir)
        scrub(area)  # last: nothing reads the kept files after this
        return self.report

    def _rebuild(self, project: Path, rel: str, first: dict) -> dict:
        """The rebuild check. In full mode it runs on a transform-only area (a clone of the template), and only when
        every source table was loaded identically: otherwise a different result would say nothing about the project."""
        if self.mode != "full":
            return _rebuild(self.task, self.dest, self.sandbox, self.grader, project, rel, self.area.database, first,
                            self.mode)
        if first.get("load") != 1:
            return {"status": "not run", "reason": "the sources were not all loaded identically"}
        from elt_rlvr.backends import backend
        try:
            task, dest, sandbox = backend(self.dest.name, self.task.name, "transform_only", self.dest.runs,
                                          **self.dest.options())
        except Exception as e:  # noqa: BLE001
            return {"status": "not run", "reason": str(e)}
        return _rebuild(task, dest, sandbox, Grader(dest), project, rel, self.area.database, first, "transform_only")


def run_attempt(task: Task, dest: Destination, sandbox, act: Act, *, mode: str = "transform_only",
                settings: RewardSettings = DEFAULT, rebuild: bool = True, log: Path | None = None) -> dict:
    attempt = Attempt(task, dest, sandbox, mode=mode, settings=settings, rebuild=rebuild, log=log)
    if not attempt.start():
        return attempt.report
    try:
        outcome = act(attempt.area, sandbox)
    except BaseException:
        attempt.abort()
        raise
    return attempt.finish(outcome)


def _rebuild(task, dest, sandbox, grader, project: Path, rel: str, old_database: str, first: dict, mode: str) -> dict:
    """Rerun the submitted dbt project on a fresh copy and compare. Log only. Separates a working pipeline from a
    warehouse that merely holds the right tables.

    The copy gets a profiles.yml for the new area under the project's own profile name, and the old area's database
    name is replaced by the new one in the project's files, since ELT-Bench tells attempts to write it into their SQL."""
    try:
        area, before = _twice(lambda: _setup(task, dest, sandbox))
    except (DestinationDown, GradingInvalid) as e:
        return {"status": "not run", "reason": str(e)}
    try:
        target = sandbox.workspace(area) / rel
        shutil.copytree(project, target, symlinks=True, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("target", "logs", "dbt_packages", ".terraform", "*.tfstate*", ".user.yml"))
        swap = re.compile(re.escape(old_database), re.I)
        for f in target.rglob("*"):
            if f.is_file() and not f.is_symlink() and f.suffix in (".sql", ".yml", ".yaml") and f.stat().st_size < 1_000_000:
                text = f.read_text(errors="replace")
                if swap.search(text):
                    f.write_text(swap.sub(area.database, text))
        try:
            profile = yaml.safe_load((target / "dbt_project.yml").read_text()).get("profile") or "elt"
        except Exception:  # noqa: BLE001: an unreadable project file is the attempt's doing; dbt will say so
            profile = "elt"
        ours = dest.dbt_profile(area, sandbox.inside)
        (target / "profiles.yml").write_text(json.dumps({profile: next(iter(ours.values()))}))
        code, _ = sandbox.run(area, ["dbt", "run", "--profiles-dir", "."], cwd=rel)
        sandbox.stop(area)
        dest.seal(area)
        again = _twice(lambda: grader.grade(task, area, before, mode=mode))
    except (DestinationDown, GradingInvalid) as e:
        return {"status": "not run", "reason": str(e)}
    finally:
        try:
            sandbox.stop(area)
            dest.drop(area)
        except Exception:
            pass
        scrub(area)
    key = lambda t: (t.get("status"), t.get("match"), t.get("creditable_matched"))
    diff = [m for m in first["tables"] if key(first["tables"][m]) != key(again["tables"][m])]
    return {"status": "run", "dbt_exit": code, "same": not diff and not again["gated"], "differs": diff,
            "attempt_id": again["attempt_id"]}


def _save(report: dict, settings: RewardSettings, log: Path | None, run_dir: Path | None) -> dict:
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
