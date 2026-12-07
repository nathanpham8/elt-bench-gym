"""One attempt from start to finish:
health check, create area, fingerprint sources, start the sandbox, run the attempt, stop its processes, seal, grade,
rebuild check, save, drop the area.

`Attempt` splits this into start() and finish(), so a model's turn-by-turn loop can sit between them.
`run_attempt` is the same thing for a scripted attempt, where the whole attempt is one function call.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import re
import stat
import time
import traceback
from pathlib import Path
from typing import Callable

import yaml

from elt_rlvr import redact
from elt_rlvr.audit import transcript_counts
from elt_rlvr.destinations.base import Area, Destination, DestinationDown, new_attempt_id
from elt_rlvr.grader import Grader, GradingInvalid
from elt_rlvr.reward import both_rules, gated, reward, transform_score
from elt_rlvr.settings import DEFAULT, RewardSettings
from elt_rlvr.tasks import Task

logger = logging.getLogger(__name__)

# The rebuild check's limits. Its dbt run gets what is left of the time limit, which is the limit of one command of
# an attempt: a project that an attempt could run in one command also fits here.
REBUILD_SECONDS = 600
REBUILD_MAX_BYTES = 200 * 1024 * 1024  # a dbt project is kilobytes; more than this is not copied
REBUILD_SKIP_FOLDERS = ("target", "logs", "dbt_packages", ".terraform")
REBUILD_SKIP_FILES = ("*.tfstate*", ".user.yml")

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
        if dest.mode == "transform_only":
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
    best = min(found, key=lambda p: (len(p.relative_to(workspace).parts), -p.lstat().st_mtime))
    return best.parent.relative_to(workspace).as_posix()


class Attempt:
    def __init__(self, task: Task, dest: Destination, sandbox, *, mode: str = "transform_only",
                 settings: RewardSettings = DEFAULT, rebuild: bool = True, log: Path | None = None,
                 keep_loaded: bool = False, progress_check: bool = True):
        self.task, self.dest, self.sandbox, self.mode = task, dest, sandbox, mode
        # After every turn the target tables are compared with the answer key, to record the first turn at which
        # each was correct. Recorded only, never scored. On Snowflake it opens a connection per turn (seconds);
        # off, the comparison is skipped and the report says the record was not taken.
        self.progress_check = progress_check
        # full mode: an attempt that loaded every source table identically and tripped no gate leaves its database
        # behind under another name (dest.keep), to build a transform-only template from. Never changes the reward.
        self.keep_loaded = keep_loaded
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
        except Exception as e:  # noqa: BLE001: nothing of the attempt exists yet, so whatever failed here is ours
            self._invalid(f"setup: {e}" if isinstance(e, (DestinationDown, GradingInvalid)) else
                          f"setup: {type(e).__name__}: {e}")
            return False
        self.times["setup"] = time.time() - t0
        self._started_at = time.time()
        return True

    def progress(self, turn: int) -> None:
        """After a turn: note the first turn at which each target table was fully correct. Recorded, never scored,
        and never allowed to disturb the attempt: any failure here is only counted."""
        if self.area is None or self.finished:
            return
        if self.progress_check:
            try:
                for model, correct in self.grader.progress(self.task, self.area, self._seen).items():
                    if correct and self.first_correct_turn[model] is None:
                        self.first_correct_turn[model] = turn
            except Exception:  # noqa: BLE001
                self.progress_errors += 1
        if self.full is not None:  # not part of the switch: the load score reads what this remembers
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

    def _keeps(self, report: dict) -> bool:
        """Whether this graded attempt's database is kept: asked for, full mode, every source table loaded
        identically by Airbyte (load score 1) and no gate fired."""
        return bool(self.keep_loaded and self.full is not None and report.get("load") == 1 and not report.get("gated"))

    def _free(self, keep: dict | None = None) -> list[str]:
        """Stop the sandbox, remove the attempt's Airbyte resources and source login, drop its area. Each step runs
        even if another fails. Returns what could not be freed. With `keep` (a report to write the name into) the
        area is kept under another name instead of dropped; if that fails it is dropped and the report says why."""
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
        if keep is not None:
            try:
                keep["kept_database"] = self.dest.keep(self.area)
                return left
            except Exception as e:  # noqa: BLE001: keeping is extra; the area must still be freed
                keep["kept_database"] = None
                keep["flags"].append(f"the loaded database could not be kept: {type(e).__name__}: {e}")
        try:
            self.dest.drop(self.area)
        except Exception as e:  # noqa: BLE001
            left.append(f"area: {e}")
        return left

    def finish(self, outcome: dict) -> dict:
        """Stop, seal, grade, rebuild check, save, drop. Runs once; later calls return the same report.

        Never raises. Until the grade exists, a failure makes the attempt invalid: those steps are ours, and what an
        attempt can cause in them is already turned into a score by the grader and the destination (a missing or
        unreadable table scores 0). Once the grade exists nothing can take it away: every later step (the rebuild
        check, the logs, cleanup) touches files the attempt wrote, so an error there is recorded and the reward for
        the state reached stands."""
        if self.finished:
            return self.report
        try:
            return self._finish(outcome)
        except Exception as e:  # noqa: BLE001: a failure our own steps did not expect
            # the traceback goes into the message, not exc_info: only the message is redacted (train.redact_logging)
            logger.error("attempt %s: unexpected error while ending it\n%s", self.area.attempt_id if self.area else None,
                         traceback.format_exc())
            if self.finished:
                return self.report
            self._free()
            return self._invalid(f"grading: unexpected {type(e).__name__}: {e}")

    def _finish(self, outcome: dict) -> dict:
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
        if outcome.get("error"):  # a turn ended in an error (env.py): graded as it stood, and said so
            report["flags"].append(f"ended by an error in a turn: {outcome['error']}")
        if self.rebuild and not gated(report, self.settings) and transform_score(report, self.settings) > 0:
            t0 = time.time()
            checked = self._rebuild_check(outcome, report)
            if checked is not None:
                report["rebuild"] = checked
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
        # only a turn-by-turn attempt has turns to speak of, and only if the tables were looked at after each turn
        tracked = "turns" in outcome and self.progress_check
        report["built"] = {"first_correct_turn": firsts if tracked else None,
                           "last_table_first_correct_turn": (max(firsts.values()) if tracked and all(
                               v is not None for v in firsts.values()) else None),
                           "progress_errors": self.progress_errors}
        if not self.progress_check:
            report["built"]["progress_record"] = "not taken (the per-turn check was off)"
        if self.full is not None:
            report["built"]["first_succeeded_sync_turn"] = (self.first_succeeded_sync_turn if "turns" in outcome
                                                            else None)
        report["seconds"] = {k: round(v, 3) for k, v in self.times.items()}
        left = self._free(keep=report if self._keeps(report) else None)
        if left:
            report["flags"].append(f"cleanup incomplete: {left}")
        self.report = _save(report, self.settings, self.log, area.run_dir)
        try:
            scrub(area)  # last: nothing reads the kept files after this
        except Exception as e:  # noqa: BLE001: the run folder is redacted again when its batch is recorded (train.finish)
            logger.error("attempt %s: its kept files could not be redacted here: %s: %s", area.attempt_id, type(e).__name__, e)
        return self.report

    def _rebuild_check(self, outcome: dict, first: dict) -> dict | None:
        """The rebuild check of a graded attempt, as a result that is only logged: None if the attempt left no dbt
        project, else one of the four outcomes (REBUILD_OUTCOMES) or "not run" (skipped on purpose). Never raises:
        the project is the attempt's own files, and nothing in them may change or lose its reward."""
        try:
            workspace = self.sandbox.workspace(self.area)
            project = outcome.get("project") or find_project(workspace)
            if not project:
                return None
            return self._rebuild(workspace, project, first, outcome.get("commands") or [])
        except Exception as e:  # noqa: BLE001
            return _ours(e)

    def _rebuild(self, workspace: Path, rel: str, first: dict, commands: list[str]) -> dict:
        """In full mode the check runs on a transform-only area (a clone of the template), and only when every source
        table was loaded identically: otherwise a different result would say nothing about the project."""
        try:  # the attempt's own login values: where its commands used them, the rerun needs the new area's
            old = next(iter(self.dest.dbt_profile(self.area, self.sandbox.inside).values()))["outputs"]["dev"]
        except Exception:  # noqa: BLE001
            old = None
        if self.mode != "full":
            return _rebuild(self.task, self.dest, self.sandbox, self.grader, workspace, rel, self.area.database, first,
                            self.mode, commands=commands, old=old)
        if first.get("load") != 1:
            return {"status": "not run", "reason": "the sources were not all loaded identically"}
        from elt_rlvr.backends import backend
        task, dest, sandbox = backend(self.dest.name, self.task.name, "transform_only", self.dest.runs,
                                      **self.dest.options())
        if not dest.has_template(task):
            # the rerun needs the task's source tables already loaded: without a template there is nothing to run on
            return {"status": "not run", "reason": "no transform-only template for this task "
                                                   "(scripts/setup/make_snowflake_template.py makes one)"}
        return _rebuild(task, dest, sandbox, Grader(dest), workspace, rel, self.area.database, first, "transform_only",
                        commands=commands, old=old)


def run_attempt(task: Task, dest: Destination, sandbox, act: Act, *, mode: str = "transform_only",
                settings: RewardSettings = DEFAULT, rebuild: bool = True, log: Path | None = None,
                keep_loaded: bool = False) -> dict:
    attempt = Attempt(task, dest, sandbox, mode=mode, settings=settings, rebuild=rebuild, log=log,
                      keep_loaded=keep_loaded)
    if not attempt.start():
        return attempt.report
    try:
        outcome = act(attempt.area, sandbox)
    except BaseException:
        attempt.abort()
        raise
    return attempt.finish(outcome)


# The rebuild check's four outcomes. "not run" (full mode, sources not all loaded) is a skip, not an outcome.
SAME = "same"  # the project ran again on a fresh copy and every table grades as it did
DIFFERS = "differs"  # dbt ran through, and a table grades differently: the tables were not (only) made by this project
PROJECT_ERROR = "project_error"  # the project cannot be copied, or dbt fails on the fresh copy and the result differs
OUR_FAILURE = "failed_on_our_side"  # the check itself failed: it says nothing about the project
REBUILD_OUTCOMES = (SAME, OUR_FAILURE, PROJECT_ERROR, DIFFERS)


class RebuildRefused(Exception):
    """The attempt's project cannot be copied safely or in full. Outcome: project_error."""


class OutOfTime(Exception):
    """The check's own time limit ran out. Outcome: failed_on_our_side (a slow rerun says nothing about the project)."""


def _ours(e: Exception, **more) -> dict:
    return {"status": OUR_FAILURE, "detail": f"{type(e).__name__}: {e}"[:500], **more}


def _unreadable(e: OSError):
    raise RebuildRefused(f"a file or folder of the project cannot be read: {type(e).__name__}: {e.strerror or e}")


_VALUE = r"""(?:"[^"]*"|'[^']*'|[^\s;&|)]*)"""
_EXPORT = re.compile(rf"""(?:^|[\s;&|(])export\s+((?:[A-Za-z_][A-Za-z0-9_]*={_VALUE}[ \t]*)+)""")
_BEFORE_DBT = re.compile(rf"""(?:^|[\s;&|(])((?:[A-Za-z_][A-Za-z0-9_]*={_VALUE}[ \t]+)+)dbt\b""")
_ASSIGNMENT = re.compile(rf"""([A-Za-z_][A-Za-z0-9_]*)=({_VALUE})""")
_REFERENCE = re.compile(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?")
_ENV_VAR = re.compile(r"""env_var\(\s*['"]([A-Za-z_][A-Za-z0-9_]*)['"]""")


def exported(commands) -> dict[str, str]:
    """The environment variables an attempt set for its dbt runs, read from what it ran and wrote, in order (the
    last value wins): `export NAME=value` and `NAME=value dbt ...`. Each command of an attempt runs in a new shell,
    so a variable exists only where the attempt typed it; a rerun of its project needs the same ones. A value may
    refer to an earlier one ($NAME); single-quoted values are taken as they are."""
    env: dict[str, str] = {}
    for command in commands:
        found = sorted([*_EXPORT.finditer(command), *_BEFORE_DBT.finditer(command)], key=lambda m: m.start())
        for match in found:
            for name, value in _ASSIGNMENT.findall(match.group(1)):
                quote = value[:1] if value[:1] in "\"'" and value[-1:] == value[:1] and len(value) > 1 else ""
                value = value[1:-1] if quote else value
                if quote != "'":
                    value = _REFERENCE.sub(lambda r: env.get(r.group(1), r.group(0)), value)
                env[name] = value
    return env


def env_names(project: Path) -> set[str]:
    """Names the project reads with env_var(), outside profiles.yml (the check writes its own)."""
    names: set[str] = set()
    for f in Path(project).rglob("*"):
        if (f.suffix in (".sql", ".yml", ".yaml") and f.name != "profiles.yml" and not f.is_symlink() and f.is_file()
                and f.stat().st_size < 1_000_000):
            names.update(_ENV_VAR.findall(f.read_text(errors="replace")))
    return names


def has_installed_packages(project: Path) -> bool:
    """Did the attempt install dbt packages into this project? A packages file that lists something, and a
    dbt_packages folder that holds something. The folder is not copied (packages are often links); the check
    installs them again with `dbt deps`, in the same image and behind the same network rules."""
    project, listed = Path(project), False
    for name in ("packages.yml", "dependencies.yml"):
        f = project / name
        try:
            if not f.is_symlink() and f.is_file() and f.stat().st_size < 1_000_000:
                listed = listed or bool((yaml.safe_load(f.read_text(errors="replace")) or {}).get("packages"))
        except Exception:  # noqa: BLE001: an unreadable or broken packages file is the attempt's; dbt will say so
            pass
    folder = project / "dbt_packages"
    try:
        return listed and not folder.is_symlink() and folder.is_dir() and any(os.scandir(folder))
    except OSError:
        return False


def _swaps(old: dict | None, new: dict, old_database: str, new_database: str) -> list[tuple[str, str]]:
    """(old value, new value) for everything that names the attempt's own area or login: longest first, so a role
    named after the database is replaced as a whole."""
    pairs = {old_database: new_database} if old_database and old_database != new_database else {}
    for key, value in (old or {}).items():
        if isinstance(value, str) and len(value) >= 4 and isinstance(new.get(key), str) and new[key] != value:
            pairs[value] = new[key]
    return sorted(pairs.items(), key=lambda pair: -len(pair[0]))


def _translate(value: str, pairs: list[tuple[str, str]]) -> str:
    for old, new in pairs:
        value = re.sub(re.escape(old), lambda _m, new=new: new, value, flags=re.I)
    return value


def _tail(text: str, hide: list[str]) -> str:
    """The end of dbt's output for the report, without the rerun's own login values."""
    for value in hide:
        text = text.replace(value, "<redacted>")
    return " ".join(text.split())[-400:]


def copy_project(workspace: Path, rel: str, into: Path, max_bytes: int = REBUILD_MAX_BYTES) -> dict:
    """Copy the dbt project at `workspace`/`rel` (an attempt's files) to `into`/`rel` (the rebuild check's own, new
    workspace) without ever following a link.

    Only regular files and real folders are copied. A link is never opened, read or re-created: if the project
    folder or a folder on the way to it is a link the copy is refused; a link inside the project is counted and left
    out, and so are pipes, sockets and devices. The copy must land inside `into`, and every file is created new, so
    nothing that exists is written through. A file or folder that cannot be read, or a project above `max_bytes`,
    refuses the copy (RebuildRefused): a rebuild of half a project would say nothing. An error while writing our
    own copy is not a refusal: it is ours."""
    workspace, inside = Path(workspace), Path(into).resolve()
    project, target = workspace / rel, Path(into) / rel
    place = target.resolve()
    if place != inside and inside not in place.parents:
        raise RebuildRefused("the project path leaves the workspace")
    folder = workspace
    for part in Path(rel).parts:
        folder = folder / part
        if part == ".." or folder.is_symlink():
            raise RebuildRefused(f"the project folder is reached through a link or '..': {part}")
    if not stat.S_ISDIR(os.lstat(project).st_mode):
        raise RebuildRefused("the project path is not a folder")
    counts = {"files": 0, "bytes": 0, "links_skipped": 0, "special_files_skipped": 0}
    for folder, folders, files in os.walk(project, followlinks=False, onerror=_unreadable):
        here = Path(folder)
        out = target / here.relative_to(project)
        out.mkdir(parents=True, exist_ok=True)
        kept = []
        for name in folders:
            if name in REBUILD_SKIP_FOLDERS:
                continue
            if (here / name).is_symlink():
                counts["links_skipped"] += 1
                continue
            kept.append(name)
        folders[:] = kept
        for name in files:
            if any(fnmatch.fnmatch(name, pattern) for pattern in REBUILD_SKIP_FILES):
                continue
            try:
                mode = os.lstat(here / name).st_mode
            except OSError as e:
                _unreadable(e)
            if stat.S_ISLNK(mode):
                counts["links_skipped"] += 1
                continue
            if not stat.S_ISREG(mode):
                counts["special_files_skipped"] += 1
                continue
            try:
                source = os.open(here / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except OSError as e:  # the attempt's file: unreadable, or swapped for a link since the lstat
                _unreadable(e)
            try:
                if not stat.S_ISREG(os.fstat(source).st_mode):
                    counts["special_files_skipped"] += 1
                    continue
                copy = os.open(out / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
                try:
                    while chunk := os.read(source, 1 << 20):
                        counts["bytes"] += len(chunk)
                        if counts["bytes"] > max_bytes:
                            raise RebuildRefused(f"the project is larger than {max_bytes} bytes")
                        os.write(copy, chunk)
                finally:
                    os.close(copy)
            finally:
                os.close(source)
            counts["files"] += 1
    return counts


def _write_new(path: Path, text: str) -> None:
    """Write a file of ours in the rebuild folder: whatever was at that name is removed first, never written through."""
    if path.is_symlink() or path.exists():
        path.unlink()
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644), "w") as f:
        f.write(text)


def _rebuild(task, dest, sandbox, grader, attempt_workspace: Path, rel: str, old_database: str, first: dict, mode: str,
             seconds: float | None = None, commands=(), old: dict | None = None) -> dict:
    """Rerun the submitted dbt project on a fresh copy and compare. Log only. Tells a warehouse whose tables the
    saved project builds from one holding tables the project does not build (made by hand, or built from files
    changed afterwards). Answers typed into a model as literals rebuild the same and are not noticed. The result's
    `status` is one of four outcomes:

    - same: every table grades as it did for the attempt (whatever dbt's exit code);
    - differs: dbt ran through (exit 0) and a table grades differently;
    - project_error: the project cannot be copied safely or in full, or dbt fails on the fresh copy and the result
      differs;
    - failed_on_our_side: the check could not be carried out (new area, our own files, `dbt deps`, the time limit,
      grading, anything unforeseen). It says nothing about the project.

    The copy (copy_project) lives in a new area's own workspace and holds regular files only. To run there as it
    ran for the attempt, the project gets: a profiles.yml for the new area under its own profile name; the new
    area's names in place of the old one's in its files (ELT-Bench tells attempts to write the database name into
    their SQL); the environment variables the attempt set in its own commands and the project reads with env_var(),
    again with the new area's names and login (`commands`, `old`: the attempt's commands and its own profile
    values); and its dbt packages, installed again with `dbt deps` if the attempt had installed any. The dbt runs
    are given what is left of `seconds`. This check never raises."""
    started, seconds = time.time(), REBUILD_SECONDS if seconds is None else seconds
    try:
        area, before = _twice(lambda: _setup(task, dest, sandbox))
    except Exception as e:  # noqa: BLE001
        return _ours(e)
    more: dict = {"attempt_id": area.attempt_id}

    def left() -> float:
        remaining = seconds - (time.time() - started)
        if remaining < 1:
            raise OutOfTime(f"the time limit of {seconds:.0f} seconds ran out before dbt could start")
        return remaining

    def dbt(*argv: str) -> tuple[int, str]:
        limit, ran = left(), time.time()
        code, out = sandbox.run(area, ["dbt", *argv, "--profiles-dir", "."], cwd=rel, timeout=limit,
                                **({"env": env} if env else {}))
        if code == 124 or time.time() - ran >= limit:
            raise OutOfTime(f"dbt {argv[0]} did not finish within the time limit ({seconds:.0f} seconds for the check)")
        return code, out

    try:
        workspace = sandbox.workspace(area)
        target = workspace / rel
        copied = copy_project(attempt_workspace, rel, workspace)
        if copied["links_skipped"] or copied["special_files_skipped"]:
            more["not_copied"] = {k: copied[k] for k in ("links_skipped", "special_files_skipped")}
        ours = dest.dbt_profile(area, sandbox.inside)
        new = next(iter(ours.values()))["outputs"]["dev"]
        pairs = _swaps(old, new, old_database, area.database)
        swap = re.compile(re.escape(old_database), re.I)
        for f in target.rglob("*"):
            if f.is_file() and not f.is_symlink() and f.suffix in (".sql", ".yml", ".yaml") and f.stat().st_size < 1_000_000:
                text = f.read_text(errors="replace")
                if swap.search(text):
                    _write_new(f, swap.sub(area.database, text))
        try:
            profile = yaml.safe_load((target / "dbt_project.yml").read_text()).get("profile") or "elt"
        except Exception:  # noqa: BLE001: an unreadable project file is the attempt's doing; dbt will say so
            profile = "elt"
        _write_new(target / "profiles.yml", json.dumps({profile: next(iter(ours.values()))}))
        wanted = env_names(target)
        env = {name: _translate(value, pairs) for name, value in exported(commands).items() if name in wanted}
        if wanted:
            more["env"] = {"given": sorted(env), "not_found_in_the_attempts_commands": sorted(wanted - set(env))}
        hide = [new[k] for k in ("password", "token") if isinstance(new.get(k), str) and len(new[k]) >= 8]
        if has_installed_packages(Path(attempt_workspace) / rel):
            code, out = dbt("deps")
            more["deps_exit"] = code
            if code:  # the attempt had them installed, so not being able to install them here is ours
                return {"status": OUR_FAILURE, "detail": "dbt deps failed in the rerun: " + _tail(out, hide), **more}
        code, out = dbt("run")
        sandbox.stop(area)
        dest.seal(area)
        again = _twice(lambda: grader.grade(task, area, before, mode=mode))
        key = lambda t: (t.get("status"), t.get("match"), t.get("creditable_matched"))
        diff = [m for m in first["tables"] if key(first["tables"][m]) != key(again["tables"][m])]
        same = not diff and not again["gated"]
        result = {"status": SAME if same else DIFFERS if code == 0 else PROJECT_ERROR, "same": same, "dbt_exit": code,
                  "differs": diff, **more}
        if not same and code:
            result["detail"] = "dbt run failed on the fresh copy: " + _tail(out, hide)
        return result
    except RebuildRefused as e:
        return {"status": PROJECT_ERROR, "detail": str(e)[:500], **more}
    except Exception as e:  # noqa: BLE001
        return _ours(e, **more)
    finally:
        for step in (lambda: sandbox.stop(area), lambda: dest.drop(area), lambda: scrub(area)):
            try:
                step()
            except Exception:  # noqa: BLE001: free whatever can be freed
                pass


def _save(report: dict, settings: RewardSettings, log: Path | None, run_dir: Path | None) -> dict:
    report["settings"] = settings.as_dict()
    report["reward"] = reward(report, settings)
    report["reward_by_rule"] = both_rules(report, settings)  # column rule and cell rule, whichever setting is on
    report["transform"] = transform_score(report, settings) if report["status"] == "graded" else None
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    if log is not None:
        line = {k: report.get(k) for k in ("attempt_id", "task", "mode", "status", "invalid_reason", "reward",
                                           "transform", "gated", "flags", "stop_reason")}
        line["rebuild"] = (report.get("rebuild") or {}).get("status")
        line["rebuild_same"] = (report.get("rebuild") or {}).get("same")
        with open(log, "a") as f:
            f.write(json.dumps(line) + "\n")
    return report
