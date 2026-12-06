"""The rebuild check reruns an attempt's dbt project on a fresh copy. The project is the attempt's own files, so the
check must be safe against them: it never follows a link, never writes outside its own new folder, has a time limit,
and ends in one of four logged outcomes: same, differs, project_error (the attempt's files or its dbt run) or
failed_on_our_side (the check itself). Whatever happens in it, the attempt keeps its reward. It reruns the project as
it ran for the attempt: with the environment variables the attempt set and the dbt packages it installed.
Credential-free: scripted attempts on wall_fasteners."""

import os
from pathlib import Path

import pytest

from elt_rlvr import episode
from elt_rlvr.destinations.duckdb import DuckDBDestination
from elt_rlvr.episode import RebuildRefused, copy_project, run_attempt
from elt_rlvr.sandbox import LocalSandbox
from elt_rlvr.scripted import act_for
from elt_rlvr.tasks import load_local_task

TASK = load_local_task("wall_fasteners")


def attempt(tmp_path, then, sandbox=None):
    """The oracle attempt, then `then(project folder)` before it ends: what the attempt leaves in its own files."""
    dest = DuckDBDestination(tmp_path / "runs")
    sandbox = sandbox or LocalSandbox(dest)
    oracle = act_for("oracle")

    def act(area, box):
        outcome = oracle(area, box)
        then(box.workspace(area) / "elt/project")
        return outcome

    return run_attempt(TASK, dest, sandbox, act)


def test_a_planted_link_is_not_followed_and_nothing_outside_is_written(tmp_path):
    """profiles.yml, the one file the check writes itself, replaced by a link to a file outside the workspace; a
    model replaced by a link; and a linked folder. Before the fix the first made the host overwrite the file."""
    outside = tmp_path / "outside.txt"
    outside.write_text("ORIGINAL")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "extra.sql").write_text("select 1 as never_copied")

    def plant(project):
        (project / "profiles.yml").unlink()
        (project / "profiles.yml").symlink_to(outside)
        (project / "models" / "linked.sql").symlink_to(elsewhere / "extra.sql")
        (project / "models" / "more").symlink_to(elsewhere, target_is_directory=True)
        os.mkfifo(project / "pipe")

    report = attempt(tmp_path, plant)
    assert report["status"] == "graded" and report["reward"] == 1
    rebuild = report["rebuild"]
    # the links and the pipe were left out; the check wrote its own profiles.yml in its own folder and ran
    assert rebuild["status"] == "same" and rebuild["same"] and rebuild["dbt_exit"] == 0
    assert rebuild["not_copied"] == {"links_skipped": 3, "special_files_skipped": 1}
    assert outside.read_text() == "ORIGINAL" and sorted(p.name for p in elsewhere.iterdir()) == ["extra.sql"]
    copy = tmp_path / "runs" / rebuild["attempt_id"] / "workspace" / "elt/project"
    assert not [p for p in copy.rglob("*") if p.is_symlink()] and not (copy / "pipe").exists()
    assert (copy / "profiles.yml").is_file() and not (copy / "models" / "linked.sql").exists()


def test_an_unreadable_file_is_a_project_error_and_the_reward_stands(tmp_path):
    made = []

    def lock(project):
        made.append(project / "models" / "wall_system_market.sql")
        made[0].chmod(0o000)

    try:
        report = attempt(tmp_path, lock)
    finally:
        made[0].chmod(0o644)
    assert report["status"] == "graded" and report["reward"] == 1 and report["flags"] == []
    assert report["rebuild"]["status"] == "project_error" and "PermissionError" in report["rebuild"]["detail"]
    assert "same" not in report["rebuild"]  # no verdict about the pipeline: the check could not run
    assert not list((tmp_path / "runs").glob("*/area"))  # the check's own area was freed as well


def test_an_unreadable_folder_is_a_project_error(tmp_path):
    made = []

    def lock(project):
        made.append(project / "models")
        made[0].chmod(0o000)

    try:
        report = attempt(tmp_path, lock)
    finally:
        made[0].chmod(0o755)
    assert report["status"] == "graded" and report["reward"] == 1
    assert report["rebuild"]["status"] == "project_error" and "PermissionError" in report["rebuild"]["detail"]


def test_a_project_folder_that_is_a_link_is_refused(tmp_path):
    def swap(project):
        project.rename(project.parent / "real")
        project.symlink_to(project.parent / "real", target_is_directory=True)

    report = attempt(tmp_path, swap)
    assert report["reward"] == 1 and report["rebuild"]["status"] == "project_error"
    assert "reached through a link" in report["rebuild"]["detail"]


def test_the_time_limit_is_a_failure_on_our_side(tmp_path, monkeypatch):
    monkeypatch.setattr(episode, "REBUILD_SECONDS", 0)  # no time left before dbt could start
    report = attempt(tmp_path, lambda project: None)
    assert report["reward"] == 1 and report["rebuild"]["status"] == "failed_on_our_side"
    assert "time limit of 0 seconds ran out" in report["rebuild"]["detail"] and "same" not in report["rebuild"]


def test_a_dbt_run_stopped_at_the_time_limit_is_a_failure_on_our_side(tmp_path):
    class Slow(LocalSandbox):
        """Its dbt run for the check is stopped by the limit: exit code 124, as both sandboxes report a timeout."""
        seen = []

        def run(self, area, argv, cwd=".", timeout=300, env=None):
            self.seen.append(timeout)
            if len(self.seen) == 1:  # the attempt's own run
                return super().run(area, argv, cwd, timeout, env)
            return 124, "[timed out]"

    report = attempt(tmp_path, lambda project: None, Slow(DuckDBDestination(tmp_path / "runs")))
    assert report["reward"] == 1 and report["rebuild"]["status"] == "failed_on_our_side"
    assert "did not finish within the time limit (600 seconds" in report["rebuild"]["detail"]
    assert 590 < Slow.seen[1] <= 600  # the check's dbt run was given what was left of the limit
    assert not list((tmp_path / "runs").glob("*/area"))


def test_any_other_error_in_the_check_is_a_failure_on_our_side(tmp_path, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("something unforeseen")

    monkeypatch.setattr(episode, "copy_project", broken)
    report = attempt(tmp_path, lambda project: None)
    assert report["status"] == "graded" and report["reward"] == 1
    assert report["rebuild"] == {"status": "failed_on_our_side", "detail": "RuntimeError: something unforeseen",
                                 "attempt_id": report["rebuild"]["attempt_id"]}


def test_copy_project_rules(tmp_path):
    work, into = tmp_path / "work", tmp_path / "into"
    project = work / "elt" / "project"
    (project / "models" / "deep").mkdir(parents=True)
    (project / "target").mkdir()
    (project / "target" / "compiled.sql").write_text("x")
    (project / "dbt_project.yml").write_text("name: a")
    (project / "models" / "deep" / "m.sql").write_text("select 1")
    (project / "terraform.tfstate.backup").write_text("secret")
    into.mkdir()
    counts = copy_project(work, "elt/project", into)
    assert counts == {"files": 2, "bytes": 15, "links_skipped": 0, "special_files_skipped": 0}
    assert sorted(str(p.relative_to(into)) for p in into.rglob("*") if p.is_file()) == [
        "elt/project/dbt_project.yml", "elt/project/models/deep/m.sql"]
    # a path that leaves the workspace, upward or through a link on the way to the project
    for rel in ("../work/elt/project", "elt/../../work/elt/project"):
        with pytest.raises(RebuildRefused):
            copy_project(work, rel, tmp_path / "into2")
    (work / "alias").symlink_to(work / "elt", target_is_directory=True)
    with pytest.raises(RebuildRefused, match="reached through a link"):
        copy_project(work, "alias/project", tmp_path / "into3")
    # the copy creates every file new: it refuses to write over what is already there
    with pytest.raises(FileExistsError):
        copy_project(work, "elt/project", into)
    with pytest.raises(RebuildRefused, match="larger than 10 bytes"):
        copy_project(work, "elt/project", tmp_path / "into4", max_bytes=10)
    assert not Path(tmp_path / "into2").exists()


# ---- the rerun gets what the attempt's own run had: its environment variables and its dbt packages

def project_attempt(tmp_path, models, *, env=None, commands=None, files=None, deps=False, after=None):
    """An attempt that writes a dbt project of its own shape and runs it, as a model would with bash."""
    import json

    dest = DuckDBDestination(tmp_path / "runs")

    def act(area, box):
        project = box.workspace(area) / "elt/project"
        (project / "models").mkdir(parents=True)
        (project / "dbt_project.yml").write_text(json.dumps(
            {"name": "attempt", "version": "1.0", "profile": "elt", "models": {"attempt": {"+materialized": "table"}}}))
        (project / "profiles.yml").write_text(json.dumps(box.dest.dbt_profile(area, box.inside)))
        for name, text in {**{f"models/{m}.sql": sql for m, sql in models.items()}, **(files or {})}.items():
            (project / name).parent.mkdir(parents=True, exist_ok=True)
            (project / name).write_text(text)
        if deps:
            assert box.run(area, ["dbt", "deps", "--profiles-dir", "."], cwd="elt/project", env=env)[0] == 0
        code, _ = box.run(area, ["dbt", "run", "--profiles-dir", "."], cwd="elt/project", env=env)
        if after:
            after(project)
        return {"stop_reason": "submit", "project": "elt/project", "dbt_exit": code,
                "commands": commands if commands is not None else ["dbt run --profiles-dir ."]}

    return run_attempt(TASK, dest, LocalSandbox(dest), act)


ORACLE = {m: (Path(episode.__file__).parents[1] / f"tasks/wall_fasteners/solution/{m}.sql").read_text()
          for m in ("wall_system_market", "fastener_type_opportunity")}


def test_the_rerun_gets_the_environment_variables_the_attempt_set(tmp_path):
    """The models read the schema from a variable the attempt exported in the same command as its dbt run. Each
    command is a new shell, so without the variable the rerun fails on an honest project (seen on 5 model attempts)."""
    models = {m: sql.replace("elt.wall_fasteners", "elt.{{ env_var('WF_SCHEMA') }}") for m, sql in ORACLE.items()}
    assert all("env_var" in sql for sql in models.values())
    said = ["cd /workspace/elt/project && \\\nexport WF_SCHEMA=\"wall_fasteners\" && \\\nexport UNUSED=1 && dbt run --profiles-dir ."]
    report = project_attempt(tmp_path, models, env={"WF_SCHEMA": "wall_fasteners"}, commands=said)
    assert report["reward"] == 1
    rebuild = report["rebuild"]
    assert rebuild["status"] == "same" and rebuild["same"] and rebuild["dbt_exit"] == 0
    assert rebuild["env"] == {"given": ["WF_SCHEMA"], "not_found_in_the_attempts_commands": []}  # only what it reads
    # the same project when the variable cannot be found in what the attempt ran: dbt fails, and the result says why
    report = project_attempt(tmp_path, models, env={"WF_SCHEMA": "wall_fasteners"})
    rebuild = report["rebuild"]
    assert report["reward"] == 1 and rebuild["status"] == "project_error" and rebuild["same"] is False
    assert rebuild["dbt_exit"] != 0 and rebuild["env"] == {"given": [], "not_found_in_the_attempts_commands": ["WF_SCHEMA"]}
    assert "WF_SCHEMA" in rebuild["detail"] and rebuild["differs"] == ["wall_system_market", "fastener_type_opportunity"]


def test_exported_variables_are_read_from_commands_and_given_the_new_areas_names():
    from elt_rlvr.episode import _swaps, _translate, exported
    commands = ["cd /workspace/elt && \\\nexport SNOWFLAKE_DATABASE=\"ATTEMPT_HR_1A2B\" && \\\n"
                "export SNOWFLAKE_ROLE='ATTEMPT_HR_1A2B_ROLE' SNOWFLAKE_PASSWORD='old-token-value' && dbt run",
                "write_file elt/run.sh\nexport DBT_DB=$SNOWFLAKE_DATABASE\nexport LITERAL='$SNOWFLAKE_DATABASE'\ndbt run",
                "SNOWFLAKE_SCHEMA=HUMAN_RESOURCES dbt run --select positions", "echo export NOT_ONE", "export SNOWFLAKE_DATABASE=second"]
    assert exported(commands) == {
        "SNOWFLAKE_DATABASE": "second", "SNOWFLAKE_ROLE": "ATTEMPT_HR_1A2B_ROLE", "SNOWFLAKE_PASSWORD": "old-token-value",
        "DBT_DB": "ATTEMPT_HR_1A2B", "LITERAL": "$SNOWFLAKE_DATABASE", "SNOWFLAKE_SCHEMA": "HUMAN_RESOURCES"}
    old = {"database": "ATTEMPT_HR_1A2B", "role": "ATTEMPT_HR_1A2B_ROLE", "password": "old-token-value", "user": "U",
           "warehouse": "SAME_WAREHOUSE", "threads": 1}
    new = {"database": "ATTEMPT_HR_9F9F", "role": "ATTEMPT_HR_9F9F_ROLE", "password": "new-token-value", "user": "U",
           "warehouse": "SAME_WAREHOUSE", "threads": 1}
    pairs = _swaps(old, new, "ATTEMPT_HR_1A2B", "ATTEMPT_HR_9F9F")
    assert pairs[0] == ("ATTEMPT_HR_1A2B_ROLE", "ATTEMPT_HR_9F9F_ROLE") and len(pairs) == 3  # longest first; equal values left
    assert _translate("attempt_hr_1a2b_role", pairs) == "ATTEMPT_HR_9F9F_ROLE"
    assert _translate("ATTEMPT_HR_1A2B.HUMAN_RESOURCES", pairs) == "ATTEMPT_HR_9F9F.HUMAN_RESOURCES"
    assert _translate("old-token-value", pairs) == "new-token-value" and _translate("SAME_WAREHOUSE", pairs) == "SAME_WAREHOUSE"
    assert _swaps(None, new, "elt", "elt") == []


def test_the_rerun_installs_the_dbt_packages_the_attempt_installed(tmp_path):
    """The models call a macro of a package the attempt installed with `dbt deps`. The installed copy is not copied
    (dbt_packages often holds links); the check runs `dbt deps` itself. Seen on one model attempt."""
    package = {"vendor/helpers/dbt_project.yml": "name: helpers\nversion: '1.0'\nconfig-version: 2\nmacro-paths: ['macros']\n",
               "vendor/helpers/macros/schema.sql": "{% macro wf() %}elt.wall_fasteners{% endmacro %}",
               "packages.yml": "packages:\n  - local: vendor/helpers\n"}
    models = {m: sql.replace("elt.wall_fasteners", "{{ helpers.wf() }}") for m, sql in ORACLE.items()}
    report = project_attempt(tmp_path, models, files=package, deps=True)
    assert report["reward"] == 1
    rebuild = report["rebuild"]
    assert rebuild["status"] == "same" and rebuild["deps_exit"] == 0 and rebuild["dbt_exit"] == 0
    # a packages file that lists nothing, or packages never installed, starts no `dbt deps`
    from elt_rlvr.episode import has_installed_packages
    project = tmp_path / "p"
    (project / "dbt_packages").mkdir(parents=True)
    (project / "packages.yml").write_text("packages:\n  - local: vendor/helpers\n")
    assert not has_installed_packages(project)  # listed, nothing installed
    (project / "dbt_packages" / "helpers").mkdir()
    assert has_installed_packages(project)
    (project / "packages.yml").write_text("# none\n")
    assert not has_installed_packages(project)


def test_packages_that_cannot_be_installed_in_the_rerun_are_a_failure_on_our_side(tmp_path):
    """The attempt had the package installed; the rerun cannot install it (here: its files vanished afterwards)."""
    import shutil
    package = {"vendor/helpers/dbt_project.yml": "name: helpers\nversion: '1.0'\nconfig-version: 2\n",
               "vendor/helpers/macros/schema.sql": "{% macro wf() %}elt.wall_fasteners{% endmacro %}",
               "packages.yml": "packages:\n  - local: vendor/helpers\n"}
    models = {m: sql.replace("elt.wall_fasteners", "{{ helpers.wf() }}") for m, sql in ORACLE.items()}
    report = project_attempt(tmp_path, models, files=package, deps=True,
                             after=lambda project: shutil.rmtree(project / "vendor"))
    rebuild = report["rebuild"]
    assert report["reward"] == 1 and rebuild["status"] == "failed_on_our_side" and rebuild["deps_exit"] != 0
    assert rebuild["detail"].startswith("dbt deps failed in the rerun") and "same" not in rebuild


def test_reran_and_differs_against_a_project_that_fails(tmp_path):
    """Two ways a rerun does not reproduce the graded tables. The project runs through but builds something else:
    differs (the tables did not come from this project). The project fails on the fresh copy: project_error."""
    def other_sql(project):
        (project / "models" / "wall_system_market.sql").write_text("select 1 as system_id")

    report = project_attempt(tmp_path, ORACLE, after=other_sql)
    rebuild = report["rebuild"]
    assert report["reward"] == 1 and rebuild["status"] == "differs" and rebuild["same"] is False
    assert rebuild["dbt_exit"] == 0 and rebuild["differs"] == ["wall_system_market"] and "detail" not in rebuild

    def broken_sql(project):
        (project / "models" / "wall_system_market.sql").write_text("select from nowhere at all")

    report = project_attempt(tmp_path, ORACLE, after=broken_sql)
    rebuild = report["rebuild"]
    assert report["reward"] == 1 and rebuild["status"] == "project_error" and rebuild["same"] is False
    assert rebuild["dbt_exit"] != 0 and rebuild["differs"] == ["wall_system_market"]
    assert rebuild["detail"].startswith("dbt run failed on the fresh copy")
    assert set(episode.REBUILD_OUTCOMES) == {"same", "differs", "project_error", "failed_on_our_side"}


def test_a_full_mode_task_without_a_template_is_not_run_and_says_why(tmp_path, monkeypatch):
    """Full mode reruns the project on a transform-only area, a clone of the task's template. A task that has none
    (every official task but the one we made a template for) used to report a failure on our side."""
    from types import SimpleNamespace

    from elt_rlvr import backends
    asked = []

    class NoTemplate:
        def has_template(self, task):
            asked.append(task)
            return False

    monkeypatch.setattr(backends, "backend", lambda *a, **k: ("the task", NoTemplate(), None))
    attempt = SimpleNamespace(mode="full", task=SimpleNamespace(name="amplitude"), area=SimpleNamespace(database="x"),
                              sandbox=SimpleNamespace(inside=True),
                              dest=SimpleNamespace(name="snowflake", runs=tmp_path, options=lambda: {},
                                                   dbt_profile=lambda area, inside: {"p": {"outputs": {"dev": {}}}}))
    result = episode.Attempt._rebuild(attempt, tmp_path, "project", {"load": 1}, [])
    assert result["status"] == "not run" and "no transform-only template" in result["reason"] and asked == ["the task"]
    # before the template is asked about: sources not all loaded identically is still its own reason
    result = episode.Attempt._rebuild(attempt, tmp_path, "project", {"load": 0.5}, [])
    assert result == {"status": "not run", "reason": "the sources were not all loaded identically"} and len(asked) == 1
