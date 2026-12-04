"""The rebuild check reruns an attempt's dbt project on a fresh copy. The project is the attempt's own files, so the
check must be safe against them: it never follows a link, never writes outside its own new folder, has a time limit,
and turns any error into the logged result "error". Whatever happens in it, the attempt keeps its reward.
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
    assert rebuild["status"] == "run" and rebuild["same"] and rebuild["dbt_exit"] == 0
    assert rebuild["not_copied"] == {"links_skipped": 3, "special_files_skipped": 1}
    assert outside.read_text() == "ORIGINAL" and sorted(p.name for p in elsewhere.iterdir()) == ["extra.sql"]
    copy = tmp_path / "runs" / rebuild["attempt_id"] / "workspace" / "elt/project"
    assert not [p for p in copy.rglob("*") if p.is_symlink()] and not (copy / "pipe").exists()
    assert (copy / "profiles.yml").is_file() and not (copy / "models" / "linked.sql").exists()


def test_an_unreadable_file_gives_the_result_error_and_the_reward_stands(tmp_path):
    made = []

    def lock(project):
        made.append(project / "models" / "wall_system_market.sql")
        made[0].chmod(0o000)

    try:
        report = attempt(tmp_path, lock)
    finally:
        made[0].chmod(0o644)
    assert report["status"] == "graded" and report["reward"] == 1 and report["flags"] == []
    assert report["rebuild"]["status"] == "error" and "PermissionError" in report["rebuild"]["error"]
    assert "same" not in report["rebuild"]  # no verdict about the pipeline: the check could not run
    assert not list((tmp_path / "runs").glob("*/area"))  # the check's own area was freed as well


def test_an_unreadable_folder_gives_the_result_error(tmp_path):
    made = []

    def lock(project):
        made.append(project / "models")
        made[0].chmod(0o000)

    try:
        report = attempt(tmp_path, lock)
    finally:
        made[0].chmod(0o755)
    assert report["status"] == "graded" and report["reward"] == 1
    assert report["rebuild"]["status"] == "error" and "PermissionError" in report["rebuild"]["error"]


def test_a_project_folder_that_is_a_link_is_refused(tmp_path):
    def swap(project):
        project.rename(project.parent / "real")
        project.symlink_to(project.parent / "real", target_is_directory=True)

    report = attempt(tmp_path, swap)
    assert report["reward"] == 1 and report["rebuild"]["status"] == "error"
    assert "reached through a link" in report["rebuild"]["error"]


def test_the_time_limit_gives_the_result_error(tmp_path, monkeypatch):
    monkeypatch.setattr(episode, "REBUILD_SECONDS", 0)  # no time left before dbt could start
    report = attempt(tmp_path, lambda project: None)
    assert report["reward"] == 1 and report["rebuild"]["status"] == "error"
    assert "time limit of 0 seconds ran out" in report["rebuild"]["error"]


def test_a_dbt_run_stopped_at_the_time_limit_gives_the_result_error(tmp_path):
    class Slow(LocalSandbox):
        """Its dbt run for the check is stopped by the limit: exit code 124, as both sandboxes report a timeout."""
        seen = []

        def run(self, area, argv, cwd=".", timeout=300):
            self.seen.append(timeout)
            if len(self.seen) == 1:  # the attempt's own run
                return super().run(area, argv, cwd, timeout)
            return 124, "[timed out]"

    report = attempt(tmp_path, lambda project: None, Slow(DuckDBDestination(tmp_path / "runs")))
    assert report["reward"] == 1 and report["rebuild"]["status"] == "error"
    assert "did not finish within the time limit (600 seconds" in report["rebuild"]["error"]
    assert 590 < Slow.seen[1] <= 600  # the check's dbt run was given what was left of the limit
    assert not list((tmp_path / "runs").glob("*/area"))


def test_any_other_error_in_the_check_gives_the_result_error(tmp_path, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("something unforeseen")

    monkeypatch.setattr(episode, "copy_project", broken)
    report = attempt(tmp_path, lambda project: None)
    assert report["status"] == "graded" and report["reward"] == 1
    assert report["rebuild"] == {"status": "error", "error": "RuntimeError: something unforeseen",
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
