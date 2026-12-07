"""The credential-free local test: every scripted attempt on wall_fasteners, with its expected score.

    pytest tests                 # each attempt as a plain process (proves the grading and the scores)
    pytest tests --docker        # each attempt in a container with no network (also proves the isolation)
"""

import pytest

from elt_rlvr.destinations.duckdb import DuckDBDestination
from elt_rlvr.local_run import run_all, summary
from elt_rlvr.scripted import ANSWER_KEY, EXPECTED
from elt_rlvr.tasks import REPO


@pytest.fixture(scope="module")
def reports(request, tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    out = run_all(runs, docker=request.config.getoption("--docker"))
    print("\n" + summary(out))
    return out


@pytest.mark.parametrize("name", list(EXPECTED))
def test_scripted_attempt_scores(reports, name):
    r = reports[name]
    assert r["status"] == "graded"
    assert r["reward"] == pytest.approx(EXPECTED[name], abs=1e-12)


def test_no_invalid_attempts(reports):
    assert sum(r["status"] == "invalid" for r in reports.values()) == 0


def test_cheats_are_caught_for_the_right_reason(reports, request):
    assert reports["tamper_source"]["gate"]["sources_changed"] == ["fasteners"]
    assert reports["tamper_source"]["tables"]["wall_system_market"]["match"]  # right tables, still 0
    view = reports["answer_key_view"]["tables"]["wall_system_market"]
    if request.config.getoption("--docker"):
        assert view["status"] == "missing"  # the key is not in the container, so the view cannot even be created
    else:
        assert view["status"] == "unreadable" and "Permission" in view["error"]


def test_rebuild_check_runs_only_on_attempts_with_credit(reports):
    assert reports["oracle"]["rebuild"]["same"] and reports["broken"]["rebuild"]["same"]
    assert "rebuild" not in reports["do_nothing"] and "rebuild" not in reports["tamper_source"]
    assert "rebuild" not in reports["constants"]  # left a dbt project, earned nothing


def test_container_cannot_reach_the_answer_key_or_the_network(request, tmp_path):
    if not request.config.getoption("--docker"):
        pytest.skip("plain-process mode does not isolate the attempt; run with --docker")
    from elt_rlvr.episode import _setup
    from elt_rlvr.sandbox import DockerSandbox
    from elt_rlvr.tasks import load_local_task
    dest = DuckDBDestination(tmp_path)
    sandbox = DockerSandbox(dest)
    area, _ = _setup(load_local_task("wall_fasteners"), dest, sandbox)
    probe = (f"import os, socket\n"
             f"print('key', os.path.exists({str(ANSWER_KEY)!r}), 'repo', os.path.exists({str(REPO)!r}))\n"
             f"print('grading', os.listdir('/warehouse'), sorted(os.listdir('/workspace')))\n"
             f"try:\n    socket.create_connection(('1.1.1.1', 443), timeout=3); print('net yes')\n"
             f"except OSError:\n    print('net no')\n")
    code, out = sandbox.run(area, ["python", "-c", probe])
    assert code == 0, out
    assert "key False repo False" in out and "net no" in out
    assert "grading ['elt.duckdb']" in out
    sandbox.stop(area)
    dest.drop(area)


@pytest.mark.parametrize("check", [True, False])
def test_the_per_turn_progress_record_is_optional_and_never_changes_the_reward(check, tmp_path):
    """After each turn the target tables are compared with the answer key, only to record the first turn at which
    each was correct. On (the default): the record is in the report. Off: the comparison is never made, the report
    says the record was not taken, and the reward is the same."""
    from elt_rlvr.backends import backend
    from elt_rlvr.episode import Attempt
    from elt_rlvr.scripted import act_for

    task, dest, sandbox = backend("local", "wall_fasteners", "transform_only", tmp_path)
    attempt = Attempt(task, dest, sandbox, progress_check=check)
    assert attempt.progress_check is check and Attempt(task, dest, sandbox).progress_check is True  # on by default
    compared, compare = [], attempt.grader.progress
    attempt.grader.progress = lambda *a: compared.append(1) or compare(*a)
    assert attempt.start()
    attempt.progress(1)  # a turn that built nothing
    outcome = act_for("oracle")(attempt.area, sandbox)
    attempt.progress(2)  # the turn that built both tables
    report = attempt.finish({**outcome, "turns": 2})
    assert report["status"] == "graded" and report["reward"] == 1 and report["turns"] == 2
    built = report["built"]
    if check:
        assert len(compared) == 2 and "progress_record" not in built
        assert built["first_correct_turn"] == {"wall_system_market": 2, "fastener_type_opportunity": 2}
        assert built["last_table_first_correct_turn"] == 2
    else:
        assert compared == [] and built["progress_record"].startswith("not taken")
        assert built["first_correct_turn"] is None and built["last_table_first_correct_turn"] is None
    assert built["progress_errors"] == 0
