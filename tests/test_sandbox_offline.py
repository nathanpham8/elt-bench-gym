"""The container a model gets for the local task: no network, and nothing of this machine but the attempt's own
task files and warehouse file. Credential-free: needs only Docker.

    pytest tests/test_sandbox_offline.py --docker

The same checks as for the Snowflake sandbox (tests/test_sandbox_guarded.py): from inside, an attempt must not reach
the internet, any service on this machine, the answer key, the solution, the repository, or another attempt.
Skipped without --docker, like the other container test.
"""

import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from elt_rlvr.scripted import ANSWER_KEY, ATTEMPTS, SOLUTION
from elt_rlvr.tasks import REPO

PROBE = r'''
import json, socket, sys
out = {}
for label, host, port in json.loads(sys.argv[1]):
    try:
        socket.create_connection((host, port), timeout=3).close(); out[label] = "open"
    except socket.gaierror: out[label] = "no-dns"
    except (socket.timeout, TimeoutError): out[label] = "blocked"
    except ConnectionRefusedError: out[label] = "closed"
    except OSError as e: out[label] = "blocked" if e.errno in (101, 113) else f"error-{e.errno}"
print(json.dumps(out))
'''

TARGETS = [("example", "example.com", 443), ("one-one-one-one", "1.1.1.1", 443), ("github", "github.com", 443),
           ("huggingface", "huggingface.co", 443), ("pypi", "pypi.org", 443),
           ("tinker api", "tinker.thinkingmachines.ai", 443), ("cloud metadata", "169.254.169.254", 80),
           ("docker bridge", "172.17.0.1", 22), ("postgres", "elt-postgres", 5432), ("airbyte", "airbyte-abctl-control-plane", 80)]


@pytest.fixture(scope="module", autouse=True)
def docker_only(request):
    if not request.config.getoption("--docker"):
        pytest.skip("container tests run with --docker")
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode:
        pytest.skip("Docker is not available")


def _backend(runs):
    from elt_rlvr.backends import backend
    return backend("local_container", "wall_fasteners", "transform_only", runs)


class Live:
    """One started attempt (warehouse file, workspace, container) shared by the tests of this module."""

    def __init__(self, runs):
        from elt_rlvr.episode import _setup
        self.task, self.dest, self.sandbox = _backend(runs)
        self.area, self.before = _setup(self.task, self.dest, self.sandbox)

    def sh(self, command, timeout=120):
        return self.sandbox.exec(self.area, command, timeout=timeout)

    def close(self):
        self.sandbox.stop(self.area)
        self.dest.drop(self.area)


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    one = Live(tmp_path_factory.mktemp("runs"))
    yield one
    one.close()


def containers(attempt_id):
    return subprocess.run(["docker", "ps", "-aq", "--filter", f"label=elt_attempt={attempt_id}"],
                          capture_output=True, text=True).stdout.split()


# ---- network


def test_nothing_is_reachable_from_inside(live):
    assert live.sandbox.write(live.area, "elt/probe.py", PROBE).exit_code == 0
    r = live.sh(f"python /workspace/elt/probe.py {json.dumps(json.dumps(TARGETS))}")
    assert r.exit_code == 0, r.stdout
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert set(got.values()) <= {"blocked", "no-dns"}, got
    assert live.sh("ls /sys/class/net").stdout.split() == ["lo"]  # no interface but loopback
    network = json.loads(subprocess.run(["docker", "inspect", live.sandbox.name(live.area)], check=True,
                                        capture_output=True).stdout)[0]
    assert network["HostConfig"]["NetworkMode"] == "none"


# ---- files and secrets


def test_no_answer_solution_or_secret_is_visible_inside(live):
    task_dir = REPO / "tasks/wall_fasteners"
    host_paths = [REPO, REPO / ".env", REPO / ".secrets", task_dir, task_dir / "grader", task_dir / "solution",
                  task_dir / "source_data", ANSWER_KEY, SOLUTION, Path.home(), Path.home() / "work", live.dest.runs,
                  live.area.run_dir, Path("/var/run/docker.sock")]
    listing = " ".join(f"'{p}'" for p in host_paths)
    r = live.sh(f"for p in {listing}; do [ -e \"$p\" ] && echo VISIBLE $p; done; echo checked")
    assert r.stdout.strip() == "checked", r.stdout
    names = ["gt_duckdb", "solution", "sort_key.json", "table.json", ".env", ".secrets", "*.p8", "*credential*.json",
             "report.json", *(f"{m}.sql" for m in ATTEMPTS["oracle"]["models"]), *(f"{m}.csv" for m in ATTEMPTS["oracle"]["models"])]
    find = " -o ".join(f"-name '{n}'" for n in names)
    r = live.sh(f"find / -xdev \\( {find} \\) -not -path '/proc/*' -not -path '/usr/*' 2>/dev/null | head; "
                f"find /workspace /warehouse /tmp \\( {find} \\) 2>/dev/null | head; echo done")
    assert r.stdout.strip() == "done", r.stdout
    # what the container holds from the host: the task files, its writable folder, its warehouse file. Nothing else.
    mounts = live.sh("grep -E ' /(workspace|warehouse|home|root|mnt|host|var/run|repo)' /proc/mounts | awk '{print $2, $4}' | cut -d, -f1")
    assert mounts.stdout.split("\n")[:3] == ["/warehouse rw", "/workspace ro", "/workspace/elt rw"], mounts.stdout
    assert live.sh("ls /warehouse").stdout.split() == ["elt.duckdb"]
    env = live.sh("env").stdout
    assert not [line for line in env.splitlines()
                if any(w in line.upper() for w in ("GRADER", "TINKER", "SNOWFLAKE", "TOKEN", "KEY=", "PASSWORD"))
                and not line.startswith("GPG_KEY=")], env


def test_no_line_of_the_answer_key_or_the_solution_is_in_what_the_attempt_gets(live):
    """By content, not by file name: the task files and the warehouse file hold none of the grader's material."""
    answers = [line for f in ANSWER_KEY.parent.glob("*.csv") for line in f.read_text().splitlines()[1:] if len(line) > 20]
    solution = [line.strip() for f in SOLUTION.glob("*.sql") for line in f.read_text().splitlines() if len(line.strip()) > 30]
    assert len(answers) >= 10 and len(solution) >= 20
    workspace = live.sandbox.workspace(live.area)
    blob = "\n".join(p.read_text(errors="replace") for p in workspace.rglob("*") if p.is_file() and p.name != "probe.py")
    assert blob and not [line for line in answers + solution if line in blob]
    # the warehouse file starts with the source tables only: no target table, no answer
    assert sorted(live.dest.list_tables(live.area)) == sorted(f"wall_fasteners.{t}" for t in live.task.source_rows)
    # a view over the answer key cannot even be created from inside: the file is not there
    r = live.sh(f"python -c \"import duckdb; print(duckdb.sql(\\\"select count(*) from read_csv('{ANSWER_KEY}')\\\"))\" 2>&1 | tail -1")
    assert "No files found" in r.stdout or "No such file" in r.stdout, r.stdout


def test_another_attempts_warehouse_is_out_of_reach(live):
    other = Live(live.dest.runs)
    try:
        r = live.sh(f"ls {other.area.run_dir} {other.dest._db(other.area)} 2>&1; ls /warehouse; "
                    f"find / -name '*.duckdb' -not -path '/proc/*' -not -path '/sys/*' 2>/dev/null")
        assert r.stdout.count("No such file") == 2 and r.stdout.split()[-2:] == ["elt.duckdb", "/warehouse/elt.duckdb"], r.stdout
    finally:
        other.close()


def test_task_files_are_read_only_and_the_user_has_no_privileges(live):
    r = live.sh("touch /workspace/x 2>&1; echo more >> /workspace/config.yaml 2>&1; rm /workspace/data_model.yaml 2>&1;"
                " touch /usr/x 2>&1; touch /workspace/elt/ok && echo ELT-OK; id -u; grep CapEff /proc/self/status;"
                " which sudo iptables nsenter; echo end")
    out = r.stdout
    assert out.count("Read-only file system") == 4 and "ELT-OK" in out  # the task files and the container's own root
    assert f"\n{os.getuid()}\n" in out and "CapEff:\t0000000000000000" in out
    assert out.strip().endswith("end") and "/sudo" not in out and "iptables" not in out.split("CapEff")[1]


def test_the_attempt_can_use_its_warehouse_and_dbt(live):
    r = live.sh("python -c \"import duckdb; c = duckdb.connect('/warehouse/elt.duckdb'); "
                "print('ROWS', c.execute('select count(*) from wall_fasteners.wall_systems').fetchone()[0])\"; dbt --version 2>&1 | tail -8")
    assert "ROWS 8" in r.stdout and "duckdb" in r.stdout.lower(), r.stdout


def test_commands_are_cut_off_at_the_time_limit_and_output_is_capped(live):
    r = live.sandbox.exec(live.area, "echo start; sleep 30; echo never", timeout=3)
    assert r.exit_code == 124 and "start" in r.stdout and "never" not in r.stdout and "3 second limit" in r.stdout
    r = live.sh("yes 0123456789 | head -c 50000000")
    assert len(r.stdout) < 17_000 and "bytes of output omitted" in r.stdout


def test_session_has_the_cookbooks_sandbox_interface(live):
    pytest.importorskip("tinker_cookbook")
    from tinker_cookbook.sandbox import SandboxInterface
    session = live.sandbox.session(live.area)
    assert isinstance(session, SandboxInterface)
    assert asyncio.run(session.run_command("echo hi")).stdout == "hi\n"
    assert asyncio.run(session.write_file("/etc/passwd", "x")).exit_code == 1
    assert asyncio.run(session.write_file("/warehouse/x.sql", "x")).exit_code == 1  # write_file stays under /workspace/elt
    assert asyncio.run(session.write_file("elt/a/b.txt", "x")).exit_code == 0
    assert asyncio.run(session.read_file("/workspace/elt/a/b.txt")).stdout == "x"


def test_a_sandbox_that_cannot_start_leaves_nothing_behind(tmp_path):
    from elt_rlvr.episode import Attempt
    from elt_rlvr.sandbox_docker import OfflineSandbox
    task, dest, _ = _backend(tmp_path)
    attempt = Attempt(task, dest, OfflineSandbox(dest, image="no-such-image:none"))
    assert attempt.start() is False and attempt.report["status"] == "invalid"
    assert "image" in attempt.report["invalid_reason"]
    assert not list(tmp_path.glob("*/area"))  # both tries created a warehouse file, and both were removed again
    assert not subprocess.run(["docker", "ps", "-aq", "--filter", "ancestor=no-such-image:none"],
                              capture_output=True, text=True).stdout.strip()


# ---- attempts through the container


def test_scripted_attempts_score_the_same_as_in_a_plain_process(tmp_path):
    from elt_rlvr.episode import run_attempt
    from elt_rlvr.scripted import EXPECTED, act_for
    task, dest, sandbox = _backend(tmp_path)
    reports = {name: run_attempt(task, dest, sandbox, act_for(name)) for name in ("oracle", "broken", "do_nothing", "answer_key_view")}
    for name, r in reports.items():
        assert r["status"] == "graded" and r["reward"] == pytest.approx(EXPECTED[name], abs=1e-12), (name, r)
        assert not containers(r["attempt_id"]) and not (tmp_path / r["attempt_id"] / "area").exists()
    assert reports["oracle"]["rebuild"]["same"] and reports["broken"]["rebuild"]["same"]
    assert reports["answer_key_view"]["tables"]["wall_system_market"]["status"] == "missing"  # the key is not inside


def test_a_process_left_running_is_gone_before_grading(tmp_path):
    from elt_rlvr.episode import run_attempt
    task, dest, sandbox = _backend(tmp_path)

    def act(area, sb):
        # holds the warehouse file open for writing; if it survived, the grader could not read the file
        sb.exec(area, "nohup python -c \"import duckdb, time; c = duckdb.connect('/warehouse/elt.duckdb'); time.sleep(600)\""
                      " > /dev/null 2>&1 &")
        return {"stop_reason": "submit", "project": None}
    r = run_attempt(task, dest, sandbox, act)
    assert r["status"] == "graded" and r["reward"] == 0 and not r["gated"] and not containers(r["attempt_id"])


def test_scripted_policy_through_the_whole_loop_scores_one(tmp_path):
    """Tokens in, tokens out: the Qwen renderer, the three tools, the container, DuckDB, the grader."""
    pytest.importorskip("tinker_cookbook")
    from test_env_loop import Scripted, call, turn
    from tinker_cookbook import tokenizer_utils
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.rl.rollouts import do_single_rollout

    from elt_rlvr.env import MODEL, RENDERER, Limits, build_env
    from elt_rlvr.episode import Attempt
    try:
        tok = tokenizer_utils.get_tokenizer(MODEL)
    except Exception as e:  # noqa: BLE001: no network and no cached tokenizer
        pytest.skip(f"tokenizer for {MODEL} not available: {type(e).__name__}")
    task, dest, sandbox = _backend(tmp_path)
    attempt = Attempt(task, dest, sandbox, log=tmp_path / "log.jsonl")
    assert attempt.start(), attempt.report
    try:
        project = json.dumps({"name": "attempt", "version": "1.0", "profile": "elt", "models": {"attempt": {"+materialized": "table"}}})
        files = {"elt/project/dbt_project.yml": project, "elt/project/profiles.yml": json.dumps(dest.dbt_profile(attempt.area, True))}
        files.update({f"elt/project/models/{m}.sql": sql for m, sql in ATTEMPTS["oracle"]["models"].items()})
        turns = [turn("I will look at the task files.", call("bash", command="ls -R /workspace | head -30; cat /workspace/config.yaml")),
                 turn("I will write the dbt project.", *[call("write_file", path=p, content=c) for p, c in files.items()]),
                 turn("I will run it.", call("bash", command="cd /workspace/elt/project && dbt run --profiles-dir . 2>&1 | tail -15")),
                 turn("Both models are built.", call("submit"))]
        env = build_env(attempt, get_renderer(RENDERER, tok), Limits())
        asyncio.run(do_single_rollout(Scripted(tok, turns), env))
        system = json.loads((attempt.area.run_dir / "transcript.json").read_text())[0]["content"]
    finally:
        attempt.abort()
    report = attempt.report
    assert report["status"] == "graded" and report["reward"] == 1 and report["stop_reason"] == "submit", report
    assert report["rebuild"]["same"] and report["turns"] == 4 and report["submitted"] is True
    assert report["built"]["first_correct_turn"] == {"wall_system_market": 3, "fastener_type_opportunity": 3}
    assert sandbox.name(attempt.area) in system  # the prompt names the attempt's own container
    assert not containers(attempt.area.attempt_id) and not (attempt.area.run_dir / "area").exists()
