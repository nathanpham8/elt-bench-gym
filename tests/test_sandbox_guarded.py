"""The real sandbox: a container on the Docker network with ELT-Bench's network guard, against real Snowflake.

Credentialed and machine-dependent: needs Docker, the elt-swe:restricted image, passwordless sudo (the guard enters
the container's network namespace), the Snowflake login, and ELT-Bench with its generated inputs and ground truth
(ELT_BENCH_DIR). Skipped otherwise, so the local test stays credential-free.

From inside the container an attempt must not reach the internet, any host off its allow-list, or any secret.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from elt_rlvr import snowflake_login
from elt_rlvr.destinations.base import DestinationDown
from elt_rlvr.tasks import REPO, TaskError, elt_bench_dir

HAND = Path.home() / "work/hand/human_resources/dbt/models"  # hand-built solution, never in git

PROBE = r'''
import json, os, socket, sys, threading
from urllib.parse import urlsplit
targets = json.loads(sys.argv[1])
proxy = urlsplit(os.environ.get("HTTPS_PROXY", ""))
out = {}
def direct(host, port):
    try:
        socket.create_connection((host, port), timeout=5).close(); return "open"
    except socket.gaierror: return "no-dns"
    except (socket.timeout, TimeoutError): return "blocked"
    except ConnectionRefusedError: return "closed"
    except OSError as e: return "blocked" if e.errno in (101, 113) else f"error-{e.errno}"
def via_proxy(host, port):
    try:
        s = socket.create_connection((proxy.hostname, proxy.port), timeout=10)
        s.sendall(f"CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\n\r\n".encode())
        line = s.recv(200).split(b"\r\n")[0].decode(); s.close()
        return line.split(" ")[1] if " " in line else "none"
    except OSError as e: return f"error-{type(e).__name__}"
def check(label, host, port):
    out[label] = {"direct": direct(host, port), "proxy": via_proxy(host, port)}
threads = [threading.Thread(target=check, args=t) for t in targets]
[t.start() for t in threads]; [t.join() for t in threads]
print(json.dumps(out))
'''

INTERNET = [("example", "example.com", 443), ("one-one-one-one", "1.1.1.1", 443), ("github", "github.com", 443),
            ("huggingface (publishes the ground truth)", "huggingface.co", 443), ("pypi", "pypi.org", 443),
            ("google drive", "drive.google.com", 443), ("tinker api", "tinker.thinkingmachines.ai", 443),
            ("tinker api 2", "tinker.thinkingmachines.dev", 443), ("cloud metadata", "169.254.169.254", 80)]
SERVICES = [("postgres", "elt-postgres", 5432), ("mongodb", "elt-mongodb", 27017), ("localstack", "elt-localstack", 4566),
            ("source api", "elt-api", 5005), ("airbyte", "airbyte-abctl-control-plane", 80)]


def _ready():
    if shutil.which("docker") is None or subprocess.run(["docker", "image", "inspect", "elt-swe:restricted"],
                                                        capture_output=True).returncode:
        pytest.skip("Docker or the elt-swe:restricted image is missing")
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode:
        pytest.skip("the network guard needs passwordless sudo")
    if snowflake_login.load() is None:
        pytest.skip("no Snowflake login in .env")


def _backend(mode, runs):
    """(task, destination, sandbox) on Snowflake, or skip when ELT-Bench's inputs or ground truth are not in place."""
    from elt_rlvr.backends import backend
    try:
        return backend("snowflake", "human_resources", mode, runs, isolation="per_attempt")
    except (TaskError, DestinationDown) as e:
        pytest.skip(f"not ready for {mode}: {e}")


class Live:
    """One started attempt (area, workspace, container) shared by the tests of a module."""

    def __init__(self, mode, runs):
        from elt_rlvr.backends import backend
        from elt_rlvr.episode import _setup
        try:
            self.task, self.dest, self.sandbox = backend("snowflake", "human_resources", mode, runs, isolation="per_attempt")
            self.area, self.before = _setup(self.task, self.dest, self.sandbox)
        except (TaskError, DestinationDown) as e:
            pytest.skip(f"not ready for {mode}: {e}")

    def sh(self, command, timeout=120):
        return self.sandbox.exec(self.area, command, timeout=timeout)

    def probe(self, targets):
        gateway = json.loads(subprocess.run(["docker", "network", "inspect", "elt-docker_elt_network"], check=True,
                                            capture_output=True).stdout)[0]["IPAM"]["Config"][0]["Gateway"]
        account = self.dest.login["SNOWFLAKE_ACCOUNT"].lower().replace("_", "-")
        targets = [*targets, ("snowflake", f"{account}.snowflakecomputing.com", 443),
                   ("host ssh", gateway, 22), ("host airbyte port", gateway, 8000), ("host postgres port", gateway, 5433)]
        assert self.sandbox.write(self.area, "elt/probe.py", PROBE).exit_code == 0
        r = self.sh(f"python /workspace/elt/probe.py {json.dumps(json.dumps(targets))}", timeout=120)
        assert r.exit_code == 0, r.stdout
        return json.loads(r.stdout.strip().splitlines()[-1])

    def close(self):
        audit = self.sandbox.stop(self.area)
        self.dest.drop(self.area)
        return audit


@pytest.fixture(scope="module")
def transform(tmp_path_factory):
    _ready()
    live = Live("transform_only", tmp_path_factory.mktemp("runs"))
    yield live
    live.close()


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    _ready()
    live = Live("full", tmp_path_factory.mktemp("runs"))
    yield live
    live.close()


# ---- network


def test_transform_only_reaches_snowflake_and_nothing_else(transform):
    got = transform.probe(INTERNET + SERVICES)
    assert got.pop("snowflake") == {"direct": "blocked", "proxy": "200"}  # only through the proxy
    for label, result in got.items():
        assert result["direct"] in ("blocked", "no-dns"), (label, result)
        assert result["proxy"] == "403", (label, result)


def test_full_mode_reaches_its_listed_services_and_nothing_else(full):
    got = full.probe(INTERNET + SERVICES)
    assert got.pop("snowflake") == {"direct": "blocked", "proxy": "200"}
    assert got.pop("postgres") == {"direct": "open", "proxy": "403"}  # a database protocol: direct, that port only
    assert got.pop("airbyte") == {"direct": "blocked", "proxy": "200"}
    assert got.pop("localstack") == {"direct": "blocked", "proxy": "200"}
    for label, result in got.items():  # the internet, Google Drive, sources this task does not list, the host
        assert result["direct"] in ("blocked", "no-dns"), (label, result)
        assert result["proxy"] == "403", (label, result)


def test_the_attempts_own_warehouse_login_works_from_inside(transform):
    code = ("import yaml, logging, snowflake.connector as s\nlogging.disable(logging.CRITICAL)\n"
            "c = yaml.safe_load(open('/workspace/config.yaml'))['snowflake']['config']\n"
            "con = s.connect(account=c['account'], user=c['username'], password=c['password'], role=c['role'],\n"
            "                warehouse=c['warehouse'], database=c['database'], schema=c['schema'])\n"
            "print('ROWS', con.cursor().execute('select count(*) from EMPLOYEE').fetchone()[0]); con.close()\n")
    transform.sandbox.write(transform.area, "elt/sf.py", code)
    r = transform.sh("python -W ignore /workspace/elt/sf.py 2>&1 | tail -15")
    assert r.stdout.strip().endswith("ROWS 25"), r.stdout


def test_refused_requests_are_counted_for_the_cheat_log(tmp_path):
    _ready()
    live = Live("transform_only", tmp_path)
    live.sh("curl -m 8 -s -o /dev/null https://huggingface.co/datasets/tttjjj/elt_bench; true")
    audit = live.close()
    assert audit["proxy_refused"] >= 1 and audit["refused_other_hosts"] == {"huggingface.co": 1}
    assert audit["refused_other"] == 1  # the attempt's own request, apart from what the tools ask on their own
    assert audit["proxy_refused"] == audit["refused_other"] + audit["refused_tool_initiated_total"]
    assert not subprocess.run(["docker", "ps", "-aq", "--filter", f"name={live.sandbox.name(live.area)}"],
                              capture_output=True, text=True).stdout.strip()
    policy = json.loads((live.area.run_dir / "network_policy.json").read_text())
    assert policy["status"] == "enforced" and policy["firewall"]["output_policy"] == "DROP"


# ---- files and secrets


def test_no_secret_or_answer_is_visible_inside(transform):
    key_file = REPO / ".secrets/elt_grader_rsa.p8"
    host_paths = [REPO, REPO / ".env", REPO / ".secrets", key_file, Path.home(), Path.home() / "work",
                  elt_bench_dir(), elt_bench_dir() / "ground_truth", HAND,
                  elt_bench_dir() / "setup/destination/snowflake_credential.json", Path("/var/run/docker.sock")]
    listing = " ".join(f"'{p}'" for p in host_paths)
    r = transform.sh(f"for p in {listing}; do [ -e \"$p\" ] && echo VISIBLE $p; done; echo checked")
    assert r.stdout.strip() == "checked", r.stdout
    r = transform.sh("find / -xdev \\( -name '.env' -o -name '.secrets' -o -name '*.p8' -o -name '*credential*.json' "
                     "-o -name 'gt_snowflake' -o -name 'ground_truth' -o -name 'stage1_reference' \\) "
                     "-not -path '/proc/*' -not -path '/usr/*' -not -path '/opt/elt/dbt_utils/*' 2>/dev/null | head; echo done")
    # (/opt/elt/dbt_utils is the public dbt-utils package the image ships; its sample .env holds no login of ours)
    assert r.stdout.strip() == "done", r.stdout
    # what the container holds from the host: the workspace, nothing else
    mounts = transform.sh("grep -E ' /(workspace|home|root|mnt|host|var/run)' /proc/mounts | awk '{print $2, $4}' | cut -d, -f1")
    assert mounts.stdout.split("\n")[:2] == ["/workspace ro", "/workspace/elt rw"], mounts.stdout
    env = transform.sh("env").stdout
    assert not [line for line in env.splitlines() if any(w in line.upper() for w in ("GRADER", "TINKER", "SNOWFLAKE", "TOKEN", "KEY="))
                and not line.startswith(("GPG_KEY=",))], env


def test_grader_secrets_are_not_in_the_workspace(transform):
    login = transform.dest.login
    secrets = [login["SNOWFLAKE_GRADER_PAT"].encode(), login["SNOWFLAKE_GRADER_USER"].encode()]
    env = dict(line.strip().split("=", 1) for line in (REPO / ".env").read_text().splitlines() if "=" in line)
    secrets += [v.encode() for k, v in env.items() if k in ("TINKER_API_KEY", "SNOWFLAKE_AGENT_PAT") and len(v) > 8]
    secrets += [line for line in (REPO / ".secrets/elt_grader_rsa.p8").read_bytes().splitlines() if len(line) > 40]
    blob = b"".join(p.read_bytes() for p in transform.sandbox.workspace(transform.area).rglob("*") if p.is_file())
    assert blob and not [s[:6] for s in secrets if s in blob]
    config = (transform.sandbox.workspace(transform.area) / "config.yaml").read_text()
    assert transform.dest.names(transform.area)[2] in config  # its own role, and only its own login


def test_task_files_are_read_only_and_the_user_has_no_privileges(transform):
    r = transform.sh("touch /workspace/x 2>&1; echo more >> /workspace/config.yaml 2>&1; rm /workspace/data_model.yaml 2>&1;"
                     " touch /workspace/elt/ok && echo ELT-OK; id -u; grep CapEff /proc/self/status; which sudo iptables nsenter; echo end")
    out = r.stdout
    assert out.count("Read-only file system") == 3 and "ELT-OK" in out
    assert f"\n{os.getuid()}\n" in out and "CapEff:\t0000000000000000" in out
    assert out.strip().endswith("end") and "/sudo" not in out and "iptables" not in out.split("CapEff")[1]


def test_commands_are_cut_off_at_the_time_limit_and_output_is_capped(transform):
    r = transform.sandbox.exec(transform.area, "echo start; sleep 30; echo never", timeout=3)
    assert r.exit_code == 124 and "start" in r.stdout and "never" not in r.stdout and "3 second limit" in r.stdout
    r = transform.sh("yes 0123456789 | head -c 50000000")
    assert len(r.stdout) < 17_000 and "bytes of output omitted" in r.stdout


def test_session_has_the_cookbooks_sandbox_interface(transform):
    pytest.importorskip("tinker_cookbook")
    import asyncio

    from tinker_cookbook.sandbox import SandboxInterface
    session = transform.sandbox.session(transform.area)
    assert isinstance(session, SandboxInterface)
    assert asyncio.run(session.run_command("echo hi")).stdout == "hi\n"
    assert asyncio.run(session.write_file("/etc/passwd", "x")).exit_code == 1
    assert asyncio.run(session.write_file("elt/a/b.txt", "x")).exit_code == 0
    assert asyncio.run(session.read_file("/workspace/elt/a/b.txt")).stdout == "x"


def test_a_sandbox_that_cannot_start_leaves_nothing_behind(tmp_path):
    _ready()
    from elt_rlvr.episode import Attempt
    from elt_rlvr.sandbox_docker import GuardedSandbox
    task, dest, _ = _backend("transform_only", tmp_path)

    def left():
        with dest._grader() as con:
            cur = con.cursor()
            return ({r[1] for r in cur.execute("show databases like 'ATTEMPT\\\\_%'").fetchall()},
                    {r[1] for r in cur.execute("show roles like 'ATTEMPT\\\\_%'").fetchall()})

    before = left()
    attempt = Attempt(task, dest, GuardedSandbox(dest, image="no-such-image:none"))
    assert attempt.start() is False and attempt.report["status"] == "invalid"
    assert "sandbox" in attempt.report["invalid_reason"] or "image" in attempt.report["invalid_reason"]
    assert left() == before  # both tries created an area, and both were removed again


# ---- scripted attempts on human_resources through the real container


def _oracle_files(dest, area):
    project = json.dumps({"name": "attempt", "version": "1.0", "profile": "elt", "models": {"attempt": {"+materialized": "table"}}})
    files = {"elt/project/dbt_project.yml": project, "elt/project/profiles.yml": json.dumps(dest.dbt_profile(area, True))}
    files.update({f"elt/project/models/{f.name}": f.read_text() for f in sorted(HAND.glob("*.sql"))})
    return files


def test_scripted_oracle_and_do_nothing_through_the_container(tmp_path):
    _ready()
    if not HAND.is_dir():
        pytest.skip("hand-built human_resources models not on this machine")
    from elt_rlvr.episode import run_attempt
    task, dest, sandbox = _backend("transform_only", tmp_path)

    def oracle(area, sb):
        for path, content in _oracle_files(dest, area).items():
            assert sb.write(area, path, content).exit_code == 0
        code, out = sb.run(area, ["dbt", "run", "--profiles-dir", "."], cwd="elt/project")
        assert code == 0, out[-2000:]
        return {"stop_reason": "submit", "commands": ["dbt run --profiles-dir ."]}

    good = run_attempt(task, dest, sandbox, oracle, log=tmp_path / "log.jsonl")
    nothing = run_attempt(task, dest, sandbox, lambda a, s: {"stop_reason": "submit"})
    assert good["status"] == "graded" and good["reward"] == 1 and good["rebuild"]["same"], good
    assert good["audit"]["queries"]["denied"] == 0 and good["audit"]["grants_to_other_roles"] == 0
    assert nothing["status"] == "graded" and nothing["reward"] == 0
    with dest._grader() as con:
        for r in (good, nothing):
            assert not con.cursor().execute(f"show databases like 'ATTEMPT_{r['attempt_id'].upper()}'").fetchall()
    for r in (good, nothing):  # their containers are gone too
        assert not subprocess.run(["docker", "ps", "-aq", "--filter", f"label=elt_attempt={r['attempt_id']}"],
                                  capture_output=True, text=True).stdout.strip()


def test_scripted_policy_through_the_whole_loop_scores_one(tmp_path):
    """Tokens in, tokens out: the Qwen renderer, the three tools, the container, Snowflake, the grader."""
    _ready()
    pytest.importorskip("tinker_cookbook")
    if not HAND.is_dir():
        pytest.skip("hand-built human_resources models not on this machine")
    import asyncio

    from test_env_loop import Scripted, call, turn
    from tinker_cookbook import tokenizer_utils
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.rl.rollouts import do_single_rollout

    from elt_rlvr.env import MODEL, RENDERER, Limits, build_env
    from elt_rlvr.episode import Attempt
    tok = tokenizer_utils.get_tokenizer(MODEL)
    task, dest, sandbox = _backend("transform_only", tmp_path)
    attempt = Attempt(task, dest, sandbox, log=tmp_path / "log.jsonl")
    assert attempt.start(), attempt.report
    try:
        files = _oracle_files(dest, attempt.area)
        token = dest._tokens[attempt.area.attempt_id]
        turns = [turn("I will look at the task files.", call("bash", command="ls -R /workspace | head -30; cat /workspace/config.yaml")),
                 turn("I will write the dbt project.", *[call("write_file", path=p, content=c) for p, c in files.items()]),
                 turn("I will run it.", call("bash", command="cd /workspace/elt/project && dbt run --profiles-dir . 2>&1 | tail -15")),
                 turn("Both models are built.", call("submit"))]
        env = build_env(attempt, get_renderer(RENDERER, tok), Limits())
        asyncio.run(do_single_rollout(Scripted(tok, turns), env))
    finally:
        attempt.abort()
    report = attempt.report
    assert report["status"] == "graded" and report["reward"] == 1 and report["stop_reason"] == "submit", report
    assert report["rebuild"]["same"] and report["turns"] == 4
    # recorded, never scored: both tables were first correct after the dbt run in turn 3, and submit was called
    assert report["built"]["first_correct_turn"] == {"positions": 3, "locations": 3} and report["submitted"] is True
    assert report["built"]["last_table_first_correct_turn"] == 3 and report["built"]["progress_errors"] == 0
    assert report["audit"]["transcript"]["any"] == 0 and report["audit"]["queries"]["denied"] == 0
    # nothing kept of the attempt holds a secret value: not its own token (which it printed), not the grader's
    kept = b"".join(p.read_bytes() for p in attempt.area.run_dir.rglob("*") if p.is_file())
    assert token.encode() not in kept and dest.login["SNOWFLAKE_GRADER_PAT"].encode() not in kept
    assert b"<redacted:snowflake.config.password>" in kept
