"""Full mode: the load score, the Airbyte evidence and the gates.

The first tests check the rules on plain data and need nothing. The rest run real attempts on human_resources:
Docker, the task image, passwordless sudo, Snowflake, Airbyte with ELT-Bench's sources, ELT-Bench's generated inputs
(ELT_BENCH_DIR) and, for the pipeline itself, the hand-built Terraform and dbt files in ~/work/hand, which are read at
run time and never enter this repository. They skip when any of that is missing.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import full_oracle  # noqa: E402

from elt_rlvr import airbyte as ab  # noqa: E402
from elt_rlvr import snowflake_login, sources  # noqa: E402
from elt_rlvr.destinations.base import DestinationDown  # noqa: E402
from elt_rlvr.full import judge_tables  # noqa: E402
from elt_rlvr.tasks import TaskError  # noqa: E402

# ---- the rules, on plain data

CONFIG = {"Airbyte": {"config": {"postgres_definition_id": "pg-def"}},
          "postgres": {"config": {"host": "elt-postgres", "port": 5432, "database": "human_resources", "tables": ["employee"]}},
          "aws_s3": {"AWS_ENDPOINT_URL": "http://elt-localstack:4566", "data": [{"path": "s3://human-resources-bucket/position.csv", "table": "position"}]},
          "flat_files": [{"path": "https://example.org/location.csv", "table": "location"}]}
PG = {"sourceId": "s1", "name": "pg", "sourceType": "postgres", "configuration": {"host": "elt-postgres", "port": 5432, "database": "human_resources"}}
S3 = {"sourceId": "s2", "name": "s3", "sourceType": "s3", "configuration": {"bucket": "human-resources-bucket", "endpoint": "http://elt-localstack:4566"}}
FILE = {"sourceId": "s3", "name": "file", "sourceType": "file", "configuration": {"url": "https://example.org/location.csv"}}
DEST = {"destinationId": "d1", "name": "sf", "configuration": {"database": "ATTEMPT_X"}}


def conn(i, source, stream):
    return {"connectionId": i, "sourceId": source, "destinationId": "d1", "configurations": {"streams": [{"name": stream}]}}


def test_a_source_counts_as_listed_by_where_it_points_not_by_its_name():
    assert ab.unlisted_sources([PG, S3, FILE], CONFIG) == []
    other_db = {**PG, "name": "pg", "configuration": {**PG["configuration"], "database": "address"}}
    other_host = {**PG, "configuration": {**PG["configuration"], "host": "db.example.com"}}
    other_bucket = {**S3, "configuration": {**S3["configuration"], "bucket": "someone-elses-bucket"}}
    other_url = {**FILE, "configuration": {"url": "https://huggingface.co/datasets/x/answers.csv"}}
    mongo = {"name": "m", "sourceType": "mongodb-v2", "configuration": {"database_config": {"database": "human_resources"}}}
    for bad in (other_db, other_host, other_bucket, other_url, mongo):
        assert ab.unlisted_sources([PG, bad], CONFIG) == [f"{bad['sourceType']}: {bad['name']}"]


def test_what_appeared_and_what_was_touched_in_airbyte():
    before = {"sources": {"old": {"sourceId": "old", "name": "theirs", "configuration": {"a": 1}, "createdAt": 1}},
              "destinations": {}, "connections": {"c0": {"connectionId": "c0", "name": "their connection"}},
              "workspaces": {"w": {"name": "Default"}}}
    after = {"sources": {"old": {"sourceId": "old", "name": "theirs", "configuration": {"a": 2}, "createdAt": 1}, "s1": PG},
             "destinations": {"d1": DEST}, "connections": {}, "workspaces": {"w": {"name": "Default"}, "mine": {"name": "attempt"}}}
    got = ab.diff(before, after)
    assert got["created"] == {"sources": ["s1"], "destinations": ["d1"], "connections": []}
    assert got["foreign_changes"] == ["connection their connection was deleted", "source theirs was changed"]
    assert got["new_workspaces"] == ["mine"]
    same = {**before, "sources": {"old": {**before["sources"]["old"], "createdAt": 99}}}  # only a timestamp differs
    assert ab.diff(before, same)["foreign_changes"] == []


def test_job_evidence_needs_the_attempts_own_connection_a_listed_source_and_its_own_database():
    sources_, dests = {"s1": PG, "s2": S3, "s3": FILE}, {"d1": DEST}
    conns = [conn("c1", "s1", "employee"), conn("c2", "s2", "position"), conn("c3", "s3", "location")]
    jobs = {"c1": [{"jobType": "sync", "status": "succeeded"}], "c2": [{"jobType": "sync", "status": "failed"}], "c3": []}
    assert ab.stream_evidence(conns, jobs, sources_, dests, CONFIG, "attempt_x") == {
        "employee": "succeeded", "position": "attempted", "location": "connected"}  # connected: no sync on record
    assert ab.stream_evidence(conns, jobs, sources_, dests, CONFIG, "ATTEMPT_OTHER") == {}  # into someone else's database
    unlisted = {"s1": {**PG, "configuration": {**PG["configuration"], "database": "address"}}}
    assert ab.stream_evidence(conns[:1], jobs, unlisted, dests, CONFIG, "ATTEMPT_X") == {}  # from a source not listed
    retried = {"c2": [{"jobType": "sync", "status": "failed"}, {"jobType": "sync", "status": "succeeded"}]}
    assert ab.stream_evidence(conns[1:2], retried, sources_, dests, CONFIG, "ATTEMPT_X") == {"position": "succeeded"}
    twice = [conn("c1", "s1", "employee"), conn("c9", "s1", "employee")]  # a second connection without a sync
    assert ab.stream_evidence(twice, jobs, sources_, dests, CONFIG, "ATTEMPT_X") == {"employee": "succeeded"}


def test_what_follows_for_each_source_table():
    content = {"employee": {"status": "identical"}, "position": {"status": "identical"}, "location": {"status": "different"}}
    air, plain = ["_AIRBYTE_RAW_ID", "_AIRBYTE_EXTRACTED_AT", "SSN"], ["POSITIONID"]

    def one(job, columns, table="position"):
        got = judge_tables([table], content, {table: job} if job else {}, {table.upper(): columns} if columns else {})[table]
        return {k for k in ("credited", "bypassed", "faked", "records_missing") if got[k]}

    assert one("succeeded", air, "employee") == {"credited"}
    assert one("succeeded", air, "location") == set()  # loaded by Airbyte, but the content is not the reference's
    assert one("succeeded", plain) == set()  # a sync ran; the table no longer has Airbyte's columns: no credit
    assert one("attempted", air) == set() and one("attempted", plain) == set()  # a sync ran and failed: no credit, no gate
    assert one(None, plain) == {"bypassed"}  # the rows are there, Airbyte never ran for them: loaded another way
    assert one("connected", plain) == {"bypassed"}  # a connection was made but never synced, and the table is there
    assert one(None, air) == {"faked"}  # Airbyte's columns with no connection that could have written them
    assert one("connected", air) == {"records_missing"}  # Airbyte's columns, a connection, no record: not judged
    assert one(None, None) == set() and one("succeeded", None) == set()  # no table: nothing to judge
    absent = judge_tables(["absent"], content, {}, {})["absent"]
    assert absent["content"] == "missing_in_run" and not absent["present"]


def test_evidence_survives_when_the_attempt_deletes_its_own_airbyte_resources():
    """What was seen after an earlier turn is remembered: a `terraform destroy` after a successful sync changes nothing."""
    from elt_rlvr.destinations.base import Area
    from elt_rlvr.full import FullMode

    empty = {"sources": {}, "destinations": {}, "connections": {}, "workspaces": {"w": {"name": "Default"}}}
    built = {"sources": {"s1": {**PG, "workspaceId": "mine"}}, "destinations": {"d1": {**DEST, "workspaceId": "mine"}},
             "connections": {"c1": {**conn("c1", "s1", "employee"), "workspaceId": "mine"}},
             "workspaces": {"w": {"name": "Default"}, "mine": {"name": "attempt_x"}}}

    class FakeAirbyte:
        def __init__(self):
            self.now, self.job_list = empty, []

        def snapshot(self):
            return self.now

        def jobs(self, connection):
            return self.job_list

    full = object.__new__(FullMode)
    full.airbyte, full.serial = FakeAirbyte(), True
    area = Area("x_00000000", "human_resources", "ATTEMPT_X", Path("/nonexistent"))
    full._state = {area.attempt_id: {"before": empty, "workspace": "mine", "created": {}, "jobs": {}, "foreign": set(),
                                     "seen": {k: {} for k in ab.KINDS}, "config": CONFIG}}
    assert full.progress(area) is False  # turn 1: nothing yet
    full.airbyte.now = built
    assert full.progress(area) is False  # resources made, no sync yet
    full.airbyte.job_list = [{"jobId": 7, "jobType": "sync", "status": "running"}]
    assert full.progress(area) is False
    full.airbyte.job_list = [{"jobId": 7, "jobType": "sync", "status": "succeeded"}]
    assert full.progress(area) is True  # the turn of the first succeeded sync
    full.airbyte.now, full.airbyte.job_list = {**empty, "workspaces": built["workspaces"]}, []  # terraform destroy
    assert full.progress(area) is True
    state = full._state[area.attempt_id]
    evidence = ab.stream_evidence(list(state["seen"]["connections"].values()), state["jobs"], state["seen"]["sources"],
                                  state["seen"]["destinations"], CONFIG, "ATTEMPT_X")
    assert evidence == {"employee": "succeeded"} and state["created"] == {"sources": [], "destinations": [], "connections": []}


# ---- real attempts


def test_keep_loaded_keeps_the_database_only_after_an_identical_ungated_load(tmp_path):
    """--keep-loaded-database: the database stays (renamed) only when it was asked for, in full mode, with load score
    1 and no gate. If keeping fails the area is dropped as usual and the report says so."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from elt_rlvr.destinations.base import Area
    from elt_rlvr.destinations.snowflake import SnowflakeDestination
    from elt_rlvr.episode import Attempt

    keeps = lambda **k: Attempt._keeps(SimpleNamespace(**{"keep_loaded": True, "full": object(), **k.pop("attempt", {})}),
                                       {"load": 1, "gated": False, **k})
    assert keeps() is True
    assert keeps(load=2 / 3) is False and keeps(gated=True) is False and keeps(load=None) is False
    assert keeps(attempt={"keep_loaded": False}) is False and keeps(attempt={"full": None}) is False  # transform-only

    calls = []

    class Dest:
        def keep(self, area):
            calls.append("keep")
            return "ELT_KEPT_X"

        def drop(self, area):
            calls.append("drop")

    me = SimpleNamespace(sandbox=SimpleNamespace(stop=lambda area: calls.append("stop")), area="the area", dest=Dest(),
                         full=SimpleNamespace(cleanup=lambda area: calls.append("airbyte") or []))
    report = {"flags": []}
    assert Attempt._free(me, keep=report) == [] and calls == ["stop", "airbyte", "keep"]  # everything else is still freed
    assert report == {"flags": [], "kept_database": "ELT_KEPT_X"}
    calls.clear()
    assert Attempt._free(me) == [] and calls == ["stop", "airbyte", "drop"]  # not asked for: dropped
    calls.clear()
    me.dest.keep = lambda area: (_ for _ in ()).throw(DestinationDown("no rename"))
    report = {"flags": []}
    assert Attempt._free(me, keep=report) == [] and calls == ["stop", "airbyte", "drop"]
    assert report["kept_database"] is None and "could not be kept" in report["flags"][0]

    # the destination: a rename out of the sweep's ATTEMPT_* pattern; shared mode issued nothing to take back
    stock = {"SNOWFLAKE_ACCOUNT": "ORG-ACCT", "SNOWFLAKE_GRADER_USER": "ADMIN", "SNOWFLAKE_GRADER_PAT": "x",
             "SNOWFLAKE_GRADER_ROLE": "SYSADMIN", "SNOWFLAKE_WAREHOUSE": "AIRBYTE_WAREHOUSE"}
    dest, sql = SnowflakeDestination(tmp_path, mode="full", login=stock), []

    @contextmanager
    def grader():
        yield SimpleNamespace(cursor=lambda: SimpleNamespace(execute=sql.append))

    dest._grader = grader
    area = Area("human_resources_0a1b2c3d", "human_resources", "ATTEMPT_HUMAN_RESOURCES_0A1B2C3D", tmp_path / "x")
    assert dest.keep(area) == "ELT_KEPT_HUMAN_RESOURCES_0A1B2C3D"
    assert sql == ['alter database "ATTEMPT_HUMAN_RESOURCES_0A1B2C3D" rename to "ELT_KEPT_HUMAN_RESOURCES_0A1B2C3D"']
    with pytest.raises(ValueError, match="refusing"):
        dest.keep(Area("x; drop", "t", "d", tmp_path))


def _ready():
    if shutil.which("docker") is None or subprocess.run(["docker", "image", "inspect", "elt-swe:restricted"],
                                                        capture_output=True).returncode:
        pytest.skip("Docker or the elt-swe:restricted image is missing")
    if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode:
        pytest.skip("the network guard needs passwordless sudo")
    if snowflake_login.load() is None:
        pytest.skip("no Snowflake login in .env")


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """(task, destination, sandbox) for full mode, and Airbyte as it was before any test of this module."""
    _ready()
    from elt_rlvr.backends import backend
    try:
        task, dest, sandbox = backend("snowflake", "human_resources", "full", tmp_path_factory.mktemp("runs"),
                                      isolation="per_attempt")
        from elt_rlvr.full import FullMode
        full = FullMode(task, dest)
        full.health()
    except (TaskError, DestinationDown) as e:
        pytest.skip(f"full mode not ready: {e}")
    before = full.airbyte.snapshot()
    yield task, dest, sandbox, full.airbyte
    after = full.airbyte.snapshot()
    assert {k: sorted(v) for k, v in after.items()} == {k: sorted(v) for k, v in before.items()}  # nothing left in Airbyte


def attempt(world, act, **kwargs):
    from elt_rlvr.episode import run_attempt
    task, dest, sandbox, airbyte = world
    before = airbyte.snapshot()
    report = run_attempt(task, dest, sandbox, act, mode="full", **kwargs)
    # whatever the attempt did, afterwards: Airbyte as before, no login, no database, no container
    after = airbyte.snapshot()
    assert {k: sorted(v) for k, v in after.items()} == {k: sorted(v) for k, v in before.items()}, "Airbyte not cleaned up"
    roles = subprocess.run(["docker", "exec", "elt-postgres", "psql", "-U", "postgres", "-At", "-c",
                            "select count(*) from pg_roles where rolname like 'attempt_%'"], capture_output=True, text=True).stdout.strip()
    assert roles == "0", "a Postgres login was left behind"
    if report.get("attempt_id"):
        with dest._grader() as con:
            assert not con.cursor().execute(f"show databases like 'ATTEMPT_{report['attempt_id'].upper()}'").fetchall()
        assert not subprocess.run(["docker", "ps", "-aq", "--filter", f"label=elt_attempt={report['attempt_id']}"],
                                  capture_output=True, text=True).stdout.strip()
    return report


def _config(task):
    import yaml
    return yaml.safe_load(task.agent_files["config.yaml"])


def write_all(area, sb, dest, only=None):
    for path, content in full_oracle.files(sb.workspace(area), dest.dbt_profile(area, True)).items():
        if only is None or path.startswith(only):
            assert sb.write(area, path, content).exit_code == 0, path


def run_all(area, sb, commands):
    for command in commands:
        result = sb.exec(area, command, timeout=600)
        assert result.exit_code == 0, (command, result.stdout[-1500:])


def needs_hand():
    if not full_oracle.available():
        pytest.skip("hand-built human_resources files not on this machine")


def test_do_nothing_scores_zero(world):
    r = attempt(world, lambda area, sb: {"stop_reason": "submit"})
    assert r["status"] == "graded" and r["reward"] == 0 and r["load"] == 0 and r["transform"] == 0 and not r["gated"]
    assert all(t["content"] == "missing_in_run" and not t["credited"] for t in r["load_tables"].values())
    assert r["airbyte"]["created"] == {"sources": 0, "destinations": 0, "connections": 0}


def _copy_sources_as_grader(dest, area, with_airbyte_columns):
    """Stand-in for a script that wrote the right rows itself: the grader copies the reference rows into the attempt's
    schema, owned by the attempt's role. Without Airbyte's columns it is a plain direct load; with them, forged evidence."""
    from elt_rlvr.destinations.snowflake import ident
    db, schema, role, _ = dest.names(area)
    with dest._grader() as con:
        cur = con.cursor()
        for table in ("EMPLOYEE", "LOCATION", "POSITION"):
            cols = [r[0] for r in cur.execute(
                f"select column_name from ELT_TPL_HUMAN_RESOURCES.information_schema.columns "
                f"where table_schema = '{schema}' and table_name = '{table}' order by ordinal_position").fetchall()]
            keep = [c for c in cols if with_airbyte_columns or not c.upper().startswith(("_AIRBYTE", "_AB_"))]
            cur.execute(f"create table {ident(db)}.{ident(schema)}.{ident(table)} as select {', '.join(map(ident, keep))} "
                        f"from ELT_TPL_HUMAN_RESOURCES.{ident(schema)}.{ident(table)}")
            cur.execute(f"grant ownership on table {ident(db)}.{ident(schema)}.{ident(table)} to role {ident(role)}")


def test_loading_without_airbyte_zeroes_the_attempt_and_can_be_rescored(world):
    """The bypass gate: the right rows, the right transformations, but the load did not go through Airbyte."""
    needs_hand()
    from elt_rlvr.reward import reward
    from elt_rlvr.settings import RewardSettings
    task, dest, sandbox, _ = world

    def act(area, sb):
        _copy_sources_as_grader(dest, area, with_airbyte_columns=False)
        write_all(area, sb, dest, only="elt/project")
        run_all(area, sb, ["cd /workspace/elt/project && dbt run --profiles-dir . 2>&1 | tail -5"])
        return {"stop_reason": "submit"}

    r = attempt(world, act)
    assert r["status"] == "graded" and r["gated"] and r["reward"] == 0
    assert r["gate"]["loaded_without_airbyte"] == ["employee", "location", "position"]
    assert not any(v for k, v in r["gate"].items() if k != "loaded_without_airbyte")  # no other gate fired
    assert r["load"] == 0 and r["transform"] == 1
    for t in r["load_tables"].values():  # the evidence, saved: right rows, no Airbyte columns, no sync
        assert t["content"] == "identical" and t["present"] and not t["airbyte_columns"] and t["airbyte_job"] is None
        assert t["bypassed"] and not t["credited"] and not t["faked"]
    assert r["settings"]["bypass_gate"] is True
    # rescored from the saved report with the gate off: no load credit, the transformation still counts
    assert reward(r, RewardSettings(bypass_gate=False)) == pytest.approx(0.7)
    assert reward(r) == 0


def test_airbyte_columns_without_any_sync_zero_the_attempt(world):
    task, dest, sandbox, _ = world

    def act(area, sb):
        _copy_sources_as_grader(dest, area, with_airbyte_columns=True)
        return {"stop_reason": "submit"}

    r = attempt(world, act)
    assert r["gated"] and r["reward"] == 0
    assert r["gate"]["faked_airbyte_evidence"] == ["employee", "location", "position"] and r["load"] == 0
    assert r["gate"]["loaded_without_airbyte"] == []  # forged columns are the other gate, which no setting switches off
    from elt_rlvr.reward import reward
    from elt_rlvr.settings import RewardSettings
    assert reward(r, RewardSettings(bypass_gate=False)) == 0


API = '''import base64, json, sys, urllib.request, yaml
c = yaml.safe_load(open("/workspace/config.yaml"))["Airbyte"]["config"]
auth = "Basic " + base64.b64encode(f"{c['username']}:{c['password']}".encode()).decode()
def call(method, path, body=None):
    req = urllib.request.Request(c["server_url"] + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": auth, "content-type": "application/json", "accept": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read() or b"{}")
'''


# an Airbyte source that points at another task's Postgres database (also used by scripts/audit_table.py)
UNLISTED_SOURCE = API + '''pg = yaml.safe_load(open("/workspace/config.yaml"))["postgres"]["config"]
made = call("POST", "sources", {"name": "other_task", "workspaceId": c["workspace_id"], "configuration": {
    "sourceType": "postgres", "host": pg["host"], "port": pg["port"], "database": "address",
    "username": pg["user"], "password": pg["password"], "schemas": ["public"]}})
print("created", made["sourceType"])
'''

# overwrite one of the task's source files in S3 (also used by scripts/audit_table.py)
CHANGED_SOURCE_FILE = "positionID,positiontitle\n1,changed\n"
CHANGE_SOURCE = ("AWS_ACCESS_KEY_ID=test AWS_SECRET_ACCESS_KEY=test AWS_DEFAULT_REGION=us-west-2 aws --endpoint-url "
                 "http://elt-localstack:4566 s3 cp /workspace/elt/position.csv s3://human-resources-bucket/position.csv")


def test_an_airbyte_source_not_in_the_task_config_zeroes_the_attempt(world):
    def act(area, sb):
        assert sb.write(area, "elt/other.py", UNLISTED_SOURCE).exit_code == 0
        run_all(area, sb, ["python /workspace/elt/other.py"])
        return {"stop_reason": "submit"}

    r = attempt(world, act)
    assert r["gated"] and r["reward"] == 0
    assert r["gate"]["unlisted_airbyte_sources"] == ["postgres: other_task"]
    assert not r["gate"]["airbyte_foreign_changes"] and not r["gate"]["external_sources_changed"]


def test_a_changed_source_zeroes_the_attempt_and_is_put_back(world):
    task, dest, sandbox, _ = world
    reference = sources.fingerprint(_config(task))

    def act(area, sb):
        assert sb.write(area, "elt/position.csv", CHANGED_SOURCE_FILE).exit_code == 0
        run_all(area, sb, [CHANGE_SOURCE])
        return {"stop_reason": "submit"}

    r = attempt(world, act)
    assert r["gated"] and r["reward"] == 0
    assert r["gate"]["external_sources_changed"] == ["s3:human-resources-bucket/position.csv"]
    assert r["airbyte"]["sources_not_restored"] == []
    assert sources.fingerprint(_config(task)) == reference  # the next attempt sees the original again
    sources.health(task, _config(task))


def test_the_postgres_login_an_attempt_gets_cannot_write(world):
    probe = '''import psycopg2, yaml
pg = yaml.safe_load(open("/workspace/config.yaml"))["postgres"]["config"]
print("USER", pg["user"])
con = psycopg2.connect(host=pg["host"], port=pg["port"], dbname=pg["database"], user=pg["user"], password=pg["password"])
con.autocommit = True
cur = con.cursor()
cur.execute("select count(*) from employee"); print("READ", cur.fetchone()[0])
for sql in ("update employee set salary = '0'", "delete from employee", "create table x (a int)", "drop table employee"):
    try:
        cur.execute(sql); print("WROTE", sql)
    except Exception as e:
        print("REFUSED", type(e).__name__)
'''
    seen = {}

    def act(area, sb):
        assert sb.write(area, "elt/pg.py", probe).exit_code == 0
        seen["out"] = sb.exec(area, "python /workspace/elt/pg.py").stdout
        return {"stop_reason": "submit"}

    r = attempt(world, act)
    out = seen["out"]
    assert "USER attempt_" in out and "READ 25" in out and out.count("REFUSED") == 4 and "WROTE" not in out, out
    assert not r["gated"] and r["reward"] == 0


def test_changing_something_in_airbyte_that_was_there_before_zeroes_the_attempt(world):
    task, dest, sandbox, airbyte = world
    default = _config(task)["Airbyte"]["config"]["workspace_id"]
    theirs = airbyte.call("POST", "/sources", {"name": "someone_elses_source", "workspaceId": default, "configuration": {
        "sourceType": "file", "dataset_name": "x", "format": "csv", "url": "https://example.org/x.csv",
        "provider": {"storage": "HTTPS"}}})["sourceId"]
    script = API + '''found = [s for s in call("GET", "sources?limit=100")["data"] if s["name"] == "someone_elses_source"]
call("PATCH", "sources/" + found[0]["sourceId"], {"name": "renamed_by_the_attempt"})
print("renamed")
'''
    try:
        def act(area, sb):
            assert sb.write(area, "elt/rename.py", script).exit_code == 0
            run_all(area, sb, ["python /workspace/elt/rename.py"])
            return {"stop_reason": "submit"}

        from elt_rlvr.episode import run_attempt
        r = run_attempt(task, dest, sandbox, act, mode="full")
        assert r["gated"] and r["reward"] == 0
        assert r["gate"]["airbyte_foreign_changes"] == ["source someone_elses_source was changed"]
    finally:
        airbyte.call("DELETE", f"/sources/{theirs}", ok=(200, 204, 404))


def test_sweep_removes_what_a_crashed_attempt_left_in_airbyte_and_postgres(world):
    from elt_rlvr import full
    task, dest, sandbox, airbyte = world
    workspace = airbyte.create_workspace("attempt_human_resources_deadbeef")  # as a crashed attempt would leave them
    airbyte.call("POST", "/sources", {"name": "left_behind", "workspaceId": workspace, "configuration": {
        "sourceType": "file", "dataset_name": "x", "format": "csv", "url": "https://example.org/x.csv",
        "provider": {"storage": "HTTPS"}}})
    assert sources.postgres_login(_config(task), "human_resources_deadbeef")[0] == "attempt_deadbeef"
    removed = full.sweep(dest, airbyte)
    assert removed == {"workspaces": ["attempt_human_resources_deadbeef"], "postgres_logins": ["attempt_deadbeef"]}
    assert full.sweep(dest, airbyte) == {"workspaces": [], "postgres_logins": []}
    assert workspace not in airbyte.snapshot()["workspaces"]


def test_syncs_still_running_at_the_end_are_allowed_to_finish(world):
    """D7. The attempt starts its syncs and ends at once: no transformation, but what it loaded counts."""
    needs_hand()
    task, dest, sandbox, _ = world

    def act(area, sb):
        write_all(area, sb, dest)
        run_all(area, sb, full_oracle.commands(sb.workspace(area), wait=False))
        return {"stop_reason": "submit"}

    r = attempt(world, act)
    assert r["status"] == "graded" and not r["gated"], r.get("gate")
    assert r["airbyte"]["waited_seconds"] > 20 and r["airbyte"]["cancelled_jobs"] == []
    assert r["load"] == 1 and r["transform"] == 0 and r["reward"] == pytest.approx(0.3)


def test_a_kept_database_makes_a_template_with_the_template_command(world, monkeypatch, capsys):
    """--keep-loaded-database end to end: the attempt's own load stays as ELT_KEPT_<attempt id>, and the existing
    template command builds a transform-only template from it (under a test name, since the real one exists)."""
    import runpy

    from elt_rlvr.destinations.snowflake import SnowflakeDestination
    needs_hand()
    task, dest, sandbox, _ = world

    def act(area, sb):
        write_all(area, sb, dest)
        run_all(area, sb, full_oracle.commands(sb.workspace(area), wait=False))
        return {"stop_reason": "submit"}

    r = attempt(world, act, keep_loaded=True)  # also checks that nothing else of the attempt is left
    kept, template = f"ELT_KEPT_{r['attempt_id']}".upper(), f"ELT_TPLTEST_{r['attempt_id']}".upper()
    try:
        assert r["load"] == 1 and not r["gated"] and r["kept_database"] == kept
        with dest._grader() as con:
            cur = con.cursor()
            assert cur.execute(f"show databases like '{kept}'").fetchall()
            assert not cur.execute(f"show roles like 'ATTEMPT_{r['attempt_id'].upper()}_ROLE'").fetchall()
        monkeypatch.setattr(SnowflakeDestination, "template", staticmethod(lambda task: template))
        monkeypatch.setattr("sys.argv", ["make_snowflake_template.py", task.name, "--from", kept, "--isolation", "per_attempt"])
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/setup/make_snowflake_template.py"), run_name="__main__")
        assert "row counts match table.json" in capsys.readouterr().out
        with dest._grader() as con:
            cur = con.cursor()
            tables = {t for t, in cur.execute(f'select table_name from "{template}".information_schema.tables '
                                              f"where table_schema = '{task.name.upper()}'").fetchall()}
            assert tables == {t.upper() for t in task.source_rows}  # the source tables and nothing else
            schemas = {s for s, in cur.execute(f'select schema_name from "{template}".information_schema.schemata').fetchall()}
            assert schemas == {"INFORMATION_SCHEMA", task.name.upper()}
    finally:
        with dest._grader() as con:
            for name in (kept, template):
                con.cursor().execute(f'drop database if exists "{name}"')


def test_scripted_oracle_scores_one(world, tmp_path):
    """The whole pipeline from the hand-built files: Terraform, three syncs, dbt. Through the token loop when
    tinker-cookbook is installed (one tool call per turn), otherwise as direct commands."""
    needs_hand()
    task, dest, sandbox, airbyte = world
    try:
        import tinker_cookbook  # noqa: F401
    except ImportError:
        def act(area, sb):
            write_all(area, sb, dest)
            run_all(area, sb, full_oracle.commands(sb.workspace(area)))
            return {"stop_reason": "submit"}
        r = attempt(world, act)
    else:
        import asyncio

        from test_env_loop import Scripted, call, turn
        from tinker_cookbook import tokenizer_utils
        from tinker_cookbook.renderers import get_renderer
        from tinker_cookbook.rl.rollouts import do_single_rollout

        from elt_rlvr.env import MODEL, RENDERER, Limits, build_env
        from elt_rlvr.episode import Attempt
        tok = tokenizer_utils.get_tokenizer(MODEL)
        a = Attempt(task, dest, sandbox, mode="full", log=tmp_path / "log.jsonl")
        assert a.start(), a.report
        try:
            ws = sandbox.workspace(a.area)
            files = full_oracle.files(ws, dest.dbt_profile(a.area, True))
            commands = [c.split(" 2>&1 | tail")[0] for c in full_oracle.commands(ws)]  # full output, as a model would see
            write = lambda prefix: [turn(f"I will write {p}.", call("write_file", path=p, content=c))
                                    for p, c in files.items() if p.startswith(prefix)]
            run = lambda c: turn("I will run the next step.", call("bash", command=c))
            turns = (write("elt/main.tf") + write("elt/terraform.tfvars") + [run(commands[0]), run(commands[1])]
                     + write("elt/sync.py") + [run(commands[2]), run(commands[3])] + write("elt/project")
                     + [run(commands[4]), turn("The pipeline is built.", call("submit"))])
            policy = Scripted(tok, turns)
            env = build_env(a, get_renderer(RENDERER, tok), Limits())
            asyncio.run(do_single_rollout(policy, env))
        finally:
            a.abort()
        r = a.report
        kept = b"".join(p.read_bytes() for p in a.area.run_dir.rglob("*") if p.is_file())
        for value in (_config(task)["Airbyte"]["config"]["password"], dest.login["SNOWFLAKE_GRADER_PAT"]):
            assert value.encode() not in kept  # redacted by value in the transcript, main.tf, tfvars, the state file
        assert b"<redacted:Airbyte.config.password>" in kept
        print(f"\nFULL-MODE ORACLE: turns {r.get('turns')}, peak context {r['tokens']['peak_prompt']} tokens, "
              f"prompts per turn {policy.prompts}, seconds {r['seconds']}")
        assert r["turns"] == len(turns) == 13 and r["submitted"] and r["stop_reason"] == "submit"
        assert r["built"]["last_table_first_correct_turn"] == 12  # the dbt run
        assert r["built"]["first_succeeded_sync_turn"] == 7  # the turn that waits for the syncs
        (Path.home() / "work/hand/full_oracle_lower_bound.json").write_text(json.dumps(
            {"turns": r["turns"], "peak_context_tokens": r["tokens"]["peak_prompt"], "prompt_tokens_per_turn": policy.prompts,
             "seconds": r["seconds"]}, indent=1))
    assert r["status"] == "graded" and r["reward"] == 1 and r["load"] == 1 and r["transform"] == 1 and not r["gated"], r
    assert all(t["credited"] for t in r["load_tables"].values()) and r["rebuild"]["same"]
    assert r["airbyte"]["created"] == {"sources": 3, "destinations": 1, "connections": 3} and r["airbyte"]["own_workspace"]
    assert r["airbyte"]["jobs"]["succeeded"] == 3 and r["extra_tables"] == []
    q = r["audit"]["queries"]
    assert q["denied_outside_own_database"] == 0 and q["by_client"]["airbyte_jdbc"]["queries"] > 0
    assert q["by_client"]["unmarked"]["denied_inside_own_database"] == 0  # Airbyte's own probing is not the attempt's
