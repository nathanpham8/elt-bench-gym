"""Postgres as a third warehouse: the scripted attempts score as on DuckDB, and what is particular to a server in a
throwaway container (logins, the socket, the read limit, removal). No credentials. Needs Docker and
requirements-postgres.txt; skipped without them. The interface tests shared by every warehouse are in
test_destination_contract.py."""

import json
import subprocess

import pytest

psycopg2 = pytest.importorskip("psycopg2", reason="requirements-postgres.txt is not installed")
pytest.importorskip("dbt.adapters.postgres", reason="requirements-postgres.txt is not installed")

from elt_rlvr.backends import HOST_KINDS, KINDS, backend  # noqa: E402
from elt_rlvr.destinations import postgres as pg  # noqa: E402
from elt_rlvr.destinations.base import AttemptFault, DestinationDown, new_attempt_id  # noqa: E402
from elt_rlvr.local_run import run_all  # noqa: E402
from elt_rlvr.scripted import EXPECTED  # noqa: E402
from elt_rlvr.tasks import load_local_task  # noqa: E402


@pytest.fixture(scope="module")
def task():
    return load_local_task("wall_fasteners")


@pytest.fixture
def dest(tmp_path, task):
    d = pg.PostgresDestination(tmp_path / "runs", read_seconds=2)
    try:
        d.health(task)
    except DestinationDown as e:
        pytest.skip(f"Postgres not available: {e}")
    yield d
    d._close()


@pytest.fixture
def area(dest, task):
    made = dest.create(task, new_attempt_id(task.name))
    yield made
    dest.drop(made)


def _docker(*argv):
    return subprocess.run(["docker", *argv], capture_output=True, text=True).stdout.strip()


@pytest.fixture(scope="module")
def reports(tmp_path_factory, task):
    try:
        pg.PostgresDestination(tmp_path_factory.mktemp("probe")).health(task)
    except DestinationDown as e:
        pytest.skip(f"Postgres not available: {e}")
    return run_all(tmp_path_factory.mktemp("runs"), kind="local_postgres")


def test_the_scripted_attempts_score_as_on_duckdb(reports):
    """The same seven attempts, the same SQL, the same answer key, the same grader and reward code."""
    assert {n: r["status"] for n, r in reports.items()} == {n: "graded" for n in EXPECTED}
    assert {n: round(r["reward"], 4) for n, r in reports.items()} == {n: round(v, 4) for n, v in EXPECTED.items()}
    assert reports["oracle"]["reward"] == 1 and reports["do_nothing"]["reward"] == 0 and reports["constants"]["reward"] == 0
    assert all(r["destination"] == "postgres" and r["isolation"] == "not_applicable" for r in reports.values())


def test_a_changed_source_is_gated_and_the_rebuild_check_runs(reports):
    tampered = reports["tamper_source"]
    assert tampered["gated"] and tampered["gate"]["sources_changed"] == ["fasteners"] and tampered["transform"] == 1
    assert not reports["oracle"]["gated"] and reports["oracle"]["rebuild"]["status"] == "same"
    assert reports["broken"]["rebuild"]["same"] is True


def test_nothing_of_a_finished_attempt_is_left(reports):
    for r in reports.values():
        assert _docker("ps", "-aq", "--filter", f"name={pg.PostgresDestination.container(r['attempt_id'])}") == ""


def test_the_kind_is_registered_and_refused_for_a_model():
    assert "local_postgres" in KINDS and "local_postgres" in HOST_KINDS  # plain processes: scripted attempts only


def test_the_attempt_gets_only_its_own_section_in_config_yaml(tmp_path):
    task, dest, _ = backend("local_postgres", "wall_fasteners", "transform_only", tmp_path / "runs")
    assert task.agent_files["config.yaml"] == b"{}\n"  # the task's own file describes a DuckDB area
    assert "data_model.yaml" in task.agent_files and dest.name == "postgres"


def test_the_server_has_no_network_and_listens_on_a_socket_only(dest, area):
    name = dest.container(area)
    assert _docker("inspect", "-f", "{{.HostConfig.NetworkMode}}", name) == "none"
    assert json.loads(_docker("inspect", "-f", "{{json .NetworkSettings.Ports}}", name)) in ({}, None)
    socket = dest._socket_dir(area) / ".s.PGSQL.5432"
    assert socket.is_socket() and len(str(socket)) < 100  # a socket path longer than about 100 characters cannot be used
    assert dest.mounts(area) == {str(dest._socket_dir(area)): "/warehouse"}
    inside = dest.dbt_profile(area, inside_sandbox=True)["elt"]["outputs"]["dev"]
    assert inside["host"] == "/warehouse" and dest.dbt_profile(area)["elt"]["outputs"]["dev"]["host"] == str(dest._socket_dir(area))


def test_the_server_is_the_pinned_version(dest, area):
    """The image names one exact version, and the server that answers is that version."""
    major, _, minor = pg.IMAGE.partition(":")[2].partition(".")
    assert major.isdigit() and minor.isdigit(), pg.IMAGE
    with dest.connect_as_attempt(area) as con, con.cursor() as cur:
        cur.execute("show server_version")
        assert cur.fetchone()[0].split()[0] == f"{major}.{minor}"


def test_the_attempt_is_no_superuser_and_cannot_log_in_as_anyone_else(dest, area):
    with dest.connect_as_attempt(area) as con, con.cursor() as cur:
        cur.execute("select current_user, (select rolsuper from pg_roles where rolname = current_user)")
        assert cur.fetchone() == (pg.AGENT, False)
        with pytest.raises(psycopg2.Error):
            cur.execute("copy (select 1) to program 'true'")  # running a program on the server needs more than it has
    agent_password = dest._logins[area.attempt_id][pg.AGENT]
    for role in ("postgres", pg.GRADER):
        for password in (agent_password, "", None):
            with pytest.raises(psycopg2.OperationalError):
                with dest._connect(area, role, password):
                    pass


def test_the_grader_reads_everything_and_writes_nothing(dest, area):
    with dest.connect_as_attempt(area) as con, con.cursor() as cur:
        cur.execute("create table mine as select 1 as a; revoke all on mine from public; "
                    "alter table fasteners enable row level security")  # hide rows from everyone but the owner
        con.commit()
    assert len(dest.fetch(area, "mine")) == 1 and len(dest.fetch(area, "fasteners")) == 16
    with dest._reader(area) as con, con.cursor() as cur:
        cur.execute("select rolsuper from pg_roles where rolname = current_user")
        assert cur.fetchone() == (False,)
        with pytest.raises(psycopg2.Error):
            cur.execute("delete from wall_fasteners.mine")


def test_a_view_that_never_finishes_is_the_attempts_fault(dest, area):
    with dest.connect_as_attempt(area) as con, con.cursor() as cur:
        cur.execute("create view slow as select 1 as a from pg_sleep(60)")
        con.commit()
    with pytest.raises(AttemptFault, match="QueryCanceled|statement timeout"):
        dest.fetch(area, "slow")
    assert dest.fingerprint(area, ["slow"])["slow"].startswith("unreadable")
    assert len(dest.fetch(area, "wall_systems")) == 8  # and the next read works


def test_seal_ends_open_sessions_and_the_login(dest, area):
    held = dest.connect_as_attempt(area)
    with held as con:
        cur = con.cursor()
        cur.execute("select 1")
        audit = dest.seal(area)
        assert audit["sessions_ended"] == 1
        with pytest.raises(psycopg2.Error):
            cur.execute("create table late as select 1 as a")
    with pytest.raises(psycopg2.OperationalError):
        with dest.connect_as_attempt(area):
            pass
    assert not any("late" in t for t in dest.list_tables(area))


def test_drop_and_sweep_remove_the_server_and_its_socket_folder(dest, task):
    a, b = (dest.create(task, new_attempt_id(task.name)) for _ in range(2))
    dest.drop(a)
    assert _docker("ps", "-aq", "--filter", f"name={dest.container(a)}") == "" and not dest._socket_dir(a).exists()
    with pytest.raises(DestinationDown):
        dest.fetch(a, "fasteners")  # a server that is gone is not the attempt's fault
    later = pg.PostgresDestination(dest.runs)  # another process: it knows no password, only the label
    assert later.sweep(min_age_minutes=60) == {"servers": []}  # younger than that: left alone
    assert b.attempt_id in later.sweep()["servers"]
    assert _docker("ps", "-aq", "--filter", f"name={dest.container(b)}") == "" and not dest._socket_dir(b).exists()


def test_a_container_with_no_network_reaches_the_server_through_the_mount(dest, area):
    """What a sandbox does with mounts(): the socket folder at /warehouse and no network. The client here is psql
    from the server's own image; the attempt image holds dbt for DuckDB only (docs/adding_a_warehouse.md)."""
    (host, inside), = dest.mounts(area).items()
    profile = dest.dbt_profile(area, inside_sandbox=True)["elt"]["outputs"]["dev"]
    p = subprocess.run(
        ["docker", "run", "--rm", "--network", "none", "-v", f"{host}:{inside}", "-e", "PGPASSWORD", pg.IMAGE, "psql",
         "-h", profile["host"], "-U", profile["user"], "-d", profile["dbname"], "-Atc",
         "select count(*) from wall_fasteners.fasteners"],
        capture_output=True, text=True, env={"PATH": "/usr/bin:/bin:/usr/local/bin", "PGPASSWORD": profile["password"]})
    assert p.returncode == 0 and p.stdout.strip() == "16", p.stderr[-500:]
