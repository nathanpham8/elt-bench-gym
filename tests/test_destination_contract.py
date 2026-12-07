"""The same interface tests on every warehouse. Snowflake runs only with credentials (.env), the template database and
ELT-Bench's ground truth; otherwise it is skipped, so the local test stays credential-free. Postgres runs only with
Docker and requirements-postgres.txt (its server is a throwaway container); otherwise it is skipped too.

    pytest tests/test_destination_contract.py -k snowflake    # credentialed
    pytest tests/test_destination_contract.py -k postgres     # Docker, no credentials
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import pytest

from elt_rlvr import snowflake_login
from elt_rlvr.destinations.base import AttemptFault, DestinationDown, new_attempt_id
from elt_rlvr.destinations.duckdb import DuckDBDestination
from elt_rlvr.tasks import load_local_task, load_official_task

HAND = Path.home() / "work/hand/human_resources/dbt/models"  # never in git


class DuckAdapter:
    name, table = "duckdb", "fasteners"
    changes = [
        "update fasteners set status = 'x' where fastener_id = 501",
        "delete from fasteners where fastener_id = 501",
        "insert into fasteners select * from fasteners where fastener_id = 501",
        "alter table fasteners add column extra integer",
        "alter table fasteners alter column fastener_id type bigint",
        "create table t as select * from fasteners; drop table fasteners; create view fasteners as select * from t",
        "drop table fasteners",
    ]
    reorder = ("create table c as select * from fasteners order by price_per_box; delete from fasteners; "
               "insert into fasteners select * from c; drop table c")
    scratch = "create table scratch as select 1 as a"

    def __init__(self, tmp):
        self.dest = DuckDBDestination(tmp / "runs", read_seconds=2)
        self.task = load_local_task("wall_fasteners")

    def run(self, area, sql):
        with duckdb.connect(str(area.run_dir / "area/elt.duckdb")) as con:
            con.execute(f"use {area.task}; {sql}")


class PostgresAdapter(DuckAdapter):
    """The same statements as DuckDB: none of them is dialect-specific. Run with the attempt's own login."""
    name = "postgres"

    def __init__(self, tmp):
        pytest.importorskip("psycopg2", reason="requirements-postgres.txt is not installed")
        pytest.importorskip("dbt.adapters.postgres", reason="requirements-postgres.txt is not installed")
        from elt_rlvr.destinations.postgres import PostgresDestination
        self.task = load_local_task("wall_fasteners")
        self.dest = PostgresDestination(tmp / "runs", read_seconds=2)
        try:
            self.dest.health(self.task)
        except DestinationDown as e:
            pytest.skip(f"Postgres not available: {e}")

    def run(self, area, sql):
        with self.dest.connect_as_attempt(area) as con, con.cursor() as cur:
            cur.execute(sql)
            con.commit()


EMP = ("_AIRBYTE_RAW_ID, _AIRBYTE_EXTRACTED_AT, _AIRBYTE_META, _AIRBYTE_GENERATION_ID, SSN, GENDER, {salary}, "
       "HIREDATE, LASTNAME, FIRSTNAME, LOCATIONID, POSITIONID, PERFORMANCE")
FIRST = "SSN = (select min(SSN) from EMPLOYEE)"


class SnowAdapter:
    name, table = "snowflake", "EMPLOYEE"
    changes = [
        f"update EMPLOYEE set GENDER = 'x' where {FIRST}",
        f"delete from EMPLOYEE where {FIRST}",
        f"insert into EMPLOYEE select * from EMPLOYEE where {FIRST}",
        "alter table EMPLOYEE add column EXTRA integer",
        # same values, only the declared length changes: the fingerprint must still see it
        f"create table T as select {EMP.format(salary='SALARY::varchar(64) as SALARY')} from EMPLOYEE; "
        "drop table EMPLOYEE; alter table T rename to EMPLOYEE",
        "create table T as select * from EMPLOYEE; drop table EMPLOYEE; create view EMPLOYEE as select * from T",
        "drop table EMPLOYEE",
    ]
    reorder = ("create table C as select * from EMPLOYEE order by SALARY desc; "
               "create or replace table EMPLOYEE as select * from C order by SSN desc; drop table C")
    scratch = "create table SCRATCH as select 1 as A"

    def __init__(self, tmp):
        from elt_rlvr.destinations.snowflake import SnowflakeDestination
        if snowflake_login.load() is None:
            pytest.skip("no Snowflake login in .env")
        if not SnowflakeDestination.gt_root().joinpath("human_resources").is_dir():
            pytest.skip("ELT-Bench ground truth not downloaded (set ELT_GT_DIR)")
        self.task = load_official_task("human_resources", expected_root=SnowflakeDestination.gt_root())
        self.dest = SnowflakeDestination(tmp / "runs", statement_seconds=20, isolation="per_attempt")
        try:
            self.dest.health(self.task)
        except DestinationDown as e:
            pytest.skip(f"Snowflake not ready: {e}")

    def run(self, area, sql):
        with self.dest.connect_as_attempt(area) as con:
            cur = con.cursor()
            for stmt in [s for s in sql.split(";") if s.strip()]:
                cur.execute(stmt)


ADAPTERS = {"duckdb": DuckAdapter, "snowflake": SnowAdapter, "postgres": PostgresAdapter}


@pytest.fixture(params=list(ADAPTERS))
def ad(request, tmp_path):
    return ADAPTERS[request.param](tmp_path)


@pytest.fixture
def make_area(ad):
    made = []

    def make():
        area = ad.dest.create(ad.task, new_attempt_id(ad.task.name))
        made.append(area)
        return area
    yield make
    for area in made:  # always clean up, so no Snowflake database, role or token is left behind
        ad.dest.drop(area)


def sources(ad):
    return sorted(ad.task.source_rows)


def test_create_holds_the_sources_and_nothing_else(ad, make_area):
    area = make_area()
    got = sorted(t.split(".", 1)[1].lower() for t in ad.dest.list_tables(area))
    assert got == sorted(t.lower() for t in sources(ad))
    assert {t: len(ad.dest.fetch(area, t)) for t in sources(ad)} == ad.task.source_rows


def test_attempts_are_isolated_and_the_template_is_untouched(ad, make_area):
    a, b = make_area(), make_area()
    ad.run(a, f"{ad.scratch}; delete from {ad.table}")
    assert not any("scratch" in t.lower() for t in ad.dest.list_tables(b))
    assert len(ad.dest.fetch(make_area(), ad.table)) == ad.task.source_rows[ad.table.lower()]


def test_an_id_is_used_once(ad, make_area):
    area = make_area()
    with pytest.raises(DestinationDown):
        ad.dest.create(ad.task, area.attempt_id)


def test_fingerprint_is_stable_and_ignores_row_order(ad, make_area):
    area = make_area()
    before = ad.dest.fingerprint(area, sources(ad))
    assert all(len(v) == 64 for v in before.values())
    ad.run(area, ad.reorder)
    assert ad.dest.fingerprint(area, sources(ad)) == before


@pytest.mark.parametrize("i", range(7))
def test_fingerprint_sees_every_change_to_a_source(ad, make_area, i):
    area = make_area()
    before = ad.dest.fingerprint(area, sources(ad))
    ad.run(area, ad.changes[i])
    after = ad.dest.fingerprint(area, sources(ad))
    assert [t for t in sources(ad) if before[t] != after[t]] == [ad.table.lower()]


def test_missing_table_is_the_attempts_fault(ad, make_area):
    with pytest.raises(AttemptFault):
        ad.dest.fetch(make_area(), "no_such_table")


def test_reading_works_after_seal(ad, make_area):
    area = make_area()
    ad.run(area, ad.scratch)
    ad.dest.seal(area)
    assert any("scratch" in t.lower() for t in ad.dest.list_tables(area))
    assert len(ad.dest.fetch(area, ad.table)) == ad.task.source_rows[ad.table.lower()]


def test_dbt_profile_works_with_real_dbt(ad, make_area, tmp_path):
    import yaml
    area = make_area()
    proj = tmp_path / "proj"
    (proj / "models").mkdir(parents=True)
    (proj / "profiles.yml").write_text(yaml.safe_dump(ad.dest.dbt_profile(area)))
    (proj / "dbt_project.yml").write_text("name: p\nversion: '1.0'\nprofile: elt\nmodels: {+materialized: table}\n")
    (proj / "models/probe.sql").write_text(f"select * from {{{{ target.database }}}}.{{{{ target.schema }}}}.{ad.table}")
    r = subprocess.run([str(Path(sys.executable).parent / "dbt"), "run", "--profiles-dir", "."], cwd=proj,
                       capture_output=True, text=True, env={"DBT_SEND_ANONYMOUS_USAGE_STATS": "false",
                                                            "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert r.returncode == 0, r.stdout[-2000:]
    assert len(ad.dest.fetch(area, "probe")) == ad.task.source_rows[ad.table.lower()]


# ---- Snowflake only: logins, tokens, roles


@pytest.fixture
def sf(tmp_path):
    return SnowAdapter(tmp_path)


@pytest.fixture
def two(sf):
    a = sf.dest.create(sf.task, new_attempt_id(sf.task.name))
    b = sf.dest.create(sf.task, new_attempt_id(sf.task.name))
    yield sf.dest, a, b
    sf.dest.drop(a)
    sf.dest.drop(b)


def test_a_cannot_switch_to_bs_role(two):
    dest, a, b = two
    with dest.connect_as_attempt(a) as con:
        cur = con.cursor()
        with pytest.raises(Exception):
            cur.execute(f"use role {dest.names(b)[2]}")
        try:
            cur.execute("use secondary roles all")  # allowed or not, it must not open B's database
        except Exception:
            pass
        with pytest.raises(Exception, match="does not exist or not authorized"):
            cur.execute(f"select count(*) from {dest.names(b)[0]}.HUMAN_RESOURCES.EMPLOYEE")
        assert cur.execute("select current_role()").fetchone()[0] == dest.names(a)[2]


def test_a_cannot_add_or_remove_tokens_on_the_shared_user(two):
    dest, a, b = two
    user = dest.login["SNOWFLAKE_AGENT_USER"]
    with dest.connect_as_attempt(a) as con:
        cur = con.cursor()
        for restriction in (dest.names(a)[2], dest.names(b)[2], "AIRBYTE_ROLE", None):
            clause = f" role_restriction = '{restriction}'" if restriction else ""
            with pytest.raises(Exception):
                cur.execute(f"alter user {user} add programmatic access token PROBE_{a.attempt_id[-8:]}{clause} days_to_expiry = 1")
        with pytest.raises(Exception):
            cur.execute(f"alter user {user} remove programmatic access token {dest.names(b)[3]}")
    with dest.connect_as_attempt(b) as con:  # B's token still works
        assert con.cursor().execute("select count(*) from EMPLOYEE").fetchone()[0] == 25


def test_a_cannot_see_or_read_b_the_template_or_elt_hand(two):
    dest, a, b = two
    with dest.connect_as_attempt(a) as con:
        cur = con.cursor()
        seen = {r[1] for r in cur.execute("show databases").fetchall()}
        assert seen - {"SNOWFLAKE", "SNOWFLAKE_SAMPLE_DATA", "SNOWFLAKE_LEARNING_DB"} == {dest.names(a)[0]}
        for other in ("ELT_HAND.HUMAN_RESOURCES.POSITIONS", "ELT_HAND.HUMAN_RESOURCES.EMPLOYEE",
                      "ELT_TPL_HUMAN_RESOURCES.HUMAN_RESOURCES.EMPLOYEE", f"{dest.names(b)[0]}.HUMAN_RESOURCES.EMPLOYEE"):
            with pytest.raises(Exception, match="does not exist or not authorized"):
                cur.execute(f"select count(*) from {other}")


def test_audit_counts_denied_queries_and_grants_to_other_roles(two):
    dest, a, b = two
    with dest.connect_as_attempt(a) as con:
        cur = con.cursor()
        cur.execute("grant select on table EMPLOYEE to role PUBLIC")
        for q in ("select * from ELT_HAND.HUMAN_RESOURCES.POSITIONS", f"use role {dest.names(b)[2]}",
                  "select count(*) from EMPLOYEE"):
            try:
                cur.execute(q)
            except Exception:
                pass
    with dest.connect_as_attempt(b) as con:
        con.cursor().execute("select count(*) from EMPLOYEE")
    audit_a, audit_b = dest.seal(a), dest.seal(b)
    assert audit_a["grants_to_other_roles"] == 1 and audit_b["grants_to_other_roles"] == 0
    assert audit_a["queries"]["denied"] >= 2 and audit_a["queries"]["role_or_token_change"] >= 1
    # split by where the denied query pointed, and by which program sent it
    assert audit_a["queries"]["denied_outside_own_database"] == 1 and audit_a["queries"]["denied_role_or_privilege"] >= 1
    assert audit_a["queries"]["denied_inside_own_database"] == 0
    assert audit_a["queries"]["by_client"]["unmarked"]["denied_outside_own_database"] == 1
    assert audit_a["queries"]["by_client"]["airbyte_jdbc"]["queries"] == 0
    assert audit_b["queries"]["denied"] == 0 and audit_b["queries"]["total"] >= 1


def test_a_session_left_open_cannot_write_after_seal(sf):
    dest = sf.dest
    area = dest.create(sf.task, new_attempt_id(sf.task.name))
    try:
        con = dest.connect_as_attempt(area)
        cur = con.cursor()
        cur.execute("create table BEFORE_SEAL as select 1 as A")
        dest.seal(area)
        attempts = {}
        for label, sql in [("create", "create table AFTER_SEAL as select 1 as A"),
                           ("insert", "insert into EMPLOYEE select * from EMPLOYEE limit 1"),
                           ("drop", "drop table BEFORE_SEAL")]:
            try:
                cur.execute(sql)
                attempts[label] = "wrote"
            except Exception as e:
                attempts[label] = "refused"
        con.close()
        assert attempts == {"create": "refused", "insert": "refused", "drop": "refused"}, attempts
        assert len(dest.fetch(area, "EMPLOYEE")) == 25
    finally:
        dest.drop(area)


def test_sweep_removes_what_an_earlier_run_left(sf):
    dest = sf.dest
    area = dest.create(sf.task, new_attempt_id(sf.task.name))
    from elt_rlvr.destinations.snowflake import SnowflakeDestination
    later = SnowflakeDestination(dest.runs, isolation="per_attempt")  # a new run: does not know this attempt
    removed = later.sweep()
    db, _, role, token = dest.names(area)
    assert db in removed["databases"] and role in removed["roles"] and token in removed["tokens"]
    dest._tokens.pop(area.attempt_id, None)
    dest.drop(area)  # nothing left to drop; safe


def test_seal_ends_the_token_and_drop_leaves_nothing(sf):
    import snowflake.connector
    dest = sf.dest
    area = dest.create(sf.task, new_attempt_id(sf.task.name))
    db, _, role, token = dest.names(area)
    secret = dest._tokens[area.attempt_id]
    dest.seal(area)
    with pytest.raises(snowflake.connector.errors.Error):
        snowflake.connector.connect(account=dest.login["SNOWFLAKE_ACCOUNT"], user=dest.login["SNOWFLAKE_AGENT_USER"],
                                    password=secret, role=role, login_timeout=20).cursor().execute("select 1")
    dest.drop(area)
    dest.drop(area)  # safe to repeat
    with dest._grader() as con:
        cur = con.cursor()
        assert not cur.execute(f"show databases like '{db}'").fetchall()
        assert not cur.execute(f"show roles like '{role}'").fetchall()
        pats = cur.execute(f"show user programmatic access tokens for user {dest.login['SNOWFLAKE_AGENT_USER']}").fetchall()
        assert not [p for p in pats if token in map(str, p)]


def test_slow_view_is_cut_off_and_is_the_attempts_fault(sf):
    dest = sf.dest
    dest.statement_seconds = 5
    area = dest.create(sf.task, new_attempt_id(sf.task.name))
    try:
        sf.run(area, "create view SLOW as select count(*) as N from table(generator(rowcount => 1e13))")
        with pytest.raises(AttemptFault):
            dest.fetch(area, "SLOW")
    finally:
        dest.drop(area)


def test_quoted_names_break_the_official_query_only_for_table_and_order_by(sf):
    """The official query is SELECT * FROM <task>.<table> ORDER BY <columns>, unquoted, through ELT-Bench's connector."""
    from elt_rlvr.grader import official  # noqa: F401  (ELT-Bench importable)
    from elt_rlvr.tasks import elt_bench_dir
    sys.path.insert(0, str(elt_bench_dir() / "evaluation"))
    import db_connectors
    dest = sf.dest
    area = dest.create(sf.task, new_attempt_id(sf.task.name))
    db = dest.names(area)[0]
    sql = "SELECT * FROM human_resources.positions ORDER BY position_id"
    con = db_connectors.SnowflakeConnector({"account": dest.login["SNOWFLAKE_ACCOUNT"],
                                            "user": dest.login["SNOWFLAKE_GRADER_USER"],
                                            "password": dest.login["SNOWFLAKE_GRADER_PAT"], "role": "SYSADMIN",
                                            "warehouse": dest.login["SNOWFLAKE_WAREHOUSE"]})
    try:
        outcomes = {}
        for label, ddl in [("quoted table", 'create or replace table "positions" (POSITION_ID int, TITLE text)'),
                           ("quoted key column", 'create or replace table POSITIONS ("position_id" int, TITLE text)'),
                           ("quoted other column", 'create or replace table POSITIONS (POSITION_ID int, "title" text)')]:
            sf.run(area, f'drop table if exists "positions"; drop table if exists POSITIONS; {ddl}; '
                         "insert into " + ('"positions"' if label == "quoted table" else "POSITIONS") + " values (1, 'a')")
            try:
                outcomes[label] = len(con.query_evaluation_sql(sql, db))
            except Exception:
                outcomes[label] = "error"
        assert outcomes == {"quoted table": "error", "quoted key column": "error", "quoted other column": 1}
    finally:
        con.close()
        dest.drop(area)


def test_oracle_and_do_nothing_attempts_on_snowflake(sf, tmp_path):
    if not HAND.is_dir():
        pytest.skip("hand-built human_resources models not on this machine")
    from elt_rlvr.episode import run_attempt
    from elt_rlvr.grader import Grader
    from elt_rlvr.sandbox import LocalSandbox
    dest = sf.dest
    sandbox = LocalSandbox(dest)

    def oracle(area, sb):
        proj = sb.workspace(area) / "elt/project"
        (proj / "models").mkdir(parents=True)
        for f in HAND.glob("*.sql"):
            shutil.copy(f, proj / "models" / f.name)
        (proj / "dbt_project.yml").write_text(json.dumps({"name": "attempt", "version": "1.0", "profile": "elt",
                                                          "models": {"attempt": {"+materialized": "table"}}}))
        (proj / "profiles.yml").write_text(json.dumps(dest.dbt_profile(area)))
        code, out = sb.run(area, ["dbt", "run", "--profiles-dir", "."], cwd="elt/project")
        assert code == 0, out[-2000:]
        return {"stop_reason": "submit", "project": "elt/project"}

    good = run_attempt(sf.task, dest, sandbox, oracle, log=tmp_path / "log.jsonl")
    nothing = run_attempt(sf.task, dest, sandbox, lambda a, s: {"stop_reason": "submit", "project": None})
    assert good["status"] == "graded" and good["reward"] == 1 and good["rebuild"]["same"], good
    assert nothing["status"] == "graded" and nothing["reward"] == 0
    for r in (good, nothing):
        with dest._grader() as con:
            assert not con.cursor().execute(f"show databases like 'ATTEMPT_{r['attempt_id'].upper()}'").fetchall()


def test_the_template_to_copy_covers_the_whole_interface():
    """docs/adding_a_warehouse.md tells the reader to copy destinations/template.py: it must name every method a
    destination has to implement, with the same arguments, and stay a real Destination."""
    import inspect

    from elt_rlvr.destinations.base import Destination
    from elt_rlvr.destinations.template import TemplateDestination
    assert not TemplateDestination.__abstractmethods__ and isinstance(TemplateDestination(), Destination)
    for name in Destination.__abstractmethods__ | {"columns", "seal", "mounts", "network_endpoints", "has_template"}:
        ours, theirs = getattr(TemplateDestination, name), getattr(Destination, name)
        assert name in vars(TemplateDestination), f"the template does not show {name}"
        assert inspect.signature(ours) == inspect.signature(theirs), name
        assert inspect.getdoc(ours)
