"""Shared mode on an account that takes passwords: from ELT-Bench's stock credentials to a graded attempt.

Our own Snowflake account refuses password logins, so the live shared-mode tests (test_shared_mode.py) run with a
token in the password field. This test replaces the Snowflake connector with a stand-in account that accepts ONLY a
user name with its password, and refuses a key pair, a token parameter or any other way in. It then walks the whole
path: the grader login from setup/destination/snowflake_credential.json, the agent login from the task's config.yaml
(`Snowflake@123`, ELT-Bench's stock value), ELT-Bench's own prepare_destination, the attempt's files, the attempt's
own connection, sealing, grading, the drop.

What it shows: no step of shared mode needs a token, a key pair or a role of ours, and every connection is opened
with a user name and a password. What it cannot show: that a real password account answers the same SQL the same
way. The stand-in answers only the statements shared mode sends and fails on any other.
Credential-free. Needs the ELT-Bench clone (for its prepare_destination).
"""

import copy
import dataclasses
import json
import re
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
import yaml

from elt_rlvr import snowflake_login
from elt_rlvr.destinations.base import DestinationDown
from elt_rlvr.episode import run_attempt
from elt_rlvr.sandbox import LocalSandbox
from elt_rlvr.tasks import REPO, elt_bench_dir, load_local_task

GRADER = {"account": "ORG-ACCT", "user": "ADMIN", "password": "stock-grader-password", "role": "SYSADMIN",
          "warehouse": "AIRBYTE_WAREHOUSE"}
AGENT = {"username": "AIRBYTE_USER", "password": "Snowflake@123", "role": "AIRBYTE_ROLE", "warehouse": "AIRBYTE_WAREHOUSE"}
TASK_CONFIG = yaml.safe_dump({"snowflake": {"config": {"database": "wall_fasteners", "schema": "AIRBYTE_SCHEMA", **AGENT}}})
NOT_A_PASSWORD = {"private_key_file", "private_key", "private_key_file_pwd", "authenticator", "token", "passcode"}
OURS_ONLY = re.compile(r"programmatic access token|create role|drop role|use role|secondary roles|alter user|grant role", re.I)


class Refused(Exception):
    errno, msg = 250001, "Incorrect username or password was specified."


class SqlError(Refused):
    pass


def _name(text: str) -> str:
    return text.replace('"', "").upper()


class Account:
    """A Snowflake account as shared mode sees it: user names with passwords, databases of schemas of tables."""

    def __init__(self, logins: dict[str, str]):
        self.logins, self.connections, self.statements, self.grants = logins, [], [], []
        self.databases: dict[str, dict[str, dict[str, pd.DataFrame]]] = {}

    def connect(self, **given):
        self.connections.append(dict(given))
        if NOT_A_PASSWORD & set(given) or not given.get("password") or self.logins.get(given.get("user")) != given["password"]:
            raise Refused(Refused.msg)
        return Connection(self, given)

    def table(self, database: str, schema: str, table: str) -> pd.DataFrame:
        try:
            return self.databases[_name(database)][_name(schema)][_name(table)]
        except KeyError:
            raise SqlError(f"Object '{database}.{schema}.{table}' does not exist or not authorized.") from None


class Connection:
    def __init__(self, account: Account, given: dict):
        self.account, self.given = account, given

    def cursor(self):
        return Cursor(self)

    def close(self):
        pass

    def put(self, database: str, schema: str, table: str, frame: pd.DataFrame) -> None:
        """What the attempt's own SQL would leave: a table in its database, made over its own connection."""
        self.account.databases[_name(database)].setdefault(_name(schema), {})[_name(table)] = frame

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


THREE = r'("?[\w$]+"?)\.("?[\w$]+"?)\.("?[\w$]+"?)'


class Cursor:
    def __init__(self, connection: Connection):
        self.connection, self.account = connection, connection.account
        self.rows, self.description = [], []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def fetchall(self):
        return list(self.rows)

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchmany(self, n):
        return list(self.rows[:n])

    def execute(self, sql: str):
        a, text = self.account, " ".join(sql.split())
        a.statements.append((self.connection.given["user"], text))
        self.rows, self.description = [], []
        if OURS_ONLY.search(text):
            raise SqlError(f"shared mode sent a statement only per_attempt may send: {text[:80]}")
        find = lambda pattern: re.fullmatch(pattern, text, re.I)
        if find(r"select current_role\(\), current_warehouse\(\)"):
            self.rows = [(self.connection.given.get("role"), self.connection.given.get("warehouse"))]
        elif find(r"select current_timestamp\(\)::string"):
            self.rows = [("2026-12-04 00:00:00.000 +0000",)]
        elif m := find(rf"select count\(\*\) from {THREE}"):
            self.rows = [(len(a.table(*m.groups())),)]
        elif m := find(r"show databases like '([^']+)'"):
            self.rows = [("2026-12-04", name) for name in a.databases if name == m.group(1).replace("\\_", "_")]
        elif m := find(r'create database if not exists ("?[\w$]+"?)'):
            a.databases.setdefault(_name(m.group(1)), {})
        elif m := find(r'drop schema if exists ("?[\w$]+"?)\.("?[\w$]+"?) cascade'):
            a.databases[_name(m.group(1))].pop(_name(m.group(2)), None)
        elif m := find(r'show tables in database ("?[\w$]+"?)'):
            self.rows = [("2026-12-04", t, m.group(1), s) for s, tables in a.databases[_name(m.group(1))].items() for t in tables]
        elif m := find(r'create schema ("?[\w$]+"?)\.("?[\w$]+"?) clone ("?[\w$]+"?)\.("?[\w$]+"?)'):
            db, schema, source, source_schema = map(_name, m.groups())
            a.databases[db][schema] = copy.deepcopy(a.databases[source][source_schema])
        elif m := find(r'create schema ("?[\w$]+"?)\.("?[\w$]+"?)'):
            a.databases[_name(m.group(1))][_name(m.group(2))] = {}
        elif find(r"grant (usage|ownership)\b.* to role .*"):
            a.grants.append(text)
        elif find(r'show grants on database "?[\w$]+"?') or "information_schema.object_privileges" in text.lower():
            self.rows = []
        elif "query_history_by_user" in text.lower():
            self.rows = []  # nothing ran through this stand-in but our own statements
        elif m := find(r'select table_schema, table_name, table_type from ("?[\w$]+"?)\.information_schema\.tables where .*'):
            self.rows = [(s, t, "BASE TABLE") for s, tables in a.databases[_name(m.group(1))].items() for t in tables]
        elif m := find(r"select column_name, data_type, .* from (\"?[\w$]+\"?)\.information_schema\.columns where "
                       r"table_schema = '([^']+)' and table_name = '([^']+)' order by ordinal_position"):
            frame = a.table(*m.groups())
            self.rows = [(c, str(frame[c].dtype), None, None, None) for c in frame.columns]
        elif m := find(r"select table_name, column_name from (\"?[\w$]+\"?)\.information_schema\.columns where "
                       r"table_schema = '([^']+)' order by ordinal_position"):
            tables = a.databases[_name(m.group(1))].get(m.group(2), {})
            self.rows = [(t, c) for t, frame in tables.items() for c in frame.columns]
        elif m := find(rf"select count\(\*\), hash_agg\(\*\) from {THREE}"):
            frame = a.table(*m.groups())
            self.rows = [(len(frame), int(pd.util.hash_pandas_object(frame.astype(str), index=False).sum()))]
        elif m := find(rf"select \* from {THREE}"):
            frame = a.table(*m.groups())
            self.description = [(c,) for c in frame.columns]
            self.rows = [tuple(None if pd.isna(v) else v for v in row) for row in frame.astype(object).itertuples(index=False)]
        elif m := find(r'drop database if exists ("?[\w$]+"?)'):
            a.databases.pop(_name(m.group(1)), None)
        else:
            raise AssertionError(f"the stand-in account does not know this statement: {text[:200]}")
        return self


def source_tables() -> dict[str, pd.DataFrame]:
    data = REPO / "tasks/wall_fasteners/source_data"
    return {p.stem.upper(): pd.read_csv(p).rename(columns=str.upper) for p in sorted(data.glob("*.csv"))}


def solution_tables() -> dict[str, pd.DataFrame]:
    """The two target tables, built by running the task's solution on its source data (DuckDB, in memory)."""
    sys.path.insert(0, str(REPO / "scripts" / "checks"))
    import wf_common
    con = wf_common.load()
    return {m.upper(): con.execute(wf_common.solution(m)).df().rename(columns=str.upper) for m in wf_common.MODELS}


@pytest.fixture
def account(tmp_path, monkeypatch):
    """A password-only account in place of the Snowflake connector, and a stock ELT-Bench credential file."""
    if not (elt_bench_dir() / "agents/common/warehouse.py").is_file():
        pytest.skip("ELT-Bench clone not available (its prepare_destination is part of the path)")
    pytest.importorskip("duckdb")
    made = Account({GRADER["user"]: GRADER["password"], AGENT["username"]: AGENT["password"]})
    made.databases["ELT_TPL_WALL_FASTENERS"] = {"WALL_FASTENERS": source_tables()}
    errors = types.ModuleType("snowflake.connector.errors")
    errors.Error, errors.ProgrammingError, errors.DatabaseError = Refused, SqlError, Refused
    connector = types.ModuleType("snowflake.connector")
    connector.connect, connector.errors = made.connect, errors
    package = types.ModuleType("snowflake")
    package.connector = connector
    for name, module in (("snowflake", package), ("snowflake.connector", connector), ("snowflake.connector.errors", errors)):
        monkeypatch.setitem(sys.modules, name, module)
    import time
    monkeypatch.setattr(time, "sleep", lambda seconds: None)  # the query-history wait
    stock = tmp_path / "elt_bench"
    (stock / "setup/destination").mkdir(parents=True)
    (stock / snowflake_login.STOCK_CREDENTIAL).write_text(json.dumps(GRADER))
    made.stock = stock
    return made


def shared(account, tmp_path, **more):
    from elt_rlvr.destinations.snowflake import SnowflakeDestination
    task = dataclasses.replace(load_local_task("wall_fasteners"),
                               agent_files={**load_local_task("wall_fasteners").agent_files, "config.yaml": TASK_CONFIG.encode()})
    dest = SnowflakeDestination(tmp_path / "runs", isolation="shared", login=snowflake_login.load_stock(account.stock), **more)
    return task, dest


def oracle(dest, seen):
    def act(area, sandbox):
        workspace = sandbox.workspace(area)
        seen["config"] = yaml.safe_load((workspace / "config.yaml").read_text())["snowflake"]["config"]
        seen["profile"] = dest.dbt_profile(area)["elt"]["outputs"]["dev"]
        seen["database"] = area.database
        connection = dest.connect_as_attempt(area)  # as the attempt logs in: the login written into its config.yaml
        for table, frame in solution_tables().items():
            connection.put(area.database, "WALL_FASTENERS", table, frame)
        connection.close()
        return {"stop_reason": "submit", "project": None, "commands": []}
    return act


def test_shared_mode_with_stock_passwords_from_the_credential_files_to_a_graded_attempt(account, tmp_path):
    task, dest = shared(account, tmp_path)
    seen = {}
    report = run_attempt(task, dest, LocalSandbox(dest), oracle(dest, seen), rebuild=False)
    assert report["status"] == "graded", report.get("invalid_reason")
    assert report["reward"] == 1 and report["isolation"] == "shared" and not report["gated"]
    assert all(t["match"] for t in report["tables"].values()) and set(report["tables"]) == set(task.models)
    assert report["audit"]["isolation"] == "shared" and report["audit"]["access_ended"] is False
    # what the attempt was handed: the stock agent login, in its own database
    assert seen["config"] == {"account": "ORG-ACCT", "database": seen["database"], "schema": "WALL_FASTENERS",
                              "role": "AIRBYTE_ROLE", "username": "AIRBYTE_USER", "password": "Snowflake@123",
                              "warehouse": "AIRBYTE_WAREHOUSE"}
    assert seen["profile"]["password"] == "Snowflake@123" and seen["profile"]["user"] == "AIRBYTE_USER"
    assert seen["database"].startswith("ATTEMPT_WALL_FASTENERS_")
    # every connection was a user name with its password: the grader's (ours and ELT-Bench's prepare_destination) and
    # the attempt's. No key pair, no token parameter, no other authenticator.
    assert account.connections and all(not NOT_A_PASSWORD & set(c) for c in account.connections)
    assert {(c["user"], c["password"]) for c in account.connections} == {
        ("ADMIN", "stock-grader-password"), ("AIRBYTE_USER", "Snowflake@123")}
    assert all(c["account"] == "ORG-ACCT" for c in account.connections)
    # nothing of per_attempt was sent: no role, no token, no change to a user
    sent = [text for _, text in account.statements]
    assert not [s for s in sent if OURS_ONLY.search(s)]
    assert any(s.upper().startswith("CREATE SCHEMA") and "CLONE" in s.upper() for s in sent)  # ELT-Bench's own setup ran
    assert any("TO ROLE \"AIRBYTE_ROLE\"" in s.upper() or "TO ROLE AIRBYTE_ROLE" in s.upper() for s in account.grants)
    # the attempt's database is gone, the template is not; the kept files do not hold either password
    assert list(account.databases) == ["ELT_TPL_WALL_FASTENERS"]
    kept = b"".join(p.read_bytes() for p in (tmp_path / "runs").rglob("*") if p.is_file())
    assert b"Snowflake@123" not in kept and b"stock-grader-password" not in kept


def test_a_do_nothing_attempt_on_the_password_account_scores_zero(account, tmp_path):
    task, dest = shared(account, tmp_path)
    report = run_attempt(task, dest, LocalSandbox(dest), lambda area, sandbox: {"stop_reason": "submit", "project": None},
                         rebuild=False)
    assert report["status"] == "graded" and report["reward"] == 0
    assert list(account.databases) == ["ELT_TPL_WALL_FASTENERS"]


def test_a_refused_password_makes_the_attempt_invalid_not_zero(account, tmp_path):
    """The account does not take the grader's password (as ours does not): our failure, so the attempt is invalid."""
    account.logins["ADMIN"] = "something else"
    task, dest = shared(account, tmp_path)
    report = run_attempt(task, dest, LocalSandbox(dest), oracle(dest, {}), rebuild=False)
    assert report["status"] == "invalid" and report["reward"] is None
    assert "cannot connect as the grader" in report["invalid_reason"]
    assert "stock-grader-password" not in json.dumps(report)


def test_a_token_named_by_agent_password_key_replaces_the_stock_agent_password(account, tmp_path, monkeypatch):
    """What our live shared-mode tests do on an account that refuses passwords: the same path, with a token in the
    password field of the agent login. The grader login is still the credential file's."""
    monkeypatch.setenv("STAND_IN_AGENT_TOKEN", "a-token-in-the-password-field")
    account.logins["AIRBYTE_USER"] = "a-token-in-the-password-field"
    task, dest = shared(account, tmp_path, agent_password_key="STAND_IN_AGENT_TOKEN")
    seen = {}
    report = run_attempt(task, dest, LocalSandbox(dest), oracle(dest, seen), rebuild=False)
    assert report["status"] == "graded" and report["reward"] == 1
    assert seen["config"]["password"] == "a-token-in-the-password-field"
    assert all(not NOT_A_PASSWORD & set(c) for c in account.connections)  # still the password field, nothing else
    with pytest.raises(DestinationDown, match="no such value"):
        shared(account, tmp_path, agent_password_key="NOT_SET_ANYWHERE")
