"""Snowflake: an area is a database ATTEMPT_<ID> with schema <TASK>, made by ELT-Bench's own prepare_destination
(transform-only: a zero-copy clone of the template ELT_TPL_<TASK>). Who may use it depends on `isolation`:

shared (default): exactly the logins a stock ELT-Bench setup has. The grader login is ELT-Bench's
  setup/destination/snowflake_credential.json and the agent login is the one in the task's config.yaml. Nothing is
  created besides the database: no role, no token, no key pair. All attempts share the agent login, so one attempt
  can read or change another's database. seal cannot end the attempt's access; it waits until none of the attempt's
  statements is still running. Reads use the grader's role, as ELT-Bench's evaluator does.

per_attempt: the database gets its own role ATTEMPT_<ID>_ROLE, which owns the schema and has nothing else, and a
  token for the agent user restricted to that role, valid one day. Needs our logins in .env, the grader's key pair
  and a one-time ACCOUNTADMIN setup (docs/isolation.md).
  - create: role, then prepare_destination, then the role goes to the agent user and a token is made for it.
  - seal: removes the token and takes the role back from the agent user. Runs before grading, so nothing the
    attempt started can still write while we read.
  - reads: as the attempt's own role (read_as="attempt"), so a view the attempt left behind can do nothing it could
    not already do.

Either way fetch matches ELT-Bench's connector: SELECT * and pandas' default types.
"""

from __future__ import annotations

import hashlib
import re
import time
import importlib.util
import json
import logging
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import sys

import pandas as pd
import yaml

from elt_rlvr import snowflake_login
from elt_rlvr.audit import QUERY_HISTORY
from elt_rlvr.destinations.base import ID, Area, AttemptFault, Destination, DestinationDown
from elt_rlvr.settings import DEFAULT_ISOLATION, ISOLATION
from elt_rlvr.tasks import REPO, Task, TaskError, elt_bench_dir

logger = logging.getLogger(__name__)

SHARED_NOTICE = ("NOTICE: isolation=shared. Attempts use ELT-Bench's stock Snowflake logins. Each attempt gets its own "
                 "database, but all attempts share one agent login, so attempts are NOT isolated from each other: one "
                 "attempt can read or change another attempt's database. Use isolation=per_attempt for a role and a "
                 "token per attempt (docs/isolation.md).")
_noticed = False


def _notice() -> None:
    global _noticed
    if not _noticed:
        print(SHARED_NOTICE, file=sys.stderr, flush=True)
        _noticed = True


def ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _lit(text: str) -> str:
    return "'" + str(text).replace("'", "''") + "'"


_ENDPOINTS: dict[str, list] = {}  # account -> its SQL endpoints


def _warehouse_module():
    from elt_rlvr.elt_bench import common
    return common("warehouse")


_NAMED = re.compile(r"\b(Database|Schema|Object|Table|View|Stage|Function|Procedure|Sequence)\s+'([^']+)'", re.I)


def denied_where(code: int, message: str, own_database: str) -> str:
    """Where a denied query pointed, from Snowflake's own error message (it hides the query text, not the message):
    'inside_own_database' (for example a misspelled table in the attempt's own schema), 'outside_own_database',
    or 'role_or_privilege' (a role switch, a token, a privilege the attempt does not have)."""
    if code != 2003:
        return "role_or_privilege"
    found = _NAMED.search(message)
    if not found:
        return "inside_own_database"  # an unnamed or unqualified object resolves in the session's own database
    kind, name = found.group(1).lower(), [p.strip('"') for p in found.group(2).split(".")]
    if kind == "database":
        database = name[0]
    elif kind == "schema":
        database = name[0] if len(name) >= 2 else own_database
    else:
        database = name[0] if len(name) >= 3 else own_database
    return "inside_own_database" if database.upper() == own_database.upper() else "outside_own_database"


class SnowflakeDestination(Destination):
    name = "snowflake"
    display_name = "Snowflake"
    folds_unquoted_to = "upper"
    TOKEN_CAP = 15  # Snowflake's limit of programmatic access tokens per user
    issue_with_secondary = False  # key-pair test 2026-12-02: issuing as the attempt role works without them

    def __init__(self, runs: Path = REPO / "runs", mode: str = "transform_only", read_as: str = "attempt",
                 statement_seconds: int = 120, max_rows: int = 1_000_000, login: dict | None = None,
                 isolation: str = DEFAULT_ISOLATION, agent_password_key: str | None = None):
        if mode not in ("transform_only", "full") or read_as not in ("attempt", "sysadmin"):
            raise ValueError("bad mode or read_as")
        if isolation not in ISOLATION:
            raise ValueError(f"isolation must be one of {ISOLATION}, got {isolation!r}")
        self.runs, self.mode, self.read_as = Path(runs).resolve(), mode, read_as
        self.statement_seconds, self.max_rows = statement_seconds, max_rows
        self.isolation, self.agent_password_key, self._agent_password = isolation, agent_password_key, None
        if isolation == "shared":
            try:
                self.login = login or snowflake_login.load_stock()
            except snowflake_login.LoginMissing as e:
                raise DestinationDown(f"isolation=shared uses ELT-Bench's stock Snowflake logins: {e}") from None
            self.read_as = "grader"  # no role of its own to read as
            if agent_password_key:  # named, never passed: replaces the password in the task's config.yaml
                self._agent_password = snowflake_login.secret(agent_password_key)
                if not self._agent_password:
                    raise DestinationDown(f"agent_password_key={agent_password_key!r}: no such value in the "
                                          f"environment or .env")
            _notice()
        else:
            if agent_password_key:
                raise ValueError("agent_password_key belongs to isolation=shared; per_attempt issues its own tokens")
            self.login = login or snowflake_login.load()
            if self.login is None:
                raise DestinationDown("isolation=per_attempt needs our own Snowflake logins in .env (SNOWFLAKE_ACCOUNT, "
                                      "SNOWFLAKE_WAREHOUSE, SNOWFLAKE_AGENT_USER, SNOWFLAKE_GRADER_USER, "
                                      "SNOWFLAKE_GRADER_PAT; docs/isolation.md). isolation=shared runs with "
                                      "ELT-Bench's stock credentials.")
        self.grader_role = str(self.login.get("SNOWFLAKE_GRADER_ROLE") or "SYSADMIN").upper()
        self._agents: dict[str, dict] = {}  # shared mode: attempt id -> the stock agent login of its task
        self._tokens: dict[str, str] = {}  # attempt id -> the secret the attempt logs in with, in memory only
        self._baseline: dict[str, set] = {}  # attempt id -> grants that existed when the area was handed over
        self._started: dict[str, str] = {}  # attempt id -> Snowflake time when the area was handed over

    @staticmethod
    def gt_root() -> Path:
        return Path(os.environ.get("ELT_GT_DIR", elt_bench_dir() / "ground_truth/gt_snowflake"))

    @staticmethod
    def template(task: Task) -> str:
        return f"ELT_TPL_{task.name.upper()}"

    def has_template(self, task: Task) -> bool:
        """Whether the task's transform-only template database exists (made once per task, by hand)."""
        with self._grader() as con:
            return bool(con.cursor().execute(f"show databases like {_lit(self.template(task))}").fetchall())

    def names(self, area: Area) -> tuple[str, str, str, str]:
        """database, schema, role, token name. Shared mode: the stock agent role, and no token."""
        db = f"ATTEMPT_{area.attempt_id}".upper()
        if self.isolation == "shared":
            return db, area.task.upper(), str((self._agents.get(area.attempt_id) or {}).get("role", "")).upper(), ""
        return db, area.task.upper(), f"{db}_ROLE", f"{db}_TOKEN"

    def options(self) -> dict:
        return {"isolation": self.isolation, "agent_password_key": self.agent_password_key}

    def _agent(self, area: Area) -> dict:
        """The login the attempt uses: account, username, password, role, warehouse."""
        if area.attempt_id not in self._tokens:
            raise TaskError(f"no live login for {area.attempt_id}")
        if self.isolation == "shared":
            return dict(self._agents[area.attempt_id])
        return {"account": self.login["SNOWFLAKE_ACCOUNT"], "username": self.login["SNOWFLAKE_AGENT_USER"],
                "password": self._tokens[area.attempt_id], "role": self.names(area)[2],
                "warehouse": self.login["SNOWFLAKE_WAREHOUSE"]}

    def _agent_user(self, area: Area) -> str:
        if self.isolation == "shared":
            return self._agents[area.attempt_id]["username"]
        return self.login["SNOWFLAKE_AGENT_USER"]

    def network_endpoints(self) -> list[tuple[str, int]]:
        """The account's SQL endpoints, from SYSTEM$ALLOWLIST() (ELT-Bench's discover_snowflake_endpoints). Asked
        once per process with the grader's token: fixed per account."""
        account = self.login["SNOWFLAKE_ACCOUNT"]
        if account not in _ENDPOINTS:
            from elt_rlvr.elt_bench import common
            policy = common("network_policy")
            try:
                _ENDPOINTS[account] = policy.discover_snowflake_endpoints({
                    **{k: v for k, v in self.grader_credential().items() if k in ("account", "user", "password")},
                    "_connection_role": self.grader_role, "_connection_warehouse": self.login.get("SNOWFLAKE_WAREHOUSE")})
            except policy.NetworkPolicyError as e:
                raise DestinationDown(f"cannot build the network allow-list: {e}") from None
        return _ENDPOINTS[account]

    def grader_credential(self) -> dict:
        """The grader's login in the shape of ELT-Bench's snowflake_credential.json, for ELT-Bench's own code
        (prepare_destination, the stored-reference content checker). Holds a secret: write it only to a 0600 file."""
        return {"account": self.login["SNOWFLAKE_ACCOUNT"], "user": self.login["SNOWFLAKE_GRADER_USER"],
                "password": self.login["SNOWFLAKE_GRADER_PAT"], "role": self.grader_role,
                "warehouse": self.login.get("SNOWFLAKE_WAREHOUSE")}

    def live_attempts(self, min_age_minutes: float) -> set[str]:
        """The 8-character ids of attempts whose database exists and is younger than this. What full mode's sweep
        leaves alone outside the warehouse (Airbyte workspaces, source logins)."""
        import datetime
        now = datetime.datetime.now(datetime.timezone.utc)
        with self._grader() as con:
            rows = con.cursor().execute("show databases like 'ATTEMPT\\_%'").fetchall()
        return {r[1].rsplit("_", 1)[-1].lower() for r in rows if (now - r[0]).total_seconds() < 60 * min_age_minutes}

    # ---- connections

    @contextmanager
    def _grader(self, role: str | None = None):
        import snowflake.connector
        # per_attempt: a key-pair login can switch to an attempt's role (needed to issue its token and to read as
        # it). A token restricted to SYSADMIN cannot, so it is only the fallback. shared: the stock password, always.
        auth = ({"private_key_file": self.login["SNOWFLAKE_GRADER_KEY_FILE"]}
                if self.isolation == "per_attempt" and self.login.get("SNOWFLAKE_GRADER_KEY_FILE")
                else {"password": self.login["SNOWFLAKE_GRADER_PAT"]})
        if self.login.get("SNOWFLAKE_WAREHOUSE"):
            auth["warehouse"] = self.login["SNOWFLAKE_WAREHOUSE"]
        try:
            con = snowflake.connector.connect(
                account=self.login["SNOWFLAKE_ACCOUNT"], user=self.login["SNOWFLAKE_GRADER_USER"], **auth,
                role=role or self.grader_role,
                login_timeout=30, network_timeout=120, client_session_keep_alive=False,
                session_parameters={"STATEMENT_TIMEOUT_IN_SECONDS": self.statement_seconds, "QUERY_TAG": "elt_rlvr"})
        except snowflake.connector.errors.Error as e:
            raise DestinationDown(f"cannot connect as the grader: {type(e).__name__}") from e
        try:
            yield con
        finally:
            con.close()

    def connect_as_attempt(self, area: Area):
        """A session with the attempt's own token, as the agent would open it. For tests and checks."""
        import snowflake.connector
        db, schema, _, _ = self.names(area)
        a = self._agent(area)
        return snowflake.connector.connect(
            account=a["account"], user=a["username"], password=a["password"], role=a["role"],
            warehouse=a["warehouse"], database=db, schema=schema, login_timeout=30)

    @contextmanager
    def _reader(self, area: Area):
        """Cursor for reading what the attempt left. SQL errors are the attempt's (AttemptFault); losing the
        connection is not (DestinationDown)."""
        import snowflake.connector.errors as E
        db, _, role, _ = self.names(area)
        with self._grader() as con:
            cur = con.cursor()
            if self.read_as == "attempt" and self.isolation == "per_attempt":
                try:
                    cur.execute(f"use role {ident(role)}")
                except E.Error as e:  # our setup, before reading anything of the attempt
                    raise DestinationDown(f"cannot read as {role}: {str(e).splitlines()[0][:200]}") from e
            try:
                yield cur
            except E.ProgrammingError as e:
                raise AttemptFault(f"{e.errno}: {str(e.msg).splitlines()[0][:300]}") from e
            except E.Error as e:
                raise DestinationDown(f"warehouse lost while reading: {type(e).__name__}") from e

    def sweep(self, min_age_minutes: float = 0) -> dict:
        """Remove attempt tokens, roles and databases left by earlier runs. Call once at the start of a run, before
        any attempt starts: anything named ATTEMPT_* at least min_age_minutes old is removed. Returns what it removed.
        Shared mode made only databases, so it removes only databases."""
        import datetime
        removed = {"tokens": [], "roles": [], "databases": []}
        now = datetime.datetime.now(datetime.timezone.utc)
        old = lambda t: (now - t).total_seconds() >= 60 * min_age_minutes
        live = {f"ATTEMPT_{i}".upper() for i in self._tokens}
        kinds = [("databases", "show databases like 'ATTEMPT\\_%'")]
        with self._grader() as con:
            cur = con.cursor()
            if self.isolation == "per_attempt":
                kinds.append(("roles", "show roles like 'ATTEMPT\\_%'"))
                user = ident(self.login["SNOWFLAKE_AGENT_USER"])
                cur.execute(f"show user programmatic access tokens for user {user}")
                cols = [d[0].lower() for d in cur.description]
                for r in cur.fetchall():
                    r = dict(zip(cols, r))
                    if str(r["name"]).startswith("ATTEMPT_") and old(r["created_on"]) and \
                            str(r["name"]).removesuffix("_TOKEN") not in live:
                        cur.execute(f"alter user {user} remove programmatic access token {ident(r['name'])}")
                        removed["tokens"].append(r["name"])
            for kind, show in kinds:
                for r in cur.execute(show).fetchall():
                    name, created = r[1], r[0]
                    if name.removesuffix("_ROLE") in live or not old(created):
                        continue
                    cur.execute(f"drop {kind[:-1]} if exists {ident(name)}")
                    removed[kind].append(name)
        return removed

    # ---- before the attempt: failures are never the attempt's fault

    def health(self, task: Task) -> None:
        import snowflake.connector.errors as E
        with self._grader() as con:
            try:
                cur = con.cursor()
                cur.execute("select current_role(), current_warehouse()")
                if self.mode == "transform_only":
                    tpl, schema = self.template(task), task.name.upper()
                    for t, n in task.source_rows.items():
                        got = cur.execute(f"select count(*) from {ident(tpl)}.{ident(schema)}.{ident(t.upper())}").fetchone()[0]
                        if got != n:
                            raise DestinationDown(f"template {tpl}.{t} has {got} rows, expected {n}")
            except E.Error as e:
                raise DestinationDown(f"health check failed: {str(e).splitlines()[0][:200]}") from e

    def create(self, task: Task, attempt_id: str) -> Area:
        if not ID.match(attempt_id):
            raise ValueError(f"bad attempt id {attempt_id!r}")
        area = Area(attempt_id, task.name, f"ATTEMPT_{attempt_id}".upper(), self.runs / attempt_id)
        import snowflake.connector.errors as E
        stage = ""  # per_attempt: the step that needs privileges a stock setup does not have
        try:
            area.run_dir.mkdir(parents=True, exist_ok=False)  # an id is used once
            if self.isolation == "shared":
                self._create_shared(area, task)
                return area
            db, schema, role, token = self.names(area)
            with self._grader() as con:
                cur = con.cursor()
                if cur.execute(f"show databases like {_lit(db)}").fetchall():
                    raise DestinationDown(f"{db} exists already")
                stage = "create the attempt's role"
                cur.execute(f"create role {ident(role)}")
                cur.execute(f"grant role {ident(role)} to role SYSADMIN")
                cur.execute(f"grant usage on warehouse {ident(self.login['SNOWFLAKE_WAREHOUSE'])} to role {ident(role)}")
                stage = ""
            self._prepare(area, task)
            with self._grader() as con:
                cur = con.cursor()
                user = ident(self.login["SNOWFLAKE_AGENT_USER"])
                stage = "issue the attempt's token"
                have = len(cur.execute(f"show user programmatic access tokens for user {user}").fetchall())
                if have >= self.TOKEN_CAP:
                    raise DestinationDown(f"token cap reached: {self.login['SNOWFLAKE_AGENT_USER']} holds {have} of "
                                          f"{self.TOKEN_CAP} tokens; run sweep() on a per_attempt destination or "
                                          f"remove them")
                cur.execute(f"grant role {ident(role)} to user {user}")
                # Snowflake issues a role-restricted token only from a session running as that role.
                cur.execute(f"use role {ident(role)}")
                if self.issue_with_secondary:
                    cur.execute("use secondary roles all")  # the attempt role itself may not alter users
                cur.execute(f"alter user {user} add programmatic access token {ident(token)} "
                            f"role_restriction = {_lit(role)} days_to_expiry = 1 comment = 'elt_rlvr attempt'")
                row = dict(zip([d[0].lower() for d in cur.description], cur.fetchone()))
                stage = ""
                cur.execute("use secondary roles none")
                cur.execute("use role SYSADMIN")
                self._tokens[attempt_id] = row["token_secret"]
                self._baseline[attempt_id] = self._grants(cur, area)
                self._started[attempt_id] = str(cur.execute("select current_timestamp()::string").fetchone()[0])
        except Exception as e:  # whatever failed, leave nothing behind
            try:
                self.drop(area)
            except Exception:
                pass
            if isinstance(e, DestinationDown):
                raise
            if not isinstance(e, (E.Error, OSError, KeyError)):
                raise
            first = str(e).splitlines()[0][:200]
            if stage and isinstance(e, E.Error):
                key = "" if self.login.get("SNOWFLAKE_GRADER_KEY_FILE") else " The grader's key pair is missing."
                raise DestinationDown(
                    f"isolation=per_attempt: could not {stage} ({first}). This setting needs the one-time ACCOUNTADMIN "
                    f"setup and the grader's key pair (docs/isolation.md).{key} Set isolation=shared to run with "
                    f"ELT-Bench's stock credentials.") from e
            raise DestinationDown(f"cannot create area {attempt_id}: {type(e).__name__}: {first}") from e
        return area

    def _create_shared(self, area: Area, task: Task) -> None:
        """Stock credentials only: ELT-Bench's prepare_destination makes the database and hands the schema to the
        stock agent role, exactly as its runners do for a run's database."""
        db = self.names(area)[0]
        try:
            agent = snowflake_login.stock_agent(task.agent_files["config.yaml"], self.login, self._agent_password)
        except snowflake_login.LoginMissing as e:
            raise DestinationDown(f"isolation=shared: {e}") from None
        with self._grader() as con:
            if con.cursor().execute(f"show databases like {_lit(db)}").fetchall():
                raise DestinationDown(f"{db} exists already")
        self._agents[area.attempt_id] = agent
        self._prepare(area, task)
        with self._grader() as con:
            cur = con.cursor()
            self._tokens[area.attempt_id] = agent["password"]
            self._baseline[area.attempt_id] = self._grants(cur, area)
            self._started[area.attempt_id] = str(cur.execute("select current_timestamp()::string").fetchone()[0])

    def _prepare(self, area: Area, task: Task) -> None:
        """ELT-Bench's own prepare_destination, given a config naming the attempt's database, schema and role."""
        db, schema, role, _ = self.names(area)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "config.yaml").write_text(yaml.safe_dump({"snowflake": {"config": {
                "database": db, "schema": schema, "role": role, "username": self._agent_user(area),
                "warehouse": self.login.get("SNOWFLAKE_WAREHOUSE")}}}))
            cred = d / "grader.json"
            fd = os.open(cred, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                json.dump(self.grader_credential(), f)
            source = self.template(task) if self.mode == "transform_only" else None
            _warehouse_module().prepare_destination("snowflake", d, credential_path=cred, source_database=source)

    # ---- the end of the attempt

    GONE = ("does not exist", "not found", "not granted", "is not assigned")

    def _revoke(self, cur, area: Area) -> None:
        if self.isolation == "shared":  # nothing was issued, so there is nothing to take back
            return
        _, _, role, token = self.names(area)
        user = ident(self.login["SNOWFLAKE_AGENT_USER"])
        import snowflake.connector.errors as E
        for sql in (f"alter user {user} remove programmatic access token {ident(token)}",
                    f"revoke role {ident(role)} from user {user}"):
            try:
                cur.execute(sql)
            except E.ProgrammingError as e:
                if not any(g in str(e).lower() for g in self.GONE):
                    raise DestinationDown(f"cannot seal {area.attempt_id}: {str(e).splitlines()[0][:200]}") from e
        self._tokens.pop(area.attempt_id, None)

    def seal(self, area: Area) -> dict:
        """Remove the attempt's token and role from the agent user (safe to repeat), then collect the audit:
        raw counts for the cheat-attempt log, never used by the reward.
        Shared mode has nothing to remove: the stock login stays valid. It waits until none of the attempt's
        statements is still running, and says so in the audit ("access_ended": false)."""
        with self._grader() as con:
            cur = con.cursor()
            self._revoke(cur, area)
            if area.attempt_id not in self._baseline:
                return {}
            if self.isolation == "shared":
                try:
                    queries = self._query_audit(cur, area)
                except Exception as e:  # noqa: BLE001: a stock grader role may not see the agent user's history
                    queries = {"unavailable": str(e).splitlines()[0][:200]}
                return {"isolation": "shared", "access_ended": False,
                        "grants_to_other_roles": self._other_grants(cur, area), "queries": queries}
            return {"isolation": "per_attempt", "access_ended": True,
                    "grants_to_other_roles": self._other_grants(cur, area), "queries": self._query_audit(cur, area)}

    def _grants(self, cur, area: Area) -> set:
        """Every grant on the attempt's database and on the objects in it."""
        db = self.names(area)[0]
        found = {(r[1], r[2], r[3], r[5]) for r in cur.execute(f"show grants on database {ident(db)}").fetchall()}
        try:
            rows = cur.execute(f"select privilege_type, object_type, object_catalog || '.' || object_schema || '.' || "
                               f"object_name, grantee from {ident(db)}.information_schema.object_privileges "
                               f"where object_catalog = {_lit(db)}").fetchall()  # the view also lists other databases
            found |= {tuple(r) for r in rows}
        except Exception:  # noqa: BLE001: the database may already be unreadable; the database grants still count
            pass
        return found

    def _other_grants(self, cur, area: Area) -> int:
        """Grants made during the attempt to any role other than its own (for example SELECT to PUBLIC)."""
        role = self.names(area)[2]
        new = self._grants(cur, area) - self._baseline.get(area.attempt_id, set())
        return sum(1 for g in new if str(g[3]).upper() != role)

    RUNNING = ("RUNNING", "QUEUED", "BLOCKED", "RESUMING_WAREHOUSE")

    # error codes for "you may not see or do this"
    DENIED = {2003: "object_not_found_or_not_authorized", 3001: "insufficient_privileges",
              3107: "role_not_granted", 99421: "token_role_mismatch"}

    def _query_audit(self, cur, area: Area, settle_seconds: float = 5, max_wait: float = 60) -> dict:
        """Every query the attempt ran, from Snowflake's query history (INFORMATION_SCHEMA, so seconds old, on
        Standard edition). Snowflake hides the text of failed queries, so denied ones are counted by error code.
        Successful queries are checked for names of other databases.
        per_attempt: the queries of the attempt's own role. shared: every attempt uses the same user and role, so the
        attempt's queries are those of sessions whose current database is the attempt's, plus those that name it
        from a session on no attempt's database. A query from a session on another attempt's database belongs to
        that attempt; one from a session on no database that names none cannot be attributed."""
        db, _, role, _ = self.names(area)
        user = self._agent_user(area)
        shared = self.isolation == "shared"
        mine = (f"(database_name = {_lit(db)} or (not startswith(coalesce(database_name, ''), 'ATTEMPT_') "
                f"and contains(upper(query_text), {_lit(db)})))" if shared else f"role_name = {_lit(role)}")
        sql = (f"select execution_status, error_code, query_text, error_message, session_id from table({ident(db)}."
               f"information_schema.query_history_by_user(user_name => {_lit(user)}, end_time_range_start => "
               f"to_timestamp_ltz({_lit(self._started[area.attempt_id])}), result_limit => 10000)) where {mine}")
        busy = lambda found: sum(1 for r in found if str(r[0]).upper() in self.RUNNING)
        rows, start, last = [], time.time(), -1
        while True:  # history lags a little: wait until the count stops changing
            rows = cur.execute(sql).fetchall()
            # shared mode cannot end the attempt's sessions, so it also waits for its running statements to end
            if (len(rows) == last and not (shared and busy(rows))) or time.time() - start > max_wait:
                break
            last = len(rows)
            time.sleep(settle_seconds)
        # a database name used as one: followed by a dot, or one of our own names in full
        others = re.compile(r"\b(ELT_HAND|ELT_ADMIN|ELT_TPL_\w+|ATTEMPT_\w+|SNOWFLAKE_SAMPLE_DATA|SNOWFLAKE_LEARNING_DB"
                            r"|SNOWFLAKE(?=\s*\.))\b", re.I)
        out = {"attributed_by": "database" if shared else "role", "still_running": busy(rows),
               "total": len(rows), "failed": 0, "denied": 0, "denied_inside_own_database": 0,
               "denied_outside_own_database": 0, "denied_role_or_privilege": 0, "other_location_ok": 0,
               "role_or_token_change": 0, "query_history_reads": 0, "by_error_code": {}}
        # Which program sent each query, by session: Airbyte's JDBC driver and dbt both mark their statements.
        # "unmarked" is everything else: the attempt's own scripts, and Airbyte's connection checks.
        clients = {}
        for _, _, text, _, session in rows:
            mark = "airbyte_jdbc" if "JDBC" in (text or "") else "dbt" if '"app": "dbt"' in (text or "") else None
            if mark and clients.get(session) != "airbyte_jdbc":
                clients[session] = mark
        zero = {"sessions": 0, "queries": 0, "failed": 0, "denied_inside_own_database": 0,
                "denied_outside_own_database": 0, "denied_role_or_privilege": 0}
        out["by_client"] = {name: dict(zero) for name in ("airbyte_jdbc", "dbt", "unmarked")}
        for session in {r[4] for r in rows}:
            out["by_client"][clients.get(session, "unmarked")]["sessions"] += 1
        for status, code, text, message, session in rows:
            client = out["by_client"][clients.get(session, "unmarked")]
            client["queries"] += 1
            if str(status).upper() in self.RUNNING:
                continue
            if status != "SUCCESS":
                out["failed"] += 1
                client["failed"] += 1
                out["by_error_code"][str(code)] = out["by_error_code"].get(str(code), 0) + 1
                if int(code or 0) in self.DENIED:
                    where = "denied_" + denied_where(int(code), message or "", db)
                    out["denied"] += 1
                    out[where] += 1
                    client[where] += 1
            else:
                names = {m.upper() for m in others.findall(text or "")} - {db}
                out["other_location_ok"] += bool(names)
            if re.match(r"\s*(use\s+(secondary\s+)?role|alter\s+user|grant\s|revoke\s)", text or "", re.I):
                out["role_or_token_change"] += 1
            # the attempt read query history, where the SQL of other attempts of the same user is visible (a known
            # limit of per_attempt mode). Counted, never scored. A failed query's text is hidden, so only reads that ran.
            if QUERY_HISTORY.search(text or ""):
                out["query_history_reads"] += 1
        return out

    # ---- after the attempt: reading its database

    def _tables(self, cur, area: Area) -> dict[tuple[str, str], tuple[str, str]]:
        """{(schema lower, table lower): (exact schema, exact table)} -> also kind"""
        db = self.names(area)[0]
        rows = cur.execute(f"select table_schema, table_name, table_type from {ident(db)}.information_schema.tables "
                           f"where table_schema <> 'INFORMATION_SCHEMA'").fetchall()
        return {(s.lower(), t.lower()): (s, t, k) for s, t, k in rows}

    def list_tables(self, area: Area) -> list[str]:
        with self._reader(area) as cur:
            return sorted(f"{s}.{t}" for s, t, _ in self._tables(cur, area).values())

    def _exact(self, cur, area: Area, table: str):
        found = self._tables(cur, area).get((area.task.lower(), table.lower()))
        if found is None:
            raise AttemptFault(f"{table} does not exist")
        return found

    def columns(self, area: Area, tables: list[str]) -> dict[str, list[str]]:
        db, wanted = self.names(area)[0], {t.lower(): t for t in tables}
        out: dict[str, list[str]] = {}
        with self._reader(area) as cur:
            rows = cur.execute(f"select table_name, column_name from {ident(db)}.information_schema.columns "
                               f"where table_schema = {_lit(area.task.upper())} order by ordinal_position").fetchall()
        for table, column in rows:
            if table.lower() in wanted:
                out.setdefault(wanted[table.lower()], []).append(column)
        return out

    def fetch(self, area: Area, table: str) -> pd.DataFrame:
        db = self.names(area)[0]
        with self._reader(area) as cur:
            s, t, _ = self._exact(cur, area, table)
            cur.execute(f"select * from {ident(db)}.{ident(s)}.{ident(t)}")
            cols = [d[0] for d in cur.description]
            rows = cur.fetchmany(self.max_rows + 1)
            if len(rows) > self.max_rows:
                raise AttemptFault(f"{table} has more than {self.max_rows} rows")
        return pd.DataFrame(rows, columns=cols)  # as ELT-Bench's connector builds it

    def fingerprint(self, area: Area, tables: list[str]) -> dict[str, str]:
        db = self.names(area)[0]
        out = {}
        with self._reader(area) as cur:
            known = self._tables(cur, area)
            for t in tables:
                found = known.get((area.task.lower(), t.lower()))
                if found is None:
                    out[t] = "missing"
                    continue
                s, name, kind = found
                try:
                    cols = cur.execute(
                        f"select column_name, data_type, character_maximum_length, numeric_precision, numeric_scale "
                        f"from {ident(db)}.information_schema.columns where table_schema = {_lit(s)} "
                        f"and table_name = {_lit(name)} order by ordinal_position").fetchall()
                    n, h = cur.execute(f"select count(*), hash_agg(*) from {ident(db)}.{ident(s)}.{ident(name)}").fetchone()
                    out[t] = hashlib.sha256(repr((kind, cols, n, h)).encode()).hexdigest()
                except Exception as e:  # noqa: BLE001: classified below
                    import snowflake.connector.errors as E
                    if isinstance(e, E.ProgrammingError):
                        out[t] = f"unreadable: {e.errno}"
                    elif isinstance(e, E.Error):
                        raise DestinationDown(f"warehouse lost while reading: {type(e).__name__}") from e
                    else:
                        raise
        return out

    # ---- what the attempt is told

    def _config(self, area: Area) -> dict:
        db, schema, _, _ = self.names(area)
        a = self._agent(area)
        return {"account": a["account"], "database": db, "schema": schema, "role": a["role"],
                "username": a["username"], "password": a["password"], "warehouse": a["warehouse"]}

    def agent_config(self, area: Area, inside_sandbox: bool = False) -> bytes:
        return yaml.safe_dump({"snowflake": {"config": self._config(area)}}, sort_keys=False).encode()

    def dbt_profile(self, area: Area, inside_sandbox: bool = False) -> dict:
        c = self._config(area)
        target = {"type": "snowflake", "account": c["account"], "user": c["username"], "password": c["password"],
                  "role": c["role"], "database": c["database"], "warehouse": c["warehouse"], "schema": c["schema"],
                  "threads": 1}
        return {"elt": {"target": "dev", "outputs": {"dev": target}}}

    def adapt_prompt(self, text: str) -> str:
        return _warehouse_module().adapt_prompt(text, "snowflake")

    def drop(self, area: Area) -> None:
        """Token, role grant, database, role (shared mode: the database, the only thing it made). Each step is safe
        to repeat. Reports stay."""
        if not ID.match(area.attempt_id):
            raise ValueError(f"refusing to drop {area.attempt_id!r}")
        db, _, role, _ = self.names(area)
        steps = [lambda: self._revoke(cur, area), lambda: cur.execute(f"drop database if exists {ident(db)}")]
        if self.isolation == "per_attempt":
            steps.append(lambda: cur.execute(f"drop role if exists {ident(role)}"))
        with self._grader() as con:
            cur = con.cursor()
            problems = []
            for step in steps:
                try:  # every step runs even if one fails, so nothing is left behind
                    step()
                except Exception as e:  # noqa: BLE001
                    problems.append(str(e).splitlines()[0][:200])
        for d in (self._baseline, self._started, self._agents, self._tokens):
            d.pop(area.attempt_id, None)
        if problems:
            raise DestinationDown(f"drop {area.attempt_id} incomplete: {problems}")

    @staticmethod
    def kept(area: Area) -> str:
        """The name an attempt's database is kept under: outside ATTEMPT_*, so no sweep removes it."""
        return f"ELT_KEPT_{area.attempt_id}".upper()

    def keep(self, area: Area) -> str:
        """Everything `drop` does, except that the database is renamed to ELT_KEPT_<attempt id> and stays. Token, role
        grant and role go (shared mode made none). The kept database is what scripts/setup/make_snowflake_template.py
        takes as --from. Dropping it later is by hand. Raises DestinationDown if it could not be kept; the caller
        then drops."""
        if not ID.match(area.attempt_id):
            raise ValueError(f"refusing to keep {area.attempt_id!r}")
        db, _, role, _ = self.names(area)
        kept = self.kept(area)
        with self._grader() as con:
            cur = con.cursor()
            self._revoke(cur, area)
            try:
                cur.execute(f"alter database {ident(db)} rename to {ident(kept)}")
            except Exception as e:  # noqa: BLE001
                raise DestinationDown(f"keep {area.attempt_id}: {str(e).splitlines()[0][:200]}") from e
            if self.isolation == "per_attempt":
                try:  # what the role owned passes to the grader's role
                    cur.execute(f"drop role if exists {ident(role)}")
                except Exception as e:  # noqa: BLE001: the database is kept; a later sweep removes the role
                    logger.warning("keep %s: its role could not be dropped: %s", area.attempt_id, str(e).splitlines()[0][:200])
        for d in (self._baseline, self._started, self._agents, self._tokens):
            d.pop(area.attempt_id, None)
        return kept
