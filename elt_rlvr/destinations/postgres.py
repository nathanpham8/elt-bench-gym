"""Postgres: an area is one throwaway server in its own Docker container, holding the task's source tables.

Why a container per attempt, and not a database per attempt in one server: the task's SQL names its tables
elt.<task>.<table>, and Postgres accepts a database name in front of a table only when it is the database the session
is in. A server per attempt lets every attempt have a database called elt, so the same SQL runs here and on DuckDB.

The server has no network at all. It listens on a Unix socket in a folder of ours (<socket_root>/<attempt id>); that
folder is the only thing a sandbox mounts to reach the warehouse, the way DuckDB's area folder is. The data lives in
memory (tmpfs) and goes when the container goes.

Three logins, all by password over the socket:
- postgres, the superuser: ours, to set the area up and to seal it. Its password never leaves this process.
- elt_agent: what the attempt gets. Owns the task's schema and the source tables, like the owner of a DuckDB file.
- elt_grader: what we read with. Not a superuser: it may read every table (pg_read_all_data) and nothing else, in a
  read-only transaction with a time limit, because a view an attempt left behind runs inside the server when read.

Transform-only, for our own tasks (tasks/<name>/source_data). ELT-Bench ships no answer key or evaluator for
Postgres, so there is no official task to run here.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import psycopg2
import yaml
from psycopg2 import sql

from elt_rlvr.destinations.base import ID, Area, AttemptFault, Destination, DestinationDown
from elt_rlvr.tasks import REPO, Task, TaskError

DB = "elt"
IMAGE = "postgres:16.16"  # one exact server version: a new minor release must not change what an attempt scores
MOUNT = "/warehouse"  # where a sandbox sees the socket folder
LABEL = "elt_pg"  # every container of ours carries it: what sweep() removes
AGENT, GRADER = "elt_agent", "elt_grader"
SECTION = "postgres_warehouse"  # in config.yaml; "postgres" is ELT-Bench's name for a source database
READY = "PostgreSQL init process complete"  # the image prints it once, before the real server starts


def _docker(*argv: str, timeout: float = 120) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *argv], capture_output=True, text=True, timeout=timeout)


class PostgresDestination(Destination):
    name = "postgres"
    display_name = "PostgreSQL"
    # folds_unquoted_to stays None: ELT-Bench has no evaluator for Postgres whose unquoted SQL a quoted name would
    # break, so names are matched ignoring case, as on DuckDB.

    def __init__(self, runs: Path = REPO / "runs", read_seconds: float = 30, max_rows: int = 1_000_000,
                 start_seconds: float = 90, socket_root: Path | None = None):
        self.runs = Path(runs).resolve()
        self.read_seconds, self.max_rows, self.start_seconds = read_seconds, max_rows, start_seconds
        # A Unix socket path may be about 100 characters at most, so the folder cannot live under runs/.
        self.socket_root = Path(socket_root or Path(tempfile.gettempdir()) / "elt_pg")
        self._admin: dict[str, str] = {}  # attempt id -> the superuser's password
        self._logins: dict[str, dict[str, str]] = {}  # attempt id -> {role: password}
        atexit.register(self._close)

    # ---- names

    @staticmethod
    def container(area_or_id) -> str:
        return f"elt_pg_{getattr(area_or_id, 'attempt_id', area_or_id)}"

    def _socket_dir(self, area_or_id) -> Path:
        return self.socket_root / str(getattr(area_or_id, "attempt_id", area_or_id))

    def _host(self, area: Area, inside_sandbox: bool) -> str:
        return MOUNT if inside_sandbox else str(self._socket_dir(area))

    # ---- connections

    @contextmanager
    def _connect(self, area: Area, role: str, password: str, seconds: float | None = None):
        con = None
        try:
            con = psycopg2.connect(host=str(self._socket_dir(area)), dbname=DB, user=role, password=password,
                                   connect_timeout=10)
            if seconds:
                with con.cursor() as cur:
                    cur.execute("set statement_timeout = %s", (int(seconds * 1000),))
                con.commit()
            yield con
        finally:
            if con is not None:
                con.close()

    def _superuser(self, area: Area):
        if area.attempt_id not in self._admin:
            raise DestinationDown(f"no server of this process for {area.attempt_id}")
        return self._connect(area, "postgres", self._admin[area.attempt_id])

    def connect_as_attempt(self, area: Area):
        """A session with the attempt's own login, for tests."""
        return self._connect(area, AGENT, self._logins[area.attempt_id][AGENT])

    @contextmanager
    def _reader(self, area: Area):
        """A read-only session as the grader. Anything that goes wrong after the attempt had the area is its fault,
        except a server that is gone."""
        if area.attempt_id not in self._logins:
            raise DestinationDown(f"no server of this process for {area.attempt_id}")
        try:
            with self._connect(area, GRADER, self._logins[area.attempt_id][GRADER], self.read_seconds) as con:
                con.set_session(readonly=True)
                yield con
        except psycopg2.OperationalError as e:
            if not self._running(area):
                raise DestinationDown(f"the server of {area.attempt_id} is gone") from e
            raise AttemptFault(f"{type(e).__name__}: {str(e).splitlines()[0]}") from e
        except psycopg2.Error as e:
            raise AttemptFault(f"{type(e).__name__}: {str(e).splitlines()[0]}") from e

    def _running(self, area_or_id) -> bool:
        p = _docker("inspect", "-f", "{{.State.Running}}", self.container(area_or_id))
        return p.returncode == 0 and p.stdout.strip() == "true"

    # ---- before the attempt: our own server, so failures here are never the attempt's fault

    def health(self, task: Task) -> None:
        if task.source_dir is None:
            raise TaskError(f"{task.name}: no source data, so nothing to load into Postgres")
        if shutil.which("docker") is None:
            raise DestinationDown("docker is not installed: the Postgres destination runs its server in a container")
        if _docker("image", "inspect", IMAGE).returncode and _docker("pull", "-q", IMAGE, timeout=600).returncode:
            raise DestinationDown(f"the image {IMAGE} is not here and could not be pulled")

    def create(self, task: Task, attempt_id: str) -> Area:
        if not ID.match(attempt_id):
            raise ValueError(f"bad attempt id {attempt_id!r}")
        area = Area(attempt_id, task.name, DB, self.runs / attempt_id)
        folder = self._socket_dir(area)
        try:
            self.socket_root.mkdir(parents=True, exist_ok=True)
            folder.mkdir(exist_ok=False)  # an id is used once
        except OSError as e:
            raise DestinationDown(f"cannot create area {attempt_id}: {e}") from e
        try:
            self._start(area, folder)
            self._load(area, task)
        except BaseException as e:
            self._remove(attempt_id)
            if isinstance(e, (DestinationDown, KeyboardInterrupt, SystemExit)):
                raise
            raise DestinationDown(f"cannot create area {attempt_id}: {type(e).__name__}: {str(e).splitlines()[0][:200]}") from e
        return area

    def _start(self, area: Area, folder: Path) -> None:
        admin = secrets.token_urlsafe(24)
        user = f"{os.getuid()}:{os.getgid()}"  # the server runs as us, so the socket folder stays ours to delete
        p = subprocess.run(
            ["docker", "run", "-d", "--name", self.container(area), "--label", f"{LABEL}={area.attempt_id}",
             "--network", "none", "--user", user, "--memory", "1g", "--pids-limit", "256",
             "--tmpfs", f"/var/lib/postgresql/data:rw,uid={os.getuid()},gid={os.getgid()},mode=0700",
             "-v", f"{folder}:/var/run/postgresql", "-e", "POSTGRES_PASSWORD", "-e", f"POSTGRES_DB={DB}",
             "-e", "POSTGRES_INITDB_ARGS=--auth-local=scram-sha-256", IMAGE,
             "-c", "listen_addresses=", "-c", "fsync=off"],
            capture_output=True, text=True, timeout=120, env={**os.environ, "POSTGRES_PASSWORD": admin})  # by name
        if p.returncode:
            raise DestinationDown(f"docker run failed: {p.stderr.strip()[:300]}")
        self._admin[area.attempt_id] = admin
        deadline = time.time() + self.start_seconds
        while time.time() < deadline:  # the image first runs a temporary server to initialize: wait for the real one
            logs = _docker("logs", self.container(area))
            if READY in logs.stdout + logs.stderr:
                try:
                    with self._superuser(area) as con, con.cursor() as cur:
                        cur.execute("select 1")
                    return
                except psycopg2.OperationalError:
                    pass
            elif not self._running(area):
                raise DestinationDown(f"the Postgres container stopped while starting: {(logs.stdout + logs.stderr)[-300:]}")
            time.sleep(0.25)
        raise DestinationDown(f"Postgres did not start within {self.start_seconds:.0f} seconds")

    def _load(self, area: Area, task: Task) -> None:
        logins = {AGENT: secrets.token_urlsafe(24), GRADER: secrets.token_urlsafe(24)}
        schema, I, L = sql.Identifier(task.name), sql.Identifier, sql.Literal
        with self._superuser(area) as con, con.cursor() as cur:
            cur.execute(sql.SQL("create role {} login password {}").format(I(AGENT), L(logins[AGENT])))
            cur.execute(sql.SQL("create role {} login bypassrls password {}").format(I(GRADER), L(logins[GRADER])))
            cur.execute(sql.SQL("grant pg_read_all_data to {}").format(I(GRADER)))
            cur.execute(sql.SQL("revoke all on schema public from public"))
            cur.execute(sql.SQL("create schema {}").format(schema))
            cur.execute(sql.SQL("set search_path to {}").format(schema))
            cur.execute((task.source_dir / "ddl.sql").read_text())
            for table in sorted(task.source_rows):
                with open(task.source_dir / f"{table}.csv", newline="") as f:
                    cur.copy_expert(sql.SQL("copy {} from stdin with (format csv, header true)").format(I(table)), f)
                cur.execute(sql.SQL("select count(*) from {}").format(I(table)))
                got = cur.fetchone()[0]
                if got != task.source_rows[table]:
                    raise DestinationDown(f"{task.name}.{table} has {got} rows after loading, expected {task.source_rows[table]}")
                cur.execute(sql.SQL("alter table {} owner to {}").format(I(table), I(AGENT)))
            cur.execute(sql.SQL("alter schema {} owner to {}").format(schema, I(AGENT)))
            cur.execute(sql.SQL("alter role {} in database {} set search_path to {}").format(I(AGENT), I(DB), schema))
            con.commit()
        self._logins[area.attempt_id] = logins

    # ---- the end of the attempt

    def seal(self, area: Area) -> dict:
        """The attempt's login stops working and its open sessions are ended, so nothing writes while we grade."""
        with self._superuser(area) as con, con.cursor() as cur:
            cur.execute(sql.SQL("alter role {} nologin").format(sql.Identifier(AGENT)))
            cur.execute("select count(pg_terminate_backend(pid)) from pg_stat_activity where usename = %s", (AGENT,))
            ended = cur.fetchone()[0]
            con.commit()
        return {"isolation": self.isolation, "sessions_ended": ended}

    # ---- reading what the attempt left: its doing, so a failure here is its fault

    def _kinds(self, cur) -> dict[tuple[str, str], str]:
        cur.execute("select n.nspname, c.relname, c.relkind from pg_class c join pg_namespace n on n.oid = c.relnamespace "
                    "where c.relkind in ('r', 'v', 'm', 'p', 'f') and n.nspname not in ('pg_catalog', 'information_schema') "
                    "and n.nspname not like 'pg\\_toast%' and n.nspname not like 'pg\\_temp%'")
        names = {"r": "table", "p": "table", "v": "view", "m": "materialized view", "f": "foreign table"}
        return {(s, t): names[k] for s, t, k in cur.fetchall()}

    def _exact(self, cur, area: Area, table: str) -> str | None:
        """The table's name as stored, matched ignoring case as an unquoted name would be."""
        hits = [t for (s, t) in self._kinds(cur) if s == area.task and t.lower() == table.lower()]
        return (table if table in hits else hits[0]) if hits else None

    def _rows(self, cur, area: Area, table: str) -> tuple[list[str], list[str], list[tuple]]:
        cur.execute(sql.SQL("select * from {}.{}").format(sql.Identifier(area.task), sql.Identifier(table)))
        names = [d.name for d in cur.description]
        oids = [(d.type_code, d.internal_size, d.precision, d.scale) for d in cur.description]
        rows = cur.fetchmany(self.max_rows + 1)
        if len(rows) > self.max_rows:
            raise AttemptFault(f"{table} has more than {self.max_rows} rows")
        cur.execute("select format_type(a.atttypid, a.atttypmod) from pg_attribute a where a.attrelid = %s::regclass "
                    "and a.attnum > 0 and not a.attisdropped order by a.attnum",
                    (sql.SQL("{}.{}").format(sql.Identifier(area.task), sql.Identifier(table)).as_string(cur),))
        types = [r[0] for r in cur.fetchall()] or [str(o) for o in oids]
        return names, types, rows

    def fetch(self, area: Area, table: str) -> pd.DataFrame:
        with self._reader(area) as con, con.cursor() as cur:
            found = self._exact(cur, area, table)
            if found is None:
                raise AttemptFault(f"no table {area.task}.{table}")
            names, _, rows = self._rows(cur, area, found)
        return pd.DataFrame(rows, columns=names, dtype=object)  # object: pandas must not turn integers into floats

    def fingerprint(self, area: Area, tables: list[str]) -> dict[str, str]:
        out = {}
        for t in tables:
            try:
                with self._reader(area) as con, con.cursor() as cur:
                    kind = self._kinds(cur).get((area.task, t))
                    if kind is None:
                        out[t] = "missing"
                        continue
                    names, types, rows = self._rows(cur, area, t)
                lines = [repr((kind, names, types)), *sorted(map(repr, rows))]
                out[t] = hashlib.sha256("\n".join(lines).encode()).hexdigest()
            except AttemptFault as e:
                out[t] = f"unreadable: {e}"
        return out

    def list_tables(self, area: Area) -> list[str]:
        with self._reader(area) as con, con.cursor() as cur:
            return sorted(f"{s}.{t}" for s, t in self._kinds(cur))

    def columns(self, area: Area, tables: list[str]) -> dict[str, list[str]]:
        out = {}
        with self._reader(area) as con, con.cursor() as cur:
            for t in tables:
                found = self._exact(cur, area, t)
                if found is not None:
                    cur.execute(sql.SQL("select * from {}.{} limit 0").format(sql.Identifier(area.task), sql.Identifier(found)))
                    out[t] = [d.name for d in cur.description]
        return out

    # ---- what the attempt is told

    def mounts(self, area: Area) -> dict[str, str]:
        return {str(self._socket_dir(area)): MOUNT}

    def _login(self, area: Area, inside_sandbox: bool) -> dict:
        return {"host": self._host(area, inside_sandbox), "port": 5432, "user": AGENT,
                "password": self._logins[area.attempt_id][AGENT]}

    def agent_config(self, area: Area, inside_sandbox: bool = False) -> bytes:
        config = {**self._login(area, inside_sandbox), "database": DB, "schema": area.task}
        return yaml.safe_dump({SECTION: {"config": config}}, sort_keys=False).encode()

    def dbt_profile(self, area: Area, inside_sandbox: bool = False) -> dict:
        target = {"type": "postgres", **self._login(area, inside_sandbox), "dbname": DB, "schema": area.task, "threads": 1}
        return {"elt": {"target": "dev", "outputs": {"dev": target}}}

    def adapt_prompt(self, text: str) -> str:
        return re.sub(r"\b(?:Snowflake|Databricks|Redshift|DuckDB)\b", "PostgreSQL", text)

    # ---- removal

    def _remove(self, attempt_id: str) -> None:
        if not ID.match(attempt_id):
            raise ValueError(f"refusing to remove {attempt_id!r}")
        _docker("rm", "-f", "-v", self.container(attempt_id))
        folder = self._socket_dir(attempt_id)
        if folder.parent == self.socket_root and not folder.is_symlink() and folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
        self._admin.pop(attempt_id, None)
        self._logins.pop(attempt_id, None)

    def drop(self, area: Area) -> None:
        """Removes the server with everything in it, and its socket folder. Reports stay."""
        self._remove(area.attempt_id)

    def sweep(self, min_age_minutes: float = 0) -> dict:
        """Remove the servers that crashed runs left behind: every container with our label that is older than
        this, and its socket folder. Like the Snowflake sweep, 0 removes the areas of attempts that are still running."""
        import datetime
        now, removed = datetime.datetime.now(datetime.timezone.utc), []
        listed = _docker("ps", "-a", "--filter", f"label={LABEL}", "--format", "{{.Label \"" + LABEL + "\"}} {{.CreatedAt}}")
        for line in listed.stdout.splitlines():
            attempt_id, created = line.split()[0], " ".join(line.split()[1:4])
            age = (now - datetime.datetime.strptime(created, "%Y-%m-%d %H:%M:%S %z")).total_seconds()
            if ID.match(attempt_id) and age >= 60 * min_age_minutes:
                self._remove(attempt_id)
                removed.append(attempt_id)
        return {"servers": sorted(removed)}

    def _close(self) -> None:
        """At the end of the process: no server of ours outlives it."""
        for attempt_id in list(self._admin):
            try:
                self._remove(attempt_id)
            except Exception:  # noqa: BLE001
                pass
