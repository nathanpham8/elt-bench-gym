"""The source systems in full mode: read-only logins for attempts, and a check that no source changed.

Runs on the host and talks to ELT-Bench's source containers through `docker exec`, so it needs no database driver.

- Postgres: each attempt gets its own login that can only SELECT from its task's database (the stock config.yaml
  hands out the superuser). Removed at the end.
- LocalStack S3 has no real access control, and MongoDB runs without logins, so those cannot be made read-only for
  one attempt. They are fingerprinted before and after instead. Postgres is fingerprinted too, as a second layer.
- A flat file behind a URL and ELT-Bench's API source are not fingerprinted: the attempt has no way to write to them.

A changed source zeroes the attempt. An S3 object is then put back from ELT-Bench's own file, so one attempt cannot
spoil the data of the next; `health` refuses to start an attempt on a source that does not match its reference.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import subprocess
import sys
from pathlib import Path

from elt_rlvr.destinations.base import DestinationDown
from elt_rlvr.tasks import REPO, Task, elt_bench_dir

POSTGRES, LOCALSTACK, MONGO = "elt-postgres", "elt-localstack", "elt-mongodb"
NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _run(container: str, argv: list[str], stdin: bytes | None = None, timeout: float = 120) -> str:
    try:
        p = subprocess.run(["docker", "exec", *(["-i"] if stdin is not None else []), container, *argv],
                           input=stdin, capture_output=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise DestinationDown(f"source container {container} unreachable: {type(e).__name__}") from None
    if p.returncode:
        raise DestinationDown(f"{container}: {argv[0]} failed: {p.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    return p.stdout.decode("utf-8", "replace")


def _psql(database: str, sql: str) -> str:
    return _run(POSTGRES, ["psql", "-U", "postgres", "-d", database, "-At", "-v", "ON_ERROR_STOP=1", "-c", sql])


def _checked(name: str) -> str:
    if not NAME.match(str(name)):
        raise DestinationDown(f"unexpected name in task config: {name!r}")
    return str(name)


# ---- read-only login


def postgres_login(config: dict, attempt_id: str) -> tuple[str, str] | None:
    """Create a login for this attempt that can read the task's tables and nothing else. None if no Postgres source."""
    if "postgres" not in config:
        return None
    c = config["postgres"]["config"]
    database, schema = _checked(c["database"]), _checked(c.get("schema", "public"))
    user, password = "attempt_" + attempt_id.rsplit("_", 1)[-1], secrets.token_hex(16)
    _psql(database, f"create role {user} login password '{password}' nosuperuser nocreatedb nocreaterole noreplication; "
                    f"grant connect on database {database} to {user}; grant usage on schema {schema} to {user}; "
                    f"grant select on all tables in schema {schema} to {user};")
    return user, password


def drop_postgres_login(config: dict, attempt_id: str) -> None:
    if "postgres" not in config:
        return
    database = _checked(config["postgres"]["config"]["database"])
    user = "attempt_" + attempt_id.rsplit("_", 1)[-1]
    exists = _psql(database, f"select 1 from pg_roles where rolname = '{user}'").strip()
    if exists:
        _psql(database, f"select pg_terminate_backend(pid) from pg_stat_activity where usename = '{user}'; "
                        f"drop owned by {user}; drop role {user};")


def stray_postgres_logins(live: set[str]) -> list[str]:
    """Remove attempt logins whose attempt is no longer alive (a crashed run). `live`: the 8-character ids of
    attempts that still are. Returns the logins removed."""
    removed = []
    for role in _psql("postgres", "select rolname from pg_roles where rolname ~ '^attempt_[0-9a-f]{8}$'").split():
        if role.removeprefix("attempt_") in live:
            continue
        # the one database where we granted it CONNECT by name
        for database in _psql("postgres", f"select datname from pg_database where datacl::text like '%{role}=%'").split():
            _psql(_checked(database), f"drop owned by {role};")
        _psql("postgres", f"select pg_terminate_backend(pid) from pg_stat_activity where usename = '{role}'; "
                          f"drop owned by {role}; drop role {role};")
        removed.append(role)
    return removed


# ---- fingerprints


def _s3_objects(config: dict) -> list[tuple[str, str]]:
    out = []
    for item in config.get("aws_s3", {}).get("data", []):
        bucket, _, key = str(item.get("path", "")).removeprefix("s3://").partition("/")
        if bucket and key:
            out.append((bucket, key))
    return out


def _s3_etag(bucket: str, key: str) -> str:
    listing = json.loads(_run(LOCALSTACK, ["awslocal", "s3api", "list-objects-v2", "--bucket", bucket, "--prefix", key,
                                           "--output", "json"]) or "{}")
    for obj in listing.get("Contents", []):
        if obj["Key"] == key:
            return f"{obj['ETag'].strip(chr(34))}:{obj['Size']}"
    return "missing"


def fingerprint(config: dict) -> dict[str, str]:
    """One string per source object an attempt could reach: the same only if its content is the same."""
    out = {}
    if "postgres" in config:
        c = config["postgres"]["config"]
        database, schema = _checked(c["database"]), _checked(c.get("schema", "public"))
        for table in c.get("tables", []):
            sql = (f"select count(*) || ':' || coalesce(md5(string_agg(md5(t::text), '' order by md5(t::text))), '') "
                   f"from {schema}.\"{_checked(table)}\" t")
            out[f"postgres:{database}.{table}"] = _psql(database, sql).strip()
    for bucket, key in _s3_objects(config):
        out[f"s3:{bucket}/{key}"] = _s3_etag(bucket, key)
    if "mongodb" in config:
        c = config["mongodb"]["config"]
        database = _checked(c["database"])
        hashes = json.loads(_run(MONGO, ["mongosh", "--quiet", database, "--eval",
                                         "JSON.stringify(db.runCommand({dbHash: 1}).collections)"]).strip() or "{}")
        for table in c.get("tables", []):
            out[f"mongodb:{database}.{table}"] = hashes.get(table, "missing")
    return out


# ---- reference state: for health, and to put an S3 object back


def _s3_reference() -> dict[tuple[str, str], Path]:
    """ELT-Bench's own file for each S3 object, from its setup scripts (the same list scripts/load_s3.py uploads)."""
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        import load_s3
        setup = elt_bench_dir() / "setup"
        if load_s3.SETUP != setup:
            load_s3.SETUP = setup
        return load_s3.expected()
    except SystemExit:
        return {}
    finally:
        sys.path.remove(str(REPO / "scripts"))


def health(task: Task, config: dict) -> None:
    """Refuse to start an attempt on a source that is not in its reference state."""
    if "postgres" in config:
        c = config["postgres"]["config"]
        database, schema = _checked(c["database"]), _checked(c.get("schema", "public"))
        for table in c.get("tables", []):
            got = int(_psql(database, f"select count(*) from {schema}.\"{_checked(table)}\"").strip())
            want = task.source_rows.get(table)
            if want is not None and got != want:
                raise DestinationDown(f"Postgres {database}.{table} has {got} rows, expected {want}")
    reference = _s3_reference()
    for bucket, key in _s3_objects(config):
        local = reference.get((bucket, key))
        if local is not None and local.is_file():
            want = f"{hashlib.md5(local.read_bytes()).hexdigest()}:{local.stat().st_size}"
            if _s3_etag(bucket, key) != want:
                raise DestinationDown(f"S3 object {bucket}/{key} differs from ELT-Bench's file (run scripts/up.sh)")
        elif _s3_etag(bucket, key) == "missing":
            raise DestinationDown(f"S3 object {bucket}/{key} is missing (run scripts/up.sh)")


def restore(config: dict, changed: list[str]) -> list[str]:
    """Put changed S3 objects back from ELT-Bench's files. Returns what could not be restored."""
    reference, failed = _s3_reference(), []
    for name in changed:
        if not name.startswith("s3:"):
            failed.append(name)  # Postgres and MongoDB have no automatic way back: scripts/up.sh and a reload
            continue
        bucket, _, key = name.removeprefix("s3:").partition("/")
        local = reference.get((bucket, key))
        try:
            if local is None or not local.is_file():
                raise DestinationDown("no reference file")
            _run(LOCALSTACK, ["awslocal", "s3", "cp", "-", f"s3://{bucket}/{key}"], stdin=local.read_bytes())
            if _s3_etag(bucket, key) != f"{hashlib.md5(local.read_bytes()).hexdigest()}:{local.stat().st_size}":
                raise DestinationDown("checksum differs after upload")
        except DestinationDown as e:
            failed.append(f"{name}: {e}")
    return failed
