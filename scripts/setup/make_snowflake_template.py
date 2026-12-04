"""Make the transform-only template for one task: database ELT_TPL_<TASK>, schema <TASK>, the task's source tables
exactly as Airbyte loaded them, and nothing else. Built as a zero-copy clone of a database that passed the official
Stage 1 content check (the same kind of database ELT-Bench's own --source_database option takes). Owned by the
grader's role, readable by no agent role. Refuses to replace an existing template.

    python scripts/setup/make_snowflake_template.py human_resources --from ELT_HAND

Uses ELT-Bench's stock grader login (setup/destination/snowflake_credential.json) unless --isolation per_attempt.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from elt_rlvr.destinations.snowflake import SnowflakeDestination, ident  # noqa: E402
from elt_rlvr.settings import DEFAULT_ISOLATION, ISOLATION  # noqa: E402
from elt_rlvr.tasks import load_official_task  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("task")
ap.add_argument("--from", dest="source", required=True)
ap.add_argument("--isolation", default=DEFAULT_ISOLATION, choices=ISOLATION)
args = ap.parse_args()
task = load_official_task(args.task, expected_root=SnowflakeDestination.gt_root())
dest = SnowflakeDestination(isolation=args.isolation)
owner = ident(dest.grader_role)
tpl, schema, src = dest.template(task), task.name.upper(), args.source.upper()
with dest._grader() as con:
    cur = con.cursor()
    if cur.execute(f"show databases like '{tpl}'").fetchall():
        sys.exit(f"{tpl} exists already; drop it by hand first if you mean to rebuild it")
    cur.execute(f"create database {ident(tpl)} clone {ident(src)}")
    try:
        keep = {t.upper() for t in task.source_rows}
        for s, in cur.execute(f"select schema_name from {ident(tpl)}.information_schema.schemata "
                              f"where schema_name not in ('INFORMATION_SCHEMA', '{schema}')").fetchall():
            cur.execute(f"drop schema {ident(tpl)}.{ident(s)}")
        for t, in cur.execute(f"select table_name from {ident(tpl)}.information_schema.tables "
                              f"where table_schema = '{schema}'").fetchall():
            if t.upper() not in keep:
                cur.execute(f"drop table {ident(tpl)}.{ident(schema)}.{ident(t)}")
        cur.execute(f"grant ownership on all tables in schema {ident(tpl)}.{ident(schema)} to role {owner} revoke current grants")
        cur.execute(f"grant ownership on schema {ident(tpl)}.{ident(schema)} to role {owner} revoke current grants")
        for t, n in task.source_rows.items():
            got = cur.execute(f"select count(*) from {ident(tpl)}.{ident(schema)}.{ident(t.upper())}").fetchone()[0]
            assert got == n, f"{t}: {got} rows, expected {n}"
        tables = sorted(r[0] for r in cur.execute(f"select table_name from {ident(tpl)}.information_schema.tables "
                                                  f"where table_schema = '{schema}'").fetchall())
        print(f"{tpl}.{schema}: {tables}, row counts match table.json")
    except Exception:
        cur.execute(f"drop database if exists {ident(tpl)}")
        raise
