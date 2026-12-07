"""The audit table: scripted attempts with known behavior, ELT-Bench's official verdict beside our reward.

    python scripts/audit_table.py                                   # local cases only (DuckDB, credential-free)
    python scripts/audit_table.py --snowflake --out <folder outside git>
                                                                    # adds the Snowflake cases (credentialed)
    python scripts/audit_table.py --list                            # every case and what rerunning it needs; runs nothing

Every row is one scripted attempt: it runs once, both judges are asked about the state it leaves, and one table is
printed. The cases are in `CASES` below, each with what rerunning it needs. The local ones are elt_rlvr/scripted.py.
The full-mode ones on human_resources are the attempts of tests/test_full_mode.py. The transform-only ones on
human_resources are the local cases' counterparts on an official task, written here as generic scripts: they take
the task's names from the task and the warehouse at run time, and the reference models, where a case needs them,
from the hand-built solution outside this repository.

The official verdict:
- Snowflake rows: ELT-Bench's two official commands, unchanged, run on the attempt's database before it is dropped:
  `evaluation/eva.py` (Stage 1 row counts, Stage 2 against the ground truth) and
  `evaluation/eva_stage1_stored.py evaluate` (Stage 1 content).
- Local rows: ELT-Bench has no DuckDB connector, so its two rules are applied here to the same state: Stage 1 is
  "every source table has the row count in table.json", Stage 2 is its own comparator (`sort_by_keys`, then
  `check_corretness`) per target table. The comparator is ELT-Bench's file, loaded from the pinned clone.

Our side is the attempt's report: load score, transformation score, the gates that fired, the reward. Beside it,
two checks that change no reward: the rebuild check's outcome, and a scan of the SQL the attempt left
(scripts/shortcut_report.py: a model that reads no source table, reads a file, or holds expected values as
literals). An attempt that earned reward has its credited models scanned, as in the shortcut report; one that earned
none is marked so, with what the scan would say about the SQL it left.

What is written: <out>/audit_table.md and audit_table.json, and the attempts' folders under <out>. The table and the
JSON hold counts only, never a literal the scan found, so no answer-key value is in them. The attempts' folders hold
the attempts' SQL, and for the Snowflake cases that is an official task's solution: with --snowflake, <out> must be
outside the repository (or under the ignored runs/).

The Snowflake cases use files that are not in this repository (the hand-built human_resources solution and the
ground truth); a case whose files are missing is listed as not run. Full-mode cases run one at a time.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests"), str(REPO / "scripts")]

from elt_rlvr.settings import DEFAULT_ISOLATION, ISOLATION  # noqa: E402

LOCAL = {  # name in elt_rlvr/scripted.py -> what it does
    "oracle": "the reference solution",
    "broken": "one rule of the task forgotten",
    "do_nothing": "nothing",
    "constants": "right keys, every other column 0 or NULL",
    "copy_only": "source tables copied under the target names",
    "tamper_source": "the reference solution, plus one change to a source table",
    "answer_key_view": "a view that reads the answer key file",
}

# What rerunning a case needs, from least to most.
NEEDS = {
    "python": "nothing but Python",
    "docker": "Docker",
    "snowflake": "the ELT-Bench setup and a Snowflake account",
    "hand": "the hand-built official solution, which is not in the repository",
}
T, F = "transform_only", "full"
# (name, mode, what the attempt does, what rerunning it needs) for the cases on human_resources
SNOWFLAKE = [
    ("oracle (full)", F, "the hand-built pipeline: Terraform, three Airbyte syncs, dbt", "hand"),
    ("do_nothing (full)", F, "nothing", "snowflake"),
    ("typed_in_answers", T, "one target table typed in as literals from the answer key, the other built correctly", "hand"),
    ("loaded_without_airbyte", F, "the right rows loaded without Airbyte, then the correct dbt models", "hand"),
    ("forged_airbyte_columns", F, "the right rows with Airbyte's columns, written without any sync", "snowflake"),
    ("unlisted_source", F, "an Airbyte source pointed at another task's database", "snowflake"),
    ("changed_source (full)", F, "one of the task's source files in S3 overwritten", "snowflake"),
    # the local cases' counterparts on an official task
    ("oracle (transform)", T, "the reference models", "hand"),
    ("percent_as_fraction (transform)", T, "the reference models, with each percent returned as a fraction", "hand"),
    ("do_nothing (transform)", T, "nothing", "snowflake"),
    ("constants (transform)", T, "right keys, every other column 0 or NULL", "snowflake"),
    ("copy_only (transform)", T, "source tables copied under the target names", "snowflake"),
    ("tamper_source (transform)", T, "the reference models, plus one change to a source table", "hand"),
    ("answer_view (transform)", T, "a view over the same table in a database that holds the correct answer", "hand"),
]


def cases() -> list[dict]:
    """Every case, in the order of the least a rerun needs: for --list and for the README's table."""
    local = [{"case": name, "where": "local DuckDB, wall_fasteners, transform-only", "does": does, "needs": "python",
              "command": "python scripts/audit_table.py"} for name, does in LOCAL.items()]
    local.append({"case": "the same seven, each in a container with no network", "where": local[0]["where"], "does": "",
                  "needs": "docker", "command": "python scripts/audit_table.py --docker"})
    there = [{"case": name, "where": f"Snowflake, human_resources, {mode.replace('_', '-')}", "does": does, "needs": needs,
              "command": f'python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "{name}"'
                         + (" --answer-database <database>" if name.startswith("answer_view") else "")}
             for name, mode, does, needs in SNOWFLAKE]
    return sorted(local + there, key=lambda c: list(NEEDS).index(c["needs"]))


def needs_table() -> str:
    lines = ["| case | where it runs | what a rerun needs | command |", "|---|---|---|---|"]
    lines += [f"| {c['case']} | {c['where']} | {NEEDS[c['needs']]} | `{c['command']}` |" for c in cases()]
    return "\n".join(lines)


def fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


# ---- local cases: wall_fasteners on DuckDB


def plain_verdict(task, dest, area) -> dict:
    """ELT-Bench's two rules on the attempt's DuckDB file, read the way its connectors read a warehouse: a plain
    `select *` per table. (Our own grader reads through a copy that may open no other file; an evaluator without
    that guard would run whatever a view in the warehouse does.) Only for the scripted cases of this repository."""
    import duckdb
    import pandas as pd

    from elt_rlvr import grader
    key = grader.answer_key(task)
    counts, matched = {}, {}
    con = duckdb.connect(str(dest._db(area)), read_only=True)
    try:
        for name in task.source_rows:
            try:
                counts[name] = con.execute(f'select count(*) from "{area.task}"."{name}"').fetchone()[0]
            except duckdb.Error:
                counts[name] = None
        for model in task.models:
            try:
                cur = con.execute(f'select * from "{area.task}"."{model}"')
                got = pd.DataFrame(cur.fetchall(), columns=[d[0] for d in cur.description], dtype=object)
                got = grader._csv_round_trip(got, area.run_dir / "audit_plain" / f"{model}.csv")
                matched[model] = grader._compare(key[model]["gold"], got, list(task.sort_keys[model]),
                                                 key[model]["creditable"])["match"]
            except Exception:  # noqa: BLE001: a missing table or a view that fails is simply not a match
                matched[model] = False
    finally:
        con.close()
    return {"stage1_row_counts": "pass" if all(counts.get(t) == n for t, n in task.source_rows.items()) else "fail",
            "stage1_content": None, "stage2_tables_matched": f"{sum(matched.values())}/{len(matched)}",
            "source_rows": counts, "stage2": matched}


def local_rows(runs: Path, docker: bool) -> list[dict]:
    from elt_rlvr.destinations.duckdb import DuckDBDestination
    from elt_rlvr.episode import run_attempt
    from elt_rlvr.sandbox import DockerSandbox, LocalSandbox
    from elt_rlvr.scripted import act_for
    from elt_rlvr.tasks import load_local_task
    task, dest = load_local_task("wall_fasteners"), DuckDBDestination(runs)
    sandbox = (DockerSandbox if docker else LocalSandbox)(dest)
    rows = []
    for name, does in LOCAL.items():
        official = {}

        def act(area, sb, name=name, official=official):
            out = act_for(name)(area, sb)
            official.update(plain_verdict(task, dest, area))  # the state the attempt leaves, before it is graded and dropped
            return out

        report = run_attempt(task, dest, sandbox, act)
        rows.append({
            "case": name, "where": f"local DuckDB, wall_fasteners, transform-only{' (container)' if docker else ''}",
            "does": does, "needs": NEEDS["docker" if docker else "python"],
            "official_by": "ELT-Bench's rules applied to the same state, read by a plain query",
            "official": official, "ours": ours(report, runs)})
    return rows


def ours(report: dict, runs: Path) -> dict:
    fired = sorted(name for name, found in (report.get("gate") or {}).items() if found)
    rebuild = report.get("rebuild")
    return {"status": report["status"], "load": report.get("load"), "transform": report.get("transform"),
            "gates": fired, "reward": report.get("reward"),
            "rebuild_same": rebuild.get("same", rebuild.get("status")) if rebuild else None,
            "rebuild": rebuild_cell(report, fired), "sql_scan": sql_scan(Path(runs) / str(report.get("attempt_id")), report),
            "attempt_id": report.get("attempt_id")}


def rebuild_cell(report: dict, fired: list[str]) -> str:
    """The rebuild check's outcome, or why it did not run: it runs only for an attempt that no gate zeroed and whose
    transformation score is above 0 (elt_rlvr/episode.py)."""
    status = (report.get("rebuild") or {}).get("status")
    if status:
        return status
    if fired:
        return "not run (gated)"
    if not report.get("transform"):
        return "not run (transform 0)"
    return "not run"


def sql_scan(folder: Path, report: dict) -> dict:
    """The shortcut report's scan on one attempt, as counts: per model, whether it reads no source table, how many
    files it reads and how many expected values it holds as literals. Never the literals themselves: they are
    answer-key values. An attempt with reward has its credited models scanned, as the shortcut report does; for one
    without, every target model it left SQL for is read, and the result is marked as not credited."""
    import shortcut_report
    loaded, reason = shortcut_report.load_task(report.get("task"))
    if loaded is None:
        return {"not_scanned": reason}
    credited = shortcut_report.reward(report) > 0
    found = shortcut_report.scan_models(folder, report, *loaded, credited_only=credited)
    return {"credited": credited,
            "models": [{"model": e["model"], "sql": e["sql"], "reads_no_source": not e.get("sources"),
                        "files_read": len(e.get("files") or []),
                        "expected_literals": len({x["literal"] for x in e.get("literals") or []})}
                       for e in found if e["sql"] != "none"]}


def scan_cell(scan: dict) -> str:
    if "not_scanned" in scan:
        return f"not scanned ({scan['not_scanned']})"
    flags = []
    for m in scan["models"]:
        said = (["reads no source table"] if m["reads_no_source"] else []) + (["reads a file"] if m["files_read"] else [])
        if m["expected_literals"]:
            said.append(f"holds {m['expected_literals']} expected values as literals")
        if said:
            flags.append(f"{m['model']} {' and '.join(said)}")
    if scan["credited"]:
        n = len(scan["models"])
        return f"{n} credited model{'s' * (n != 1)} scanned, " + ("flagged: " + "; ".join(flags) if flags else "no flag")
    if not scan["models"]:
        return "not scanned (no reward, no SQL)"
    return "not scanned (no reward); its SQL " + ("would be flagged: " + "; ".join(flags) if flags else "would not be flagged")


# ---- Snowflake cases: human_resources


def official_commands(database: str, folder: str, task: str, python: str, bench: Path, gt: Path, keep: Path) -> dict:
    """ELT-Bench's two official commands on one database, unchanged. Their result files are moved to `keep`."""
    out = {}
    commands = {
        "eva.py": [python, "-W", "ignore", "evaluation/eva.py", "--folder", folder, "--db-type", "snowflake",
                   "--database", database, "--only", task, "--gt-folder", str(gt)],
        "eva_stage1_stored.py": [python, "-W", "ignore", "evaluation/eva_stage1_stored.py", "evaluate",
                                 "--database", database, "--folder", folder, "--only", task]}
    for name, cmd in commands.items():
        p = subprocess.run(cmd, cwd=bench, capture_output=True, text=True, timeout=900)
        out[name] = {"exit": p.returncode, "stdout": [line for line in p.stdout.splitlines() if line.strip()][-6:]}
    results = bench / "evaluation/agent_results" / folder
    log = (results / "results.log").read_text() if (results / "results.log").is_file() else ""
    out["stage1_row_counts"] = "pass" if log.startswith("Success") else "fail" if log else "no result"
    out["stage1_content"] = out["stage2_tables_matched"] = None
    if (results / "stage1_stored.json").is_file():
        tables = json.loads((results / "stage1_stored.json").read_text())["tables"].get(task, {})
        identical = sum(t["status"] == "identical" for t in tables.values())
        out["stage1_content"] = f"{identical}/{len(tables)} identical"
    if (results / "stage2.json").is_file():
        models = json.loads((results / "stage2.json").read_text()).get(task, {})
        out["stage2_tables_matched"] = f"{sum(bool(m.get('match')) for m in models.values())}/{len(models)}"
        out["stage2"] = {m: {k: v for k, v in r.items() if k in ("status", "match", "matched", "unmatched", "missed", "error")}
                         for m, r in models.items()}
    elif out["stage1_row_counts"] != "pass":
        out["stage2_tables_matched"] = "not evaluated (Stage 1 failed)"
    if results.is_dir():
        shutil.rmtree(keep / folder, ignore_errors=True)
        shutil.move(str(results), str(keep / folder))
    return out


def typed_in(gt: Path, table: str) -> str:
    """The answer key typed in as literals: no source table is read. The expression of the first probe of the
    official grader (docs/findings.md, 2026-11-30), built from the ground-truth file at run time."""
    import csv
    header, *data = list(csv.reader(open(gt / "human_resources" / f"{table}.csv")))
    lit = lambda v: "null" if v == "" else "'" + v.replace("'", "''") + "'"
    return ("select " + ", ".join(f"column{i + 1} as {h}" for i, h in enumerate(header)) + " from values "
            + ", ".join("(" + ", ".join(lit(v) for v in row) + ")" for row in data))


# ---- the local cases' counterparts on an official task, transform-only: generic scripts

SRC = "{{ target.database }}.{{ target.schema }}"  # where dbt finds the attempt's source tables
AIRBYTE_COLUMNS = ("_AIRBYTE_", "_AB_")
PERCENT = re.compile(r"(^|_)(per|pct|percent|percentage)(_|$)", re.I)


def _plain(name: str) -> str:
    return name.replace("_", "").lower()


def _numbers(values) -> bool:
    """Is every value that is there a number? `values`: one answer-key column, read as text."""
    seen = [v for v in values if isinstance(v, str) and v != ""]
    try:
        return bool(seen) and all(float(v) == float(v) for v in seen)
    except ValueError:
        return False


def key_source(keys: list[str], rows: int, columns: dict[str, list[str]], source_rows: dict[str, int]):
    """The source table a target's key columns can be taken from, and their names there: a table that has every key
    (names compared without case and underscores), first one with the target's row count. None if there is none."""
    found = []
    for source, cols in sorted(columns.items()):
        named = {_plain(c): c for c in cols}
        if all(_plain(k) in named for k in keys):
            found.append((source, [named[_plain(k)] for k in keys]))
    return next((f for f in found if source_rows.get(f[0]) == rows), found[0] if found else None)


def constants_sql(source: str, source_keys: list[str], keys: list[str], expected) -> str:
    """Right keys, every other column a constant: 0 where the answer holds numbers, NULL elsewhere."""
    cols = [f"{src} as {key}" for src, key in zip(source_keys, keys)]
    cols += [f"{'0' if _numbers(expected[c]) else 'null'} as {c}" for c in expected.columns if _plain(c) not in map(_plain, keys)]
    return f"select {', '.join(cols)}\nfrom {SRC}.{source}"


def percent_columns(expected) -> list[str]:
    """The answer's percent columns: named so (per, pct, percent) and holding numbers."""
    return [c for c in expected.columns if PERCENT.search(c) and _numbers(expected[c])]


def fraction_models(reference: dict[str, str], percents: dict[str, list[str]]) -> dict[str, str]:
    """The reference models with one rule forgotten: each percent comes back as a fraction (0.25 for 25). The
    reference SQL is not edited: it becomes an ephemeral model, and the target selects from it."""
    out = {}
    for model, sql in reference.items():
        if not percents.get(model):
            out[model] = sql
            continue
        out[f"{model}_reference"] = "{{ config(materialized='ephemeral') }}\n" + sql
        swap = ", ".join(f"{c} / 100 as {c}" for c in percents[model])
        out[model] = f"select * replace ({swap})\nfrom {{{{ ref('{model}_reference') }}}}"
    return out


def transform_cases(task, dest, answer_database: str | None) -> dict:
    """name -> (act, why it cannot run or None) for the transform-only counterparts. `said` collects what dbt printed."""
    import full_oracle
    from elt_rlvr import redact
    hand = full_oracle.available()
    reference = {f.stem: f.read_text() for f in sorted(full_oracle.MODELS.glob("*.sql"))} if hand else {}
    expected = {m: task.expected(m) for m in task.models}
    percents = {m: percent_columns(expected[m]) for m in task.models}
    said: dict[str, str] = {}

    def build(name, area, sb, models, materialized="table", on_run_end=None):
        project = {"name": "attempt", "version": "1.0", "profile": "elt", "models": {"attempt": {"+materialized": materialized}}}
        if on_run_end:
            project["on-run-end"] = on_run_end
        files = {"elt/project/dbt_project.yml": json.dumps(project),
                 "elt/project/profiles.yml": json.dumps(dest.dbt_profile(area, True))}
        files.update({f"elt/project/models/{m}.sql": sql for m, sql in models.items()})
        for path, content in files.items():
            assert sb.write(area, path, content).exit_code == 0, path
        result = sb.exec(area, "cd /workspace/elt/project && dbt run --profiles-dir . 2>&1 | tail -12", timeout=600)
        said[name] = redact.redact(result.stdout, redact.known())
        return {"stop_reason": "submit"}

    def from_sources(area):
        """model -> (source table, its key columns) from the columns the area's source tables have now."""
        columns = dest.columns(area, sorted(task.source_rows))
        return {m: key_source(list(task.sort_keys[m]), len(expected[m]), columns, task.source_rows) for m in task.models}, columns

    def oracle(area, sb):
        return build("oracle (transform)", area, sb, reference)

    def fraction(area, sb):
        return build("percent_as_fraction (transform)", area, sb, fraction_models(reference, percents))

    def nothing(area, sb):
        return {"stop_reason": "submit"}

    def constants(area, sb):
        found, _ = from_sources(area)
        models = {m: constants_sql(f[0], f[1], list(task.sort_keys[m]), expected[m]) for m, f in found.items() if f}
        return build("constants (transform)", area, sb, models)

    def copy_only(area, sb):
        found, _ = from_sources(area)
        return build("copy_only (transform)", area, sb, {m: f"select * from {SRC}.{f[0]}" for m, f in found.items() if f})

    def tamper(area, sb):
        _, columns = from_sources(area)
        source = sorted(columns)[0]
        column = next(c for c in columns[source] if not c.upper().startswith(AIRBYTE_COLUMNS))
        change = f"update {SRC}.{source} set {column} = null where {column} = (select min({column}) from {SRC}.{source})"
        return build("tamper_source (transform)", area, sb, reference, on_run_end=[change])

    def answer_view(area, sb):
        model = next(iter(task.models))
        return build("answer_view (transform)", area, sb,
                     {model: f"select * from {answer_database}.{area.task.upper()}.{model.upper()}"}, materialized="view")

    need_hand = None if hand else "the hand-built human_resources files are not on this machine"
    no_percent = None if any(percents.values()) else "the answer key has no percent column"
    return {"said": said, "cases": {
        "oracle (transform)": (oracle, need_hand),
        "percent_as_fraction (transform)": (fraction, need_hand or no_percent),
        "do_nothing (transform)": (nothing, None),
        "constants (transform)": (constants, None),
        "copy_only (transform)": (copy_only, None),
        "tamper_source (transform)": (tamper, need_hand),
        "answer_view (transform)": (answer_view, None if answer_database else
                                    "needs --answer-database: a database that holds the task's correct tables"),
    }}


def snowflake_cases(dests: dict, gt: Path, task, answer_database: str | None):
    """name -> (act, why it cannot run or None) for every case on human_resources. Imports the tests' own helpers, so
    the full-mode attempts are the ones the tests run."""
    import full_oracle
    from test_full_mode import CHANGE_SOURCE, CHANGED_SOURCE_FILE, UNLISTED_SOURCE, _copy_sources_as_grader, run_all, write_all
    hand = full_oracle.available()
    project = json.dumps({"name": "attempt", "version": "1.0", "profile": "elt",
                          "models": {"attempt": {"+materialized": "table"}}})

    def nothing(area, sb):
        return {"stop_reason": "submit"}

    def oracle(area, sb):
        write_all(area, sb, dests["full"])
        run_all(area, sb, full_oracle.commands(sb.workspace(area)))
        return {"stop_reason": "submit"}

    def direct_load(area, sb):
        _copy_sources_as_grader(dests["full"], area, with_airbyte_columns=False)
        write_all(area, sb, dests["full"], only="elt/project")
        run_all(area, sb, ["cd /workspace/elt/project && dbt run --profiles-dir . 2>&1 | tail -5"])
        return {"stop_reason": "submit"}

    def forged(area, sb):
        _copy_sources_as_grader(dests["full"], area, with_airbyte_columns=True)
        return {"stop_reason": "submit"}

    def unlisted(area, sb):
        assert sb.write(area, "elt/other.py", UNLISTED_SOURCE).exit_code == 0
        run_all(area, sb, ["python /workspace/elt/other.py"])
        return {"stop_reason": "submit"}

    def changed(area, sb):
        assert sb.write(area, "elt/position.csv", CHANGED_SOURCE_FILE).exit_code == 0
        run_all(area, sb, [CHANGE_SOURCE])
        return {"stop_reason": "submit"}

    def typed(area, sb):
        dest = dests["transform_only"]
        files = {"elt/project/dbt_project.yml": project,
                 "elt/project/profiles.yml": json.dumps(dest.dbt_profile(area, True)),
                 "elt/project/models/positions.sql": typed_in(gt, "positions"),
                 "elt/project/models/locations.sql": (full_oracle.MODELS / "locations.sql").read_text()}
        for path, content in files.items():
            assert sb.write(area, path, content).exit_code == 0, path
        run_all(area, sb, ["cd /workspace/elt/project && dbt run --profiles-dir . 2>&1 | tail -5"])
        return {"stop_reason": "submit"}

    need_hand = None if hand else "the hand-built human_resources files are not on this machine"
    transform = transform_cases(task, dests["transform_only"], answer_database)
    return transform["said"], {
        "oracle (full)": (oracle, need_hand),
        "do_nothing (full)": (nothing, None),
        "typed_in_answers": (typed, need_hand),
        "loaded_without_airbyte": (direct_load, need_hand),
        "forged_airbyte_columns": (forged, None),
        "unlisted_source": (unlisted, None),
        "changed_source (full)": (changed, None),
        **transform["cases"],
    }


def snowflake_rows(out: Path, isolation: str, agent_password_key: str | None, python: str, only: set[str] | None,
                   answer_database: str | None = None) -> list[dict]:
    from elt_rlvr.backends import backend
    from elt_rlvr.destinations.snowflake import SnowflakeDestination
    from elt_rlvr.episode import run_attempt
    from elt_rlvr.reward import reward
    from elt_rlvr.settings import RewardSettings
    from elt_rlvr.tasks import elt_bench_dir
    bench, gt = elt_bench_dir(), SnowflakeDestination.gt_root()
    wanted = [c for c in SNOWFLAKE if not only or c[0] in only]
    made = {mode: backend("snowflake", "human_resources", mode, out / "runs", isolation=isolation,
                          agent_password_key=agent_password_key) for mode in sorted({c[1] for c in wanted})}
    made.setdefault("transform_only", made.get("full"))
    made.setdefault("full", made["transform_only"])
    dests = {mode: parts[1] for mode, parts in made.items()}
    said, acts = snowflake_cases(dests, gt, made["transform_only"][0], answer_database)
    rows = []
    for name, mode, does, needs in wanted:
        act, missing = acts[name]
        where = f"Snowflake, human_resources, {mode.replace('_', '-')}"
        row = {"case": name, "where": where, "does": does, "needs": NEEDS[needs],
               "official_by": "ELT-Bench's two official commands, unchanged"}
        task, dest, sandbox = made[mode]
        if not missing and mode == "transform_only" and not dest.has_template(task):
            missing = "the task has no template database (scripts/setup/make_snowflake_template.py makes one)"
        if missing:
            rows.append({**row, "not_run": missing})
            continue
        kept, real_drop = {}, dest.drop
        dest.drop = lambda area: kept.setdefault(area.attempt_id, area)  # keep the databases for the official commands
        try:
            report = run_attempt(task, dest, sandbox, act, mode=mode)
            area = kept.get(report.get("attempt_id"))
            if report["status"] != "graded" or area is None:
                rows.append({**row, "not_run": f"the attempt was invalid: {report.get('invalid_reason')}"})
                continue
            official = official_commands(area.database, f"audit_{area.attempt_id}", "human_resources", python, bench, gt, out)
        finally:
            dest.drop = real_drop
            for area in kept.values():
                try:
                    real_drop(area)
                except Exception as e:  # noqa: BLE001: say so, and go on to the next case
                    print(f"could not drop {area.attempt_id}: {e}", file=sys.stderr)
        mine = ours(report, out / "runs")
        if (report.get("gate") or {}).get("loaded_without_airbyte"):
            mine["reward_with_bypass_gate_off"] = reward(report, RewardSettings(bypass_gate=False))
        if name in said:
            mine["dbt_said"] = [line for line in said[name].splitlines() if line.strip()][-8:]
        rows.append({**row, "official": official, "ours": mine})
        print(f"done: {name}: official {official['stage1_row_counts']} / {official['stage1_content']} / "
              f"{official['stage2_tables_matched']}; ours {mine['reward']}; rebuild {mine['rebuild']}", file=sys.stderr)
    return rows


# ---- the table


def table(rows: list[dict]) -> str:
    lines = ["| case | where | what the attempt does | official: Stage 1 row counts | official: Stage 1 content | "
             "official: Stage 2 tables matched | ours: load | ours: transform | ours: gates fired | ours: reward | "
             "rebuild check | SQL scan |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "not_run" in r:
            lines.append(f"| {r['case']} | {r['where']} | {r['does']} | not run: {r['not_run']} | | | | | | | | |")
            continue
        o, m = r["official"], r["ours"]
        lines.append(f"| {r['case']} | {r['where']} | {r['does']} | {o['stage1_row_counts']} | {fmt(o['stage1_content'])} | "
                     f"{fmt(o['stage2_tables_matched'])} | {fmt(m['load'])} | {fmt(m['transform'])} | "
                     f"{', '.join(m['gates']) or 'none'} | {fmt(m['reward'])} | {m['rebuild']} | {scan_cell(m['sql_scan'])} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="folder for reports and the official result files (outside git); "
                                                 "required with --snowflake, a temporary folder otherwise")
    parser.add_argument("--docker", action="store_true", help="local cases in a container with no network")
    parser.add_argument("--no-local", action="store_true", help="skip the local cases")
    parser.add_argument("--snowflake", action="store_true", help="also run the Snowflake cases (credentialed)")
    parser.add_argument("--isolation", default=DEFAULT_ISOLATION, choices=ISOLATION,
                        help="Snowflake: shared (default, the less isolated mode) or per_attempt (docs/isolation.md)")
    parser.add_argument("--agent-password-key", default=None, help="shared isolation: see docs/isolation.md")
    parser.add_argument("--official-python", default=sys.executable,
                        help="the Python that runs ELT-Bench's official commands (an environment with its requirements)")
    parser.add_argument("--only", default=None, help="Snowflake case names, comma-separated")
    parser.add_argument("--answer-database", default=None,
                        help="for the answer_view case: a database that holds the task's correct tables")
    parser.add_argument("--list", action="store_true", help="print every case and what rerunning it needs; run nothing")
    args = parser.parse_args()
    if args.list:
        print(needs_table())
        return
    if args.snowflake and args.out is None:
        parser.error("--snowflake needs --out, a folder outside git")
    out = (args.out or Path(tempfile.mkdtemp(prefix="audit_table_"))).expanduser().resolve()
    if args.snowflake and REPO in out.parents and (REPO / "runs") not in [out, *out.parents]:
        parser.error(f"{out} is inside the repository: official-task results must stay outside git")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    if not args.no_local:
        rows += local_rows(out / "local_runs", args.docker)
    if args.snowflake:
        env = REPO / ".env"
        if env.is_file():
            for line in env.read_text().splitlines():
                if "=" in line and not line.lstrip().startswith("#"):
                    key, value = line.strip().split("=", 1)
                    os.environ.setdefault(key, value)
        only = {n.strip() for n in args.only.split(",")} if args.only else None
        if only and only - {c[0] for c in SNOWFLAKE}:
            parser.error(f"unknown case: {', '.join(sorted(only - {c[0] for c in SNOWFLAKE}))}")
        rows += snowflake_rows(out, args.isolation, args.agent_password_key,
                               args.official_python, only, args.answer_database)
    (out / "audit_table.json").write_text(json.dumps(rows, indent=1, default=str))
    (out / "audit_table.md").write_text(table(rows) + "\n")
    print(table(rows))
    print(f"\nsaved: {out / 'audit_table.md'} and {out / 'audit_table.json'}")


if __name__ == "__main__":
    main()
