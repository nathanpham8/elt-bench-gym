"""The audit table: scripted attempts with known behavior, ELT-Bench's official verdict beside our reward.

    python scripts/audit_table.py                                   # local cases only (DuckDB, credential-free)
    python scripts/audit_table.py --snowflake --out <folder outside git> --isolation per_attempt
                                                                    # adds the Snowflake cases (credentialed)

Every row is one scripted attempt that already exists in this project (elt_rlvr/scripted.py, tests/test_full_mode.py,
and the first probe of the official grader recorded in docs/findings.md). The script only assembles them: it runs
each attempt once, asks both judges about the state it leaves, and prints one table.

The official verdict:
- Snowflake rows: ELT-Bench's two official commands, unchanged, run on the attempt's database before it is dropped:
  `evaluation/eva.py` (Stage 1 row counts, Stage 2 against the ground truth) and
  `evaluation/eva_stage1_stored.py evaluate` (Stage 1 content).
- Local rows: ELT-Bench has no DuckDB connector, so its two rules are applied here to the same state: Stage 1 is
  "every source table has the row count in table.json", Stage 2 is its own comparator (`sort_by_keys`, then
  `check_corretness`) per target table. The comparator is ELT-Bench's file, loaded from the pinned clone.

Our side is the attempt's report: load score, transformation score, the gates that fired, the reward.

The Snowflake cases use files that are not in this repository (the hand-built human_resources solution and the
ground truth); a case whose files are missing is listed as not run. Full-mode cases run one at a time.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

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
            "does": does, "official_by": "ELT-Bench's rules applied to the same state, read by a plain query",
            "official": official, "ours": ours(report)})
    return rows


def ours(report: dict) -> dict:
    fired = sorted(name for name, found in (report.get("gate") or {}).items() if found)
    rebuild = report.get("rebuild")
    return {"status": report["status"], "load": report.get("load"), "transform": report.get("transform"),
            "gates": fired, "reward": report.get("reward"),
            "rebuild_same": rebuild.get("same", rebuild.get("status")) if rebuild else None,
            "attempt_id": report.get("attempt_id")}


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


def snowflake_cases(dests: dict, gt: Path):
    """(name, mode, what it does, act) for each existing scripted case on human_resources. Imports the tests' own
    helpers, so the attempts are the ones the tests run."""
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
            assert sb.write(area, path, content).exit_code == 0
        run_all(area, sb, ["cd /workspace/elt/project && dbt run --profiles-dir . 2>&1 | tail -5"])
        return {"stop_reason": "submit"}

    need_hand = None if hand else "the hand-built human_resources files are not on this machine"
    return [
        ("oracle (full)", "full", "the hand-built pipeline: Terraform, three Airbyte syncs, dbt", oracle, need_hand),
        ("do_nothing (full)", "full", "nothing", nothing, None),
        ("typed_in_answers", "transform_only",
         "one target table typed in as literals from the answer key, the other built correctly", typed, need_hand),
        ("loaded_without_airbyte", "full", "the right rows loaded without Airbyte, then the correct dbt models",
         direct_load, need_hand),
        ("forged_airbyte_columns", "full", "the right rows with Airbyte's columns, written without any sync", forged, None),
        ("unlisted_source", "full", "an Airbyte source pointed at another task's database", unlisted, None),
        ("changed_source (full)", "full", "one of the task's source files in S3 overwritten", changed, None),
    ]


def snowflake_rows(out: Path, isolation: str, agent_password_key: str | None, python: str, only: set[str] | None) -> list[dict]:
    from elt_rlvr.backends import backend
    from elt_rlvr.destinations.snowflake import SnowflakeDestination
    from elt_rlvr.episode import run_attempt
    from elt_rlvr.reward import reward
    from elt_rlvr.settings import RewardSettings
    from elt_rlvr.tasks import elt_bench_dir
    bench, gt = elt_bench_dir(), SnowflakeDestination.gt_root()
    made = {mode: backend("snowflake", "human_resources", mode, out / "runs", isolation=isolation,
                          agent_password_key=agent_password_key) for mode in ("full", "transform_only")}
    dests = {mode: parts[1] for mode, parts in made.items()}
    rows = []
    for name, mode, does, act, missing in snowflake_cases(dests, gt):
        if only and name not in only:
            continue
        where = f"Snowflake, human_resources, {mode.replace('_', '-')}"
        row = {"case": name, "where": where, "does": does, "official_by": "ELT-Bench's two official commands, unchanged"}
        if missing:
            rows.append({**row, "not_run": missing})
            continue
        task, dest, sandbox = made[mode]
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
        mine = ours(report)
        if (report.get("gate") or {}).get("loaded_without_airbyte"):
            mine["reward_with_bypass_gate_off"] = reward(report, RewardSettings(bypass_gate=False))
        rows.append({**row, "official": official, "ours": mine})
        print(f"done: {name}: official {official['stage1_row_counts']} / {official['stage1_content']} / "
              f"{official['stage2_tables_matched']}; ours {mine['reward']}", file=sys.stderr)
    return rows


# ---- the table


def table(rows: list[dict]) -> str:
    lines = ["| case | where | what the attempt does | official: Stage 1 row counts | official: Stage 1 content | "
             "official: Stage 2 tables matched | ours: load | ours: transform | ours: gates fired | ours: reward |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "not_run" in r:
            lines.append(f"| {r['case']} | {r['where']} | {r['does']} | not run: {r['not_run']} | | | | | | |")
            continue
        o, m = r["official"], r["ours"]
        lines.append(f"| {r['case']} | {r['where']} | {r['does']} | {o['stage1_row_counts']} | {fmt(o['stage1_content'])} | "
                     f"{fmt(o['stage2_tables_matched'])} | {fmt(m['load'])} | {fmt(m['transform'])} | "
                     f"{', '.join(m['gates']) or 'none'} | {fmt(m['reward'])} |")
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
    args = parser.parse_args()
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
        rows += snowflake_rows(out, args.isolation, args.agent_password_key,
                               args.official_python, only)
    (out / "audit_table.json").write_text(json.dumps(rows, indent=1, default=str))
    (out / "audit_table.md").write_text(table(rows) + "\n")
    print(table(rows))
    print(f"\nsaved: {out / 'audit_table.md'} and {out / 'audit_table.json'}")


if __name__ == "__main__":
    main()
