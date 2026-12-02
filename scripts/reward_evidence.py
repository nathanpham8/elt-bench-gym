"""Reward evidence: every mutant of the wall_fasteners solution (ELT-Bench's mutate.py, all nine operators, no
sampling), plus the seven scripted attempts, each run as a real attempt (dbt run, grader, reward).

A mutant attempt is the oracle's dbt project with ONE model replaced by the mutant; the other model stays correct.
Pass/fail is the benchmark's view: 1 only if every table fully matches.

    python scripts/reward_evidence.py [--out docs/reward_evidence.md]
"""

import argparse
import collections
import json
import statistics
import sys
import tempfile
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
warnings.simplefilter("ignore")

from elt_rlvr.destinations.duckdb import DuckDBDestination  # noqa: E402
from elt_rlvr.episode import run_attempt  # noqa: E402
from elt_rlvr.grader import official  # noqa: E402
from elt_rlvr.local_run import run_all  # noqa: E402
from elt_rlvr.reward import table_score  # noqa: E402
from elt_rlvr.sandbox import LocalSandbox  # noqa: E402
from elt_rlvr.scripted import ATTEMPTS, act_for  # noqa: E402
from elt_rlvr.tasks import elt_bench_dir, load_local_task  # noqa: E402

MODELS = ("wall_system_market", "fastener_type_opportunity")


def mutants():
    sys.path[1:1] = [str(elt_bench_dir() / "evaluation/mutation_testing"), str(REPO / "scripts/checks")]
    import mutate
    import sqlglot
    from wf_common import load, solution
    con = load()
    cols = collections.defaultdict(list)
    for t, c, d in con.execute("select table_name, column_name, data_type from information_schema.columns "
                               "where table_catalog='elt' and table_schema='wall_fasteners' order by ordinal_position").fetchall():
        cols[f"ELT.WALL_FASTENERS.{t}".upper()].append((c.upper(), d))
    for m in MODELS:
        for mu in mutate.mutants(solution(m), cols, per_operator=10**6):
            yield m, mu["operator"], mu["description"], sqlglot.transpile(mu["sql"], read="snowflake", write="duckdb")[0]


def act_with(model, sql):
    """The oracle's project with one model swapped for a mutant."""
    oracle = act_for("oracle")
    def act(area, sandbox):
        ATTEMPTS["_mutant"] = {"models": {**ATTEMPTS["oracle"]["models"], model: sql}}
        try:
            return act_for("_mutant")(area, sandbox)
        finally:
            ATTEMPTS.pop("_mutant")
    return act if sql else oracle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    official()
    task = load_local_task("wall_fasteners")
    rows = []
    with tempfile.TemporaryDirectory() as runs:
        dest = DuckDBDestination(Path(runs))
        sandbox = LocalSandbox(dest)
        for m, op, desc, sql in mutants():
            r = run_attempt(task, dest, sandbox, act_with(m, sql), rebuild=False)
            t = r["tables"][m]
            rows.append({"model": m, "operator": op, "mutant": desc, "status": t["status"], "table_score": table_score(t),
                         "reward": r["reward"], "pass": all(x.get("match") for x in r["tables"].values()),
                         "invalid": r["status"] == "invalid",
                         "cell_count_disagrees": t.get("cell_count_disagrees", [])})
            print(f"{op:14} {m:26} reward {r['reward']:.4f} {t['status']:8} {desc[:60]}", flush=True)
        scripted = run_all(Path(runs) / "scripted")
    by_op = collections.defaultdict(list)
    for x in rows:
        by_op[x["operator"]].append(x)
    lines = ["| operator | mutants | reward mean | reward range | errors (dbt failed) | 0 under pass/fail | 0 under our reward |",
             "|---|---|---|---|---|---|---|"]
    for op, xs in by_op.items():
        rw = [x["reward"] for x in xs]
        lines.append(f"| {op} | {len(xs)} | {statistics.mean(rw):.3f} | {min(rw):.3f} to {max(rw):.3f} | "
                     f"{sum(x['status'] == 'missing' for x in xs)} | {sum(not x['pass'] for x in xs)} | {sum(r == 0 for r in rw)} |")
    allr = [x["reward"] for x in rows]
    lines.append(f"| **all mutants** | {len(rows)} | {statistics.mean(allr):.3f} | {min(allr):.3f} to {max(allr):.3f} | "
                 f"{sum(x['status'] == 'missing' for x in rows)} | {sum(not x['pass'] for x in rows)} | {sum(r == 0 for r in allr)} |")
    lines += ["", "| scripted attempt | reward | pass/fail |", "|---|---|---|"]
    for n, r in scripted.items():
        lines.append(f"| {n} | {r['reward']:.4f} | {int(all(t.get('match') for t in r['tables'].values()))} |")
    distinct = sorted({round(x["reward"], 4) for x in rows if not x["pass"]})
    lines += ["", f"Distinct reward values among failing mutants: {len(distinct)} ({', '.join(map(str, distinct))}).",
              f"Tables where a full cell count disagrees with the official column verdict: "
              f"{sum(bool(x['cell_count_disagrees']) for x in rows)}.",
              f"Invalid attempts: {sum(x['invalid'] for x in rows) + sum(r['status'] == 'invalid' for r in scripted.values())}."]
    text = "\n".join(lines)
    print("\n" + text)
    if args.out:
        args.out.write_text(text + "\n")
        (args.out.with_suffix(".json")).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
