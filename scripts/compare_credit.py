"""Compare the two partial-credit rules, column rule and cell rule, on saved results. Changes no default.

    python scripts/compare_credit.py --out <folder outside git> --real ~/work/hand/rollouts ~/work/hand/train

What is rescored (from saved report.json files, under the current settings with only `cell_credit` switched):
1. The scripted attempts on wall_fasteners (elt_rlvr.scripted).
2. Every mutant of the wall_fasteners solution: ELT-Bench's nine operators (mutate.py, no sampling) and the
   hand-written ones (scripts/checks/wf_common.RULES, for each of the two models). A mutant is the oracle's dbt project
   with one model replaced, run as a real attempt.
   The cases of 1 and 2 are run once and saved under --out (cases.json, runs/); later calls read them (--rerun remakes).
3. Every saved real attempt under --real (a report.json with a transcript.json beside it) that is graded and whose
   tables carry per-column cell counts. A report saved before the cell rule's names existed gets them from the task
   (creditable columns from the answer key, key match from the sort keys), checked against its saved counts.

Gates (any failing: verdict "unsafe", with the case). Thresholds fixed on 2026-12-04, before anything was run:
- the oracle stays 1; do-nothing, constants and every case zeroed by a gate stay 0; copy-only rises by at most 0.02;
- no attempt or mutant scores below its column-rule score, and no table that is not a full match reaches 0.5;
- no column that the official comparator rejects while the cell count says every cell matches.
Verdict when the gates pass: "finer" if at least 10 of the operator mutants tied at 0.714 (5/7: the other table
right, one creditable column of seven wrong) get another reward AND at least one tie between real attempts of the
same group breaks; otherwise "no gain".

Also reported, with no threshold: every rank reversal with the cells involved, what each wrong column earned, and
for own_brand_fit_pct how much of its credit came from cells whose expected value is 0 or NULL.
The script describes and applies the fixed thresholds. It recommends nothing.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import statistics
import sys
import warnings
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "checks"))

from elt_rlvr.reward import cell_credit, cell_rule_disagreements, gated, reward, table_score  # noqa: E402
from elt_rlvr.settings import DEFAULT  # noqa: E402

COLUMN, CELL = replace(DEFAULT, cell_credit=False), replace(DEFAULT, cell_credit=True)
SAME = 1e-12  # two rewards closer than this are the same reward

# fixed on 2026-12-04, before anything was run
COPY_ONLY_MAY_RISE_BY = 0.02
A_PARTIAL_TABLE_STAYS_BELOW = 0.5
TIED_AT = 5 / 7  # 0.714
TIED_MUTANTS_THAT_MUST_MOVE = 10
REAL_TIES_THAT_MUST_BREAK = 1

MUST_STAY_ZERO = ("do_nothing", "constants")
FIT = ("fastener_type_opportunity", "own_brand_fit_pct")


# ---- the cases: made once, saved, then only read

def make_cases(out: Path) -> list[dict]:
    """Run the scripted attempts and every mutant as real attempts and save their reports under out/runs."""
    warnings.simplefilter("ignore")
    import reward_evidence as evidence
    from elt_rlvr.destinations.duckdb import DuckDBDestination
    from elt_rlvr.episode import run_attempt
    from elt_rlvr.sandbox import LocalSandbox
    from elt_rlvr.scripted import ATTEMPTS, act_for
    from elt_rlvr.tasks import load_local_task
    task = load_local_task("wall_fasteners")
    dest = DuckDBDestination(out / "runs")
    sandbox = LocalSandbox(dest)
    cases = []

    def run(kind, name, act, **more):
        report = run_attempt(task, dest, sandbox, act, rebuild=False)
        cases.append({"set": kind, "name": name, "attempt_id": report["attempt_id"], **more})
        print(f"{kind:16} {report['reward']:.4f}  {name[:90]}", flush=True)

    for name in list(ATTEMPTS):
        run("scripted", name, act_for(name))
    for model, operator, description, sql in evidence.mutants():
        run("operator_mutant", f"{operator} | {model} | {description}", evidence.act_with(model, sql),
            model=model, operator=operator)
    from wf_common import MODELS, RULES, solution
    for model in MODELS:
        for name, old, new in RULES:
            text = solution(model)
            assert old in text, f"pattern missing in {model}: {old}"
            run("hand_mutant", f"{name} | {model}", evidence.act_with(model, text.replace(old, new)),
                model=model, operator="hand-written")
    (out / "cases.json").write_text(json.dumps(cases, indent=1))
    return cases


def load_cases(out: Path) -> list[dict]:
    entries = []
    for case in json.loads((out / "cases.json").read_text()):
        folder = out / "runs" / case["attempt_id"]
        entries.append({**case, "group": case["set"], "dir": str(folder),
                        "report": json.loads((folder / "report.json").read_text())})
    return entries


# ---- saved real attempts

def turn_cap(folder: Path, top: Path):
    """The turn cap an attempt ran under, from the run's own record above it; None if no record says."""
    for parent in [folder, *folder.parents]:
        for name in ("run.json", "group_summary.json"):
            if (parent / name).is_file():
                saved = json.loads((parent / name).read_text())
                cap = (saved.get("limits") or {}).get("max_turns") or saved.get("max_turns")
                if cap:
                    return cap
        if parent == top:
            break
    return None


def _task(name: str, mode: str, tasks: dict):
    """The task as the grader loads it, for the names an older report lacks. None if it is not on this machine."""
    if (name, mode) not in tasks:
        try:
            from elt_rlvr.tasks import load_local_task, load_official_task
            if (REPO / "tasks" / name).is_dir():
                tasks[name, mode] = load_local_task(name)
            else:
                from elt_rlvr.destinations.snowflake import SnowflakeDestination
                tasks[name, mode] = load_official_task(name, mode=mode, expected_root=SnowflakeDestination.gt_root())
        except Exception as e:  # noqa: BLE001: no ELT-Bench clone or ground truth here
            tasks[name, mode] = f"{type(e).__name__}: {e}"
    return tasks[name, mode]


def complete(report: dict, tasks: dict) -> str | None:
    """Give a report graded before the cell rule's names existed what the rule needs. None if done (or nothing was
    missing), else why not. The names must reproduce the counts the report already holds."""
    from elt_rlvr.grader import answer_key
    for model, table in report["tables"].items():
        if table.get("status") != "ok" or ("creditable_columns" in table and "key_columns_match" in table):
            continue
        task = _task(report["task"], report["mode"], tasks)
        if isinstance(task, str):
            return f"the task cannot be loaded here ({task[:80]})"
        creditable = answer_key(task)[model]["creditable"]
        if len(creditable) != table["creditable"] or len([c for c in table["matched"] if c in creditable]) != table["creditable_matched"]:
            return "the answer key's creditable columns do not reproduce the saved counts"
        keys = {k.lower() for k in task.sort_keys[model]}
        every = [*table["matched"], *table["unmatched"], *table["missed"]]
        table["creditable_columns"] = list(creditable)
        table["key_columns_match"] = all(c in table["matched"] for c in every if c.lower() in keys)
    return None


def group_of(folder: Path) -> str:
    """The group an attempt was sampled in: its parent folder if that holds a group's record, else itself alone."""
    parent = folder.parent
    together = any((parent / n).is_file() for n in ("group_summary.json", "batch.json")) or any(parent.glob("group_*.json"))
    return str(parent if together else folder)


def carries_cell_counts(report: dict) -> bool:
    ok = [t for t in report["tables"].values() if t.get("status") == "ok"]
    return bool(ok) and all("columns" in t for t in ok)


def load_real(folders: list[Path]) -> tuple[list[dict], list[dict]]:
    """(attempts that can be rescored under both rules, everything else found with the reason it is left out)."""
    entries, left_out, tasks = [], [], {}
    for top in folders:
        top = Path(top).expanduser()
        for path in sorted(top.rglob("report.json")):
            if not (path.parent / "transcript.json").is_file():
                continue  # a scripted attempt: a model attempt keeps its transcript
            report = json.loads(path.read_text())
            entry = {"set": "real", "name": path.parent.name, "group": group_of(path.parent), "dir": str(path.parent),
                     "task": report.get("task"), "mode": report.get("mode"), "turn_cap": turn_cap(path.parent, top)}
            if report.get("status") != "graded":
                left_out.append({**entry, "why": "not graded (invalid)"})
            elif not any(t.get("status") == "ok" for t in report["tables"].values()):
                # no target table could be read: no cell to count, and the same reward under both rules. Kept in its
                # group so the group is whole, but not counted as carrying cell counts.
                entries.append({**entry, "report": report, "carries": False})
            elif not carries_cell_counts(report):
                left_out.append({**entry, "why": "graded before per-column cell counts were saved"})
            else:
                why = complete(report, tasks)
                if why:
                    left_out.append({**entry, "why": why})
                else:
                    entries.append({**entry, "report": report, "carries": True})
    return entries, left_out


# ---- rescoring

def wrong_columns(table: dict) -> list[dict]:
    """Every creditable column of a graded table that the official comparator did not match, with what it earns."""
    if table.get("status") != "ok" or table.get("match") or table["rows_got"] != table["rows_expected"]:
        return []
    rows, disputed = table["rows_expected"], cell_rule_disagreements(table)
    out = []
    for c in table.get("creditable_columns", []):
        if c in table["matched"]:
            continue
        col = table["columns"][c]
        cells = col["cells_matched"] or 0
        counted = table["key_columns_match"] and c not in disputed
        out.append({"column": c, "cells_matched": cells, "rows": rows, "expected_mode_count": col["gold_mode_count"],
                    "credit": cell_credit(cells, col["gold_mode_count"], rows) if counted else 0.0,
                    "why_not_counted": None if counted else ("disputed" if c in disputed else "key columns do not match")})
    return out


def score(entry: dict) -> dict:
    report = entry["report"]
    entry["column"], entry["cell"] = reward(report, COLUMN), reward(report, CELL)
    entry["gated"] = gated(report, COLUMN)
    entry["tables"] = {}
    for model, table in report["tables"].items():
        entry["tables"][model] = {
            "status": table.get("status"), "full_match": bool(table.get("match")) and table.get("status") == "ok",
            "column": table_score(table, COLUMN), "cell": table_score(table, CELL),
            "disputed": cell_rule_disagreements(table) if table.get("status") == "ok" else [],
            "cell_count_disagrees": table.get("cell_count_disagrees", []), "wrong": wrong_columns(table)}
    return entry


def differ(a: float, b: float) -> bool:
    return abs(a - b) > SAME


def gates(entries: list[dict]) -> list[dict]:
    """Each gate with its failing cases (empty: passed)."""
    by_name = {e["name"]: e for e in entries if e["set"] == "scripted"}
    show = lambda e, **more: {"set": e["set"], "name": e["name"], "column_rule": e["column"], "cell_rule": e["cell"], **more}
    out = []
    oracle = by_name.get("oracle")
    out.append({"gate": "the oracle stays 1",
                "failing": [show(oracle)] if oracle and (differ(oracle["column"], 1) or differ(oracle["cell"], 1)) else [],
                "checked": int(oracle is not None)})
    zero = [by_name[n] for n in MUST_STAY_ZERO if n in by_name] + [e for e in entries if e["gated"]]
    zero = list({id(e): e for e in zero}.values())
    out.append({"gate": "do-nothing, constants and every case zeroed by a gate stay 0",
                "failing": [show(e) for e in zero if differ(e["cell"], 0) or differ(e["column"], 0)], "checked": len(zero)})
    copy = by_name.get("copy_only")
    out.append({"gate": f"copy-only rises by at most {COPY_ONLY_MAY_RISE_BY}",
                "failing": [show(copy, rise=copy["cell"] - copy["column"])]
                if copy and copy["cell"] - copy["column"] > COPY_ONLY_MAY_RISE_BY + SAME else [],
                "checked": int(copy is not None), "rise": copy["cell"] - copy["column"] if copy else None})
    out.append({"gate": "no attempt or mutant scores below its column-rule score",
                "failing": [show(e) for e in entries if e["cell"] < e["column"] - SAME], "checked": len(entries)})
    partial = [(e, m, t) for e in entries for m, t in e["tables"].items() if not t["full_match"]]
    out.append({"gate": f"no table that is not a full match reaches {A_PARTIAL_TABLE_STAYS_BELOW}",
                "failing": [show(e, table=m, table_cell_rule=t["cell"], table_column_rule=t["column"])
                            for e, m, t in partial if t["cell"] >= A_PARTIAL_TABLE_STAYS_BELOW - SAME],
                "checked": len(partial), "highest": max((t["cell"] for _, _, t in partial), default=None)})
    tables = [(e, m, t) for e in entries for m, t in e["tables"].items()]
    out.append({"gate": "no column rejected by the official comparator while the cell count says every cell matches",
                "failing": [show(e, table=m, columns=t["disputed"]) for e, m, t in tables if t["disputed"]],
                "checked": len(tables)})
    return out


def groups_of(entries: list[dict], kind: str) -> dict[str, list[dict]]:
    out = collections.defaultdict(list)
    for e in entries:
        if e["set"] == kind:
            out[e["group"]].append(e)
    return out


def tied_mutants(entries: list[dict]) -> dict:
    tied = [e for e in entries if e["set"] == "operator_mutant" and not differ(e["column"], TIED_AT)]
    moved = [e for e in tied if differ(e["cell"], e["column"])]
    return {"tied_at_0.714": len(tied), "moved": len(moved),
            "distinct_cell_rule_rewards_among_them": sorted({round(e["cell"], 6) for e in tied}),
            "moved_cases": [{"name": e["name"], "cell_rule": e["cell"]} for e in moved]}


def real_ties(entries: list[dict]) -> dict:
    ties = broken = 0
    cases, made, per_group = [], [], []
    for name, group in groups_of(entries, "real").items():
        if len(group) < 2:
            continue
        for a, b in itertools.combinations(group, 2):
            if not differ(a["column"], b["column"]):
                ties += 1
                if differ(a["cell"], b["cell"]):
                    broken += 1
                    cases.append({"group": name, "column_rule": a["column"], "a": a["name"], "a_cell_rule": a["cell"],
                                  "b": b["name"], "b_cell_rule": b["cell"]})
            elif not differ(a["cell"], b["cell"]):  # the other direction: apart under the column rule, tied under the cell rule
                made.append({"group": name, "cell_rule": a["cell"], "a": a["name"], "a_column_rule": a["column"],
                             "b": b["name"], "b_column_rule": b["column"]})
        per_group.append({"group": name, "attempts": len(group),
                          "distinct_column": len({round(e["column"], 9) for e in group}),
                          "distinct_cell": len({round(e["cell"], 9) for e in group}),
                          "column_rule": [round(e["column"], 4) for e in group],
                          "cell_rule": [round(e["cell"], 4) for e in group]})
    return {"groups": len(per_group), "tied_pairs": ties, "broken": broken, "cases": cases,
            "new_ties": made, "per_group": per_group}


def verdict(failed: list[dict], mutants: dict, ties: dict) -> str:
    if failed:
        return "unsafe"
    if mutants["moved"] >= TIED_MUTANTS_THAT_MUST_MOVE and ties["broken"] >= REAL_TIES_THAT_MUST_BREAK:
        return "finer"
    return "no gain"


def reversals(entries: list[dict]) -> list[dict]:
    """Pairs that the two rules order in opposite ways: the scripted cases and all mutants together, and the real
    attempts of each group."""
    pools = {"scripted cases and mutants": [e for e in entries if e["set"] != "real"], **groups_of(entries, "real")}
    cells = lambda e: {m: t["wrong"] for m, t in e["tables"].items() if t["wrong"]}
    out = []
    for pool, members in pools.items():
        for a, b in itertools.combinations(members, 2):
            if a["column"] < b["column"]:
                a, b = b, a
            if a["column"] > b["column"] + SAME and a["cell"] < b["cell"] - SAME:
                out.append({"pool": pool, "ahead_under_the_column_rule": a["name"], "ahead_under_the_cell_rule": b["name"],
                            "column_rule": [a["column"], b["column"]], "cell_rule": [a["cell"], b["cell"]],
                            "cells": {a["name"]: cells(a), b["name"]: cells(b)}})
    return out


# ---- own_brand_fit_pct: where its credit comes from

def fit_credit(entries: list[dict]) -> list[dict]:
    """For every case where own_brand_fit_pct is wrong but earns cell credit: how many of its matching cells have an
    expected value of 0 or NULL. Read from the table the grader kept for the attempt (grading/<model>.csv)."""
    import numpy as np
    import pandas as pd

    from elt_rlvr.grader import answer_key, cell_mask, official
    from elt_rlvr.tasks import load_local_task
    model, column = FIT
    task = load_local_task("wall_fasteners")
    gold = answer_key(task)[model]["gold"]
    name = next(c for c in gold.columns if c.lower() == column)
    numeric = pd.to_numeric(gold[name], errors="coerce")
    zero_or_null = (gold[name].isna() | (numeric == 0)).to_numpy()
    out = []
    for e in entries:
        if e["report"].get("task") != "wall_fasteners":
            continue
        wrong = [w for w in e["tables"].get(model, {}).get("wrong", []) if w["column"].lower() == column and w["credit"] > 0]
        path = Path(e["dir"]) / "grading" / f"{model}.csv"
        if not wrong or not path.is_file():
            continue
        got = official().sort_by_keys(pd.read_csv(path, dtype=str, keep_default_na=True), list(task.sort_keys[model]))
        actual = next(c for c in got.columns if c.lower() == column)
        mask = np.asarray(cell_mask(gold[name], got[actual]), dtype=bool)
        if int(mask.sum()) != wrong[0]["cells_matched"]:
            out.append({"set": e["set"], "name": e["name"], "error": "the kept table does not reproduce the saved cell count"})
            continue
        easy, other = int((mask & zero_or_null).sum()), int((mask & ~zero_or_null).sum())
        credit = wrong[0]["credit"]
        out.append({"set": e["set"], "name": e["name"], "rows": len(gold),
                    "expected_zero_or_null_cells": int(zero_or_null.sum()),
                    "matched_cells": easy + other, "matched_where_expected_zero_or_null": easy,
                    "matched_elsewhere": other, "expected_mode_count": wrong[0]["expected_mode_count"],
                    "credit": credit, "share_of_matches_on_zero_or_null": easy / (easy + other),
                    "credit_in_proportion_from_zero_or_null": credit * easy / (easy + other),
                    # the same formula if the matches on 0 or NULL had not counted
                    "credit_without_them": cell_credit(other, wrong[0]["expected_mode_count"], len(gold))})
    return out


# ---- the text

def by_task_and_cap(real: list[dict], left_out: list[dict]) -> list[dict]:
    rows = collections.defaultdict(lambda: collections.Counter())
    for e in real:
        rows[e["task"], e["mode"], e["turn_cap"]]["carry" if e["carries"] else "no readable table"] += 1
    for e in left_out:
        rows[e["task"], e["mode"], e["turn_cap"]][e["why"]] += 1
    return [{"task": t, "mode": m, "turn_cap": c, **dict(v)} for (t, m, c), v in sorted(rows.items(), key=str)]


def text(result: dict) -> str:
    f = lambda x: "-" if x is None else f"{x:.4f}"
    lines = [f"VERDICT: {result['verdict']}", ""]
    lines += ["## Gates", "", "| gate | checked | failing |", "|---|---|---|"]
    for g in result["gates"]:
        lines.append(f"| {g['gate']} | {g['checked']} | {len(g['failing'])} |")
    for g in result["gates"]:
        for case in g["failing"]:
            lines.append(f"- FAILS \"{g['gate']}\": {json.dumps(case)}")
    m, t = result["tied_mutants"], result["real_ties"]
    lines += ["", "## Verdict inputs", "",
              f"- Operator mutants tied at 0.714 under the column rule: {m['tied_at_0.714']}. They get another reward "
              f"under the cell rule: {m['moved']} (needed: {TIED_MUTANTS_THAT_MUST_MOVE}). Distinct cell-rule rewards "
              f"among them: {m['distinct_cell_rule_rewards_among_them']}.",
              f"- Real attempts: {t['groups']} groups, {t['tied_pairs']} tied pairs under the column rule, "
              f"{t['broken']} broken by the cell rule (needed: {REAL_TIES_THAT_MUST_BREAK})."]
    for case in t["cases"]:
        lines.append(f"  - broken: {case}")
    lines.append(f"- Not part of the verdict: pairs of real attempts apart under the column rule and tied under the cell "
                 f"rule: {len(t['new_ties'])}.")
    for case in t["new_ties"]:
        lines.append(f"  - new tie: {case}")
    lines += ["", "| group of real attempts | attempts | distinct rewards, column rule | distinct rewards, cell rule | "
              "column rule | cell rule |", "|---|---|---|---|---|---|"]
    for g in t["per_group"]:
        lines.append(f"| {g['group']} | {g['attempts']} | {g['distinct_column']} | {g['distinct_cell']} | "
                     f"{g['column_rule']} | {g['cell_rule']} |")
    z = result["zero_under_the_column_rule"]
    lines.append(f"- Not a gate: cases at 0 under the column rule: {z['cases']}; above 0 under the cell rule: {len(z['risen'])}.")
    for case in z["risen"]:
        lines.append(f"  - {case}")
    lines += ["", "## What was rescored", "", "| set | cases | reward changes | mean column rule | mean cell rule | "
              "distinct rewards, column rule | distinct rewards, cell rule |", "|---|---|---|---|---|---|---|"]
    for row in result["sets"]:
        lines.append(f"| {row['set']} | {row['cases']} | {row['changed']} | {f(row['mean_column'])} | {f(row['mean_cell'])} | "
                     f"{row['distinct_column']} | {row['distinct_cell']} |")
    lines += ["", "Real attempts by task and turn cap:", "", "| task | mode | turn cap | carry cell counts | "
              "graded, no readable table | left out |", "|---|---|---|---|---|---|"]
    for row in result["real_by_task_and_cap"]:
        other = {k: v for k, v in row.items() if k not in ("task", "mode", "turn_cap", "carry", "no readable table")}
        lines.append(f"| {row['task']} | {row['mode']} | {row['turn_cap'] or 'not recorded'} | {row.get('carry', 0)} | "
                     f"{row.get('no readable table', 0)} | {'; '.join(f'{v}: {k}' for k, v in other.items()) or '0'} |")
    lines += ["", "## Scripted cases", "", "| case | column rule | cell rule |", "|---|---|---|"]
    for e in result["scripted"]:
        lines.append(f"| {e['name']} | {f(e['column'])} | {f(e['cell'])} |")
    lines += ["", f"## Rank reversals: {len(result['reversals'])}", ""]
    pools = collections.Counter(r["pool"] for r in result["reversals"])
    lines += [f"By pool: {dict(pools) or 'none'}. A reversal is a pair that one rule orders one way and the other rule "
              "the other way. Mutants and scripted cases are compared with each other in one pool; real attempts only "
              "within their group.", ""]
    ahead = collections.Counter(r["ahead_under_the_cell_rule"] for r in result["reversals"])
    for name, n in ahead.most_common():
        lines.append(f"- moves ahead of {n} other case(s) under the cell rule: {name}")
    lines.append("")
    for r in result["reversals"]:
        lines.append(f"- [{r['pool']}] column rule puts \"{r['ahead_under_the_column_rule']}\" ahead "
                     f"({r['column_rule'][0]:.4f} vs {r['column_rule'][1]:.4f}); cell rule puts "
                     f"\"{r['ahead_under_the_cell_rule']}\" ahead ({r['cell_rule'][1]:.4f} vs {r['cell_rule'][0]:.4f})")
        for name, tables in r["cells"].items():
            for model, wrong in tables.items():
                for w in wrong:
                    lines.append(f"  - {name[:70]} / {model}.{w['column']}: {w['cells_matched']} of {w['rows']} cells, "
                                 f"most common expected value fills {w['expected_mode_count']}, credit {w['credit']:.4f}")
    lines += ["", "## What each wrong column earned", "", "| set | table.column | times wrong | cells matched (min to max) | "
              "of rows | credit min | credit mean | credit max | earned 0 |", "|---|---|---|---|---|---|---|---|---|"]
    for row in result["wrong_columns"]:
        lines.append(f"| {row['set']} | {row['column']} | {row['times']} | {row['cells_min']} to {row['cells_max']} | "
                     f"{row['rows']} | {row['credit_min']:.4f} | {row['credit_mean']:.4f} | {row['credit_max']:.4f} | {row['zero']} |")
    lines += ["", f"## own_brand_fit_pct: credit from cells whose expected value is 0 or NULL ({len(result['fit'])} cases)", ""]
    if result["fit"]:
        good = [r for r in result["fit"] if "error" not in r]
        total = sum(r["credit"] for r in good)
        lines += [f"Of {len(good)} cases where the column is wrong and earns credit: in "
                  f"{sum(r['matched_elsewhere'] == 0 for r in good)} every matching cell is one whose expected value is 0 "
                  f"or NULL. Credit in all: {total:.4f}; in proportion to matching cells, "
                  f"{sum(r['credit_in_proportion_from_zero_or_null'] for r in good):.4f} of it "
                  f"({sum(r['credit_in_proportion_from_zero_or_null'] for r in good) / total:.0%}) comes from those cells; "
                  f"with those matches not counted the same cases would earn {sum(r['credit_without_them'] for r in good):.4f}.", "",
                  "| set | case | matched cells | of them expected 0 or NULL | elsewhere | credit | share of matches on 0 or NULL | "
                  "credit from them, in proportion | credit without them |", "|---|---|---|---|---|---|---|---|---|"]
        for row in result["fit"]:
            if "error" in row:
                lines.append(f"| {row['set']} | {row['name'][:70]} | {row['error']} | | | | | | |")
                continue
            lines.append(f"| {row['set']} | {row['name'][:70]} | {row['matched_cells']} of {row['rows']} | "
                         f"{row['matched_where_expected_zero_or_null']} of {row['expected_zero_or_null_cells']} | "
                         f"{row['matched_elsewhere']} | {row['credit']:.4f} | {row['share_of_matches_on_zero_or_null']:.0%} | "
                         f"{row['credit_in_proportion_from_zero_or_null']:.4f} | {row['credit_without_them']:.4f} |")
    return "\n".join(lines)


def compare(entries: list[dict], left_out: list[dict]) -> dict:
    entries = [score(e) for e in entries]
    checked = gates(entries)
    failed = [g for g in checked if g["failing"]]
    mutants, ties = tied_mutants(entries), real_ties(entries)
    sets = []
    for kind in ("scripted", "operator_mutant", "hand_mutant", "real"):
        members = [e for e in entries if e["set"] == kind]
        if members:
            sets.append({"set": kind, "cases": len(members), "changed": sum(differ(e["column"], e["cell"]) for e in members),
                         "mean_column": statistics.mean(e["column"] for e in members),
                         "mean_cell": statistics.mean(e["cell"] for e in members),
                         "distinct_column": len({round(e["column"], 9) for e in members}),
                         "distinct_cell": len({round(e["cell"], 9) for e in members})})
    wrong = collections.defaultdict(list)
    for e in entries:
        for model, table in e["tables"].items():
            for w in table["wrong"]:
                wrong[e["set"], f"{model}.{w['column']}"].append(w)
    summary = [{"set": kind, "column": column, "times": len(ws), "rows": ws[0]["rows"],
                "cells_min": min(w["cells_matched"] for w in ws), "cells_max": max(w["cells_matched"] for w in ws),
                "credit_min": min(w["credit"] for w in ws), "credit_mean": statistics.mean(w["credit"] for w in ws),
                "credit_max": max(w["credit"] for w in ws), "zero": sum(w["credit"] == 0 for w in ws)}
               for (kind, column), ws in sorted(wrong.items())]
    real = [e for e in entries if e["set"] == "real"]
    at_zero = [e for e in entries if not differ(e["column"], 0)]
    return {"verdict": verdict(failed, mutants, ties), "gates": checked, "tied_mutants": mutants, "real_ties": ties,
            "sets": sets, "real_by_task_and_cap": by_task_and_cap(real, left_out),
            "real_attempts_carrying_cell_counts": sum(e["carries"] for e in real),
            "scripted": [{k: e[k] for k in ("name", "column", "cell")} for e in entries if e["set"] == "scripted"],
            "reversals": reversals(entries), "wrong_columns": summary, "fit": fit_credit(entries),
            "zero_under_the_column_rule": {"cases": len(at_zero), "risen": [
                {"set": e["set"], "name": e["name"], "cell_rule": e["cell"]} for e in at_zero if differ(e["cell"], 0)]},
            "cases": [{k: e.get(k) for k in ("set", "name", "group", "task", "mode", "turn_cap", "carries", "column",
                                             "cell", "gated", "tables")} for e in entries],
            "left_out": [{k: e.get(k) for k in ("name", "group", "task", "mode", "turn_cap", "why")} for e in left_out]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="where the cases and the result are kept (outside git)")
    parser.add_argument("--real", nargs="*", type=Path, default=[], help="folders searched for saved model attempts")
    parser.add_argument("--rerun", action="store_true", help="run the scripted cases and the mutants again")
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if REPO.resolve() in [out, *out.parents] and (REPO / "runs").resolve() not in [out, *out.parents]:
        raise SystemExit(f"{out} is inside the repository; use a folder outside it (or under runs/)")
    out.mkdir(parents=True, exist_ok=True)
    if args.rerun or not (out / "cases.json").is_file():
        make_cases(out)
    real, left_out = load_real(args.real)
    result = compare(load_cases(out) + real, left_out)
    report = text(result)
    (out / "compare_credit.md").write_text(report + "\n")
    (out / "compare_credit.json").write_text(json.dumps(result, indent=1, default=str))
    print("\n" + report)


if __name__ == "__main__":
    main()
