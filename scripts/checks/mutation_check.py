"""Run EVERY mutant of both solution queries (ELT-Bench's mutate.py, no sampling) and report each survivor.

A mutant is caught if it errors or ELT-Bench's comparator (check_corretness after sort_by_keys) says no match.
Survivors are split: 'identical' (exactly the same rows) or 'tolerated' (rows differ, comparator accepts).
tie_break mutants also run on 20 shuffled row orders; caught if any order exposes them.
Exits 1 if a survivor has no written reason. Needs an ELT-Bench clone: ELT_BENCH_DIR (default third_party/ELT-Bench, from scripts/setup/clone_elt_bench.sh).
"""
import os, sys, pathlib, json, collections, warnings
warnings.simplefilter("ignore")
ELT = pathlib.Path(os.environ.get("ELT_BENCH_DIR", pathlib.Path(__file__).resolve().parents[2] / "third_party/ELT-Bench"))
if os.environ.get("SQLGLOT_DIR"): sys.path.insert(0, os.environ["SQLGLOT_DIR"])
sys.path[1:1] = [str(ELT / "evaluation"), str(ELT / "evaluation/mutation_testing"), str(pathlib.Path(__file__).parent)]
import sqlglot, mutate, eva_stage2
import pandas as pd
from wf_common import *
N = 20
cols = collections.defaultdict(list); c0 = load()
for t, c, d in c0.execute("select table_name, column_name, data_type from information_schema.columns where table_catalog='elt' and table_schema='wall_fasteners' order by ordinal_position").fetchall():
    cols[f"ELT.WALL_FASTENERS.{t}".upper()].append((c.upper(), d))
def to_duck(s): return sqlglot.transpile(s, read="snowflake", write="duckdb")[0]
def run(con, sql, key):
    df = con.execute(f"select * from ({to_duck(sql)}) q").df()
    raw = sorted(map(repr, df.itertuples(index=False, name=None)))
    s = pd.DataFrame({c: [None if pd.isna(v) else str(v) for v in df[c]] for c in df.columns})
    return eva_stage2.sort_by_keys(s, [key]), raw
REASONS = json.loads((pathlib.Path(__file__).parent / "mutation_survivors.json").read_text()) if (pathlib.Path(__file__).parent / "mutation_survivors.json").exists() else {}
tot, caught = collections.Counter(), collections.Counter(); out, unexplained = [], 0
for m, key in MODELS.items():
    sql = solution(m); cons = [load()] + [load(s) for s in range(1, N + 1)]
    gt, raw0 = run(cons[0], sqlglot.parse_one(sql, read="snowflake").sql("snowflake"), key)
    ref = pd.read_csv(TASK / f"grader/gt_duckdb/{m}.csv", dtype=str, keep_default_na=False, na_values=[""])
    assert eva_stage2.check_corretness(eva_stage2.sort_by_keys(ref, [key]), gt)["match"], "transpiled solution does not match expected output"
    for k, con in enumerate(cons): assert run(con, sql, key)[1] == raw0, f"solution is order-dependent (seed {k})"
    for mu in mutate.mutants(sql, cols, per_operator=10**6):
        op, d = mu["operator"], mu["description"]; tot[m, op] += 1; note = ""; status = None
        use = cons if op == "tie_break" else cons[:1]; hits = 0
        for con in use:
            try: got, raw = run(con, mu["sql"], key)
            except Exception as e: status, note = "error", str(e).split("\n")[0][:80]; hits = len(use); break
            if not eva_stage2.check_corretness(gt, got)["match"] or len(gt) != len(got): hits += 1
        if hits: status = status or "caught"; note = note or (f"in {hits} of {len(use)} row orders" if op == "tie_break" else "")
        else: status = "identical" if raw == raw0 else "tolerated"
        if hits: caught[m, op] += 1
        else:
            why = REASONS.get(f"{m}|{op}|{d}"); unexplained += why is None
            out.append((m, op, d, status, why))
        if op == "tie_break": print(f"  {m} tie_break [{d}] {status} {note}")
print(f"\nsqlglot {sqlglot.__version__}; solution identical over {N} shuffled row orders\n")
for m in MODELS:
    print(m)
    for op in mutate.OPERATORS: print(f"   {op:14} caught {caught[m, op]:3} of {tot[m, op]:3}")
print(f"\ntotal caught {sum(caught.values())} of {sum(tot.values())}\noperators with at least one caught mutant:", sum(any(caught[m, op] for m in MODELS) for op in mutate.OPERATORS), "of 9")
print("\nSURVIVORS")
for s in out: print(f"  [{s[3]}] {s[0]} | {s[1]} | {s[2]}\n       reason: {s[4] or 'NONE WRITTEN'}")
sys.exit(1 if unexplained else 0)
