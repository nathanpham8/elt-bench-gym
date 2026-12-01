"""Write grader/gt_duckdb from the solution SQL (run independent_check.py first to trust it)."""
from wf_common import *
con = load()
for m, k in MODELS.items():
    con.execute(f"create table elt.wall_fasteners.{m} as {solution(m)}")
    con.execute(f"copy (select * from elt.wall_fasteners.{m} order by {k}) to '{TASK}/grader/gt_duckdb/{m}.csv' (header)")
    print(m, con.execute(f"select count(*) from elt.wall_fasteners.{m}").fetchone()[0], "rows")
