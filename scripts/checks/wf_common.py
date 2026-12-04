import duckdb, pathlib
TASK = pathlib.Path(__file__).resolve().parents[2] / "tasks/wall_fasteners"
MODELS = {"wall_system_market": "system_id", "fastener_type_opportunity": "fastener_type"}
TABLES = ["wall_systems", "wall_products", "fastener_requirements", "fasteners"]
def load(shuffle_seed=None):
    con = duckdb.connect(); con.execute("attach ':memory:' as elt; create schema elt.wall_fasteners; use elt.wall_fasteners")
    con.execute((TASK / "source_data/ddl.sql").read_text())
    for t in TABLES:
        con.execute(f"insert into elt.wall_fasteners.{t} select * from read_csv('{TASK}/source_data/{t}.csv', header=true, all_varchar=true)")
        if shuffle_seed is not None:
            con.execute(f"create or replace table elt.wall_fasteners.{t} as select * from elt.wall_fasteners.{t} order by hash({shuffle_seed}, {t})")
    return con
def solution(m): return (TASK / f"solution/{m}.sql").read_text()
# Hand-written mutants (name, text in the solution, replacement) for two rules the lab's nine operators cannot
# reach: the /100 conversion and the discontinued-spec rule. Used by rule_check.py and scripts/compare_credit.py.
RULES = [("drop / 100", " / 100", ""), ("/ 10 instead of / 100", " / 100", " / 10"),
         ("discontinued spec treated as pre-specified", " or sf.status <> 'active'", ""),
         ("open only if specified fastener exists and is not active", "sf.sku is null or sf.status <> 'active'", "sf.sku is null and sf.status <> 'active'"),
         ("inverted: active spec treated as open", "sf.status <> 'active'", "sf.status = 'active'"),
         ("demand locked to our own brand treated as open", "sf.status <> 'active'", "sf.status <> 'active' or sf.brand = 'Bardiche'")]
