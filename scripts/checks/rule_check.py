"""Hand-written mutants for two rules the lab's nine operators cannot reach: the /100 conversion and
the discontinued-spec rule. Every mutant must be caught by ELT-Bench's comparator. Exits 1 if one survives."""
import os, sys, pathlib, warnings
warnings.simplefilter("ignore")
sys.path[1:1] = [str(pathlib.Path(os.environ.get("ELT_BENCH_DIR", pathlib.Path(__file__).resolve().parents[2] / "third_party/ELT-Bench")) / "evaluation"), str(pathlib.Path(__file__).parent)]
import pandas as pd, eva_stage2
from wf_common import *
def go(sql, key):
    df = load().execute(f"select * from ({sql}) q").df()
    return eva_stage2.sort_by_keys(pd.DataFrame({c: [None if pd.isna(v) else str(v) for v in df[c]] for c in df}), [key])
RULES = [("drop / 100", " / 100", ""), ("/ 10 instead of / 100", " / 100", " / 10"),
         ("discontinued spec treated as pre-specified", " or sf.status <> 'active'", ""),
         ("open only if specified fastener exists and is not active", "sf.sku is null or sf.status <> 'active'", "sf.sku is null and sf.status <> 'active'"),
         ("inverted: active spec treated as open", "sf.status <> 'active'", "sf.status = 'active'"),
         ("demand locked to our own brand treated as open", "sf.status <> 'active'", "sf.status <> 'active' or sf.brand = 'Bardiche'")]
bad = 0
for m, key in MODELS.items():
    s = solution(m); gold = go(s, key)
    for name, old, new in RULES:
        assert old in s, f"pattern missing in {m}: {old}"
        ok = not eva_stage2.check_corretness(gold, go(s.replace(old, new), key))["match"]; bad += not ok
        print(f"{m:28} {name:58} {'caught' if ok else 'SURVIVES'}")
sys.exit(bool(bad))
