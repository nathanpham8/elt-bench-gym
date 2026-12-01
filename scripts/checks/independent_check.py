"""Recompute both target tables in plain Python, without SQL, and compare with the expected outputs."""
import csv, sys
from collections import defaultdict
from fractions import Fraction as F
from wf_common import TASK
R = lambda t: list(csv.DictReader(open(TASK / f"source_data/{t}.csv")))
systems, products, reqs, fast = R("wall_systems"), R("wall_products"), R("fastener_requirements"), R("fasteners")
CLASS = {"coated carbon steel": 1, "410 stainless": 2, "bi-metal 300 series": 3}
P = {p["product_id"]: p for p in products if p["status"] == "active"}; S = {f["sku"]: f for f in fast}
def spec(r):  # the active fastener a requirement is specified to, or None (open)
    f = S.get(r["specified_sku"]); return f if f and f["status"] == "active" else None
live = [r for r in reqs if r["product_id"] in P]
for r in live: r["pieces"] = F(int(P[r["product_id"]]["installed_area_sqft"]), 100) * int(r["fasteners_per_square"])
def fits(r):
    return any(f["brand"] == "Bardiche" and f["status"] == "active" and f["fastener_type"] == r["fastener_type"] and CLASS[f["corrosion_class"]] >= CLASS[r["required_corrosion_class"]]
        and int(r["min_length_mm"]) <= int(f["length_mm"]) <= int(r["max_length_mm"]) and (r["washer_required"] != "true" or f["has_sealing_washer"] == "true") and (not r["head_style"] or r["head_style"] == f["head_style"]) for f in fast)
pct = lambda a, b: float(100 * a / b) if b else None
def best(d): return min(d, key=lambda k: (-d[k], k)) if d else None
m1 = []
for s in systems:
    ps = [p for p in P.values() if p["system_id"] == s["system_id"]]; rs = [r for r in live if P[r["product_id"]]["system_id"] == s["system_id"]]; d = defaultdict(F)
    for r in rs: d[r["fastener_type"]] += r["pieces"]
    D = sum((r["pieces"] for r in rs), F(0)); O = sum((r["pieces"] for r in rs if not spec(r)), F(0))
    m1.append([s["system_id"], s["system_name"], len(ps), len({p["manufacturer"] for p in ps}), float(D), float(O), pct(O, D), best(d)])
m2 = []
for t in sorted({f["fastener_type"] for f in fast} | {r["fastener_type"] for r in reqs}):
    rs = [r for r in live if r["fastener_type"] == t]; D = sum((r["pieces"] for r in rs), F(0)); op = [r for r in rs if not spec(r)]; O = sum((r["pieces"] for r in op), F(0)); b = defaultdict(F)
    for r in rs:
        if spec(r): b[spec(r)["brand"]] += r["pieces"]
    act = [f for f in fast if f["fastener_type"] == t and f["status"] == "active"]; L = best(b)
    m2.append([t, float(D), float(O), L, pct(b[L], sum(b.values())) if L else None, len({f["brand"] for f in act}), pct(sum((r["pieces"] for r in op if fits(r)), F(0)), O), min((float(F(f["price_per_box"]) / int(f["pieces_per_box"])) for f in act), default=None)])
bad = 0
for m, mine in (("wall_system_market", m1), ("fastener_type_opportunity", m2)):
    exp = list(csv.reader(open(TASK / f"grader/gt_duckdb/{m}.csv"))); hdr, rows = exp[0], exp[1:]
    if len(rows) != len(mine): bad += 1
    for e, g in zip(rows, mine):
        for c, x, y in zip(hdr, e, g):
            same = (x == "" and y is None) or (y is not None and x != "" and (x == str(y) if isinstance(y, str) else abs(float(x) - y) < 1e-9 * max(1, abs(y))))
            if not same: bad += 1; print("MISMATCH", m, g[0], c, "expected file:", x, "independent:", y)
    print(m, len(mine), "rows x", len(hdr), "columns compared")
print("independent check:", "PASS" if not bad else f"FAIL ({bad})"); sys.exit(bool(bad))
