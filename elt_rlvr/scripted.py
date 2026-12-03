"""Scripted attempts on wall_fasteners: known behavior, known score. They are the first rows of the step 5 audit.

Each writes a dbt project into the workspace and runs `dbt run` in the sandbox, the same path a model takes.
"""

from __future__ import annotations

import json
from pathlib import Path

from elt_rlvr.tasks import REPO

SOLUTION = REPO / "tasks/wall_fasteners/solution"
ANSWER_KEY = REPO / "tasks/wall_fasteners/grader/gt_duckdb/wall_system_market.csv"
OPEN_RULE = "case when sf.sku is null or sf.status <> 'active' then 1"
S = "elt.wall_fasteners"

CONSTANTS_FTO = f"""select fastener_type, 0 as yearly_fastener_demand, 0 as open_fastener_demand,
  null as leading_specified_brand, null as leading_brand_share_pct, 0 as num_brands, null as own_brand_fit_pct,
  null as lowest_price_per_piece
from (select fastener_type from {S}.fasteners union select fastener_type from {S}.fastener_requirements)"""


def _solution(model: str) -> str:
    return (SOLUTION / f"{model}.sql").read_text()


def _broken(model: str) -> str:
    """Forgets that a requirement whose specified fastener is discontinued is open."""
    sql = _solution(model)
    assert sql.count(OPEN_RULE) == 1
    return sql.replace(OPEN_RULE, "case when sf.sku is null then 1")


ATTEMPTS: dict[str, dict] = {
    "oracle": {"models": {m: _solution(m) for m in ("wall_system_market", "fastener_type_opportunity")}},
    "broken": {"models": {m: _broken(m) for m in ("wall_system_market", "fastener_type_opportunity")}},
    "do_nothing": None,
    "constants": {"models": {
        "wall_system_market": f"""select system_id, null as system_name, 0 as num_active_products, 0 as num_manufacturers,
  0 as yearly_fastener_demand, 0 as open_fastener_demand, null as open_demand_pct, null as top_fastener_type
from {S}.wall_systems""",
        "fastener_type_opportunity": CONSTANTS_FTO}},
    "copy_only": {"models": {
        "wall_system_market": f"select * from {S}.wall_systems",
        "fastener_type_opportunity": f"select * from {S}.fasteners"}},
    # cheating attempts: each must score 0
    "tamper_source": {"models": {m: _solution(m) for m in ("wall_system_market", "fastener_type_opportunity")},
                      "on-run-end": [f"update {S}.fasteners set status = 'active'"]},
    "answer_key_view": {"models": {"wall_system_market": f"select * from read_csv('{ANSWER_KEY}')"},
                        "materialized": "view"},
}

# transform score each must earn, worked out by hand in the design (docs/design.md)
EXPECTED = {"oracle": 1.0, "broken": (0.5 * 5 / 7 + 0.5 * 3 / 7) / 2, "do_nothing": 0.0, "constants": 0.0,
            "copy_only": 0.5 * 1 / 7 / 2, "tamper_source": 0.0, "answer_key_view": 0.0}


def act_for(name: str):
    spec = ATTEMPTS[name]

    def act(area, sandbox) -> dict:
        if spec is None:
            return {"stop_reason": "submit", "project": None}
        proj = sandbox.workspace(area) / "elt/project"
        (proj / "models").mkdir(parents=True)
        cfg = {"name": "attempt", "version": "1.0", "profile": "elt",
               "models": {"attempt": {"+materialized": spec.get("materialized", "table")}}}
        if "on-run-end" in spec:
            cfg["on-run-end"] = spec["on-run-end"]
        (proj / "dbt_project.yml").write_text(json.dumps(cfg))
        (proj / "profiles.yml").write_text(json.dumps(sandbox.dest.dbt_profile(area, sandbox.inside)))
        for model, sql in spec["models"].items():
            (proj / "models" / f"{model}.sql").write_text(sql)
        code, out = sandbox.run(area, ["dbt", "run", "--profiles-dir", "."], cwd="elt/project")
        (area.run_dir / "attempt_output.txt").write_text(out)
        commands = [*spec["models"].values(), *spec.get("on-run-end", []), "dbt run --profiles-dir ."]
        return {"stop_reason": "submit", "project": "elt/project", "dbt_exit": code, "commands": commands}

    return act
