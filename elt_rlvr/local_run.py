"""Run every scripted attempt on wall_fasteners and print the scores. Credential-free.

    python -m elt_rlvr.local_run            # plain processes in runs/
    python -m elt_rlvr.local_run --docker   # each attempt in a container with no network
    python -m elt_rlvr.local_run --kind local_postgres   # the same attempts on Postgres (needs Docker and dbt-postgres)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from elt_rlvr.backends import backend
from elt_rlvr.episode import run_attempt
from elt_rlvr.reward import recompute, table_score
from elt_rlvr.scripted import ATTEMPTS, act_for
from elt_rlvr.settings import RewardSettings
from elt_rlvr.tasks import REPO


def run_all(runs: Path, docker: bool = False, names=None, kind: str = "local") -> dict[str, dict]:
    """`kind` is one of elt_rlvr.backends.KINDS whose attempts run as plain processes. `docker` swaps its sandbox
    for one container per command with no network (the image holds dbt for DuckDB only)."""
    task, dest, sandbox = backend(kind, "wall_fasteners", "transform_only", Path(runs))
    if docker:
        from elt_rlvr.sandbox import DockerSandbox
        sandbox = DockerSandbox(dest)
    log = Path(runs) / "run_log.jsonl"
    return {n: run_attempt(task, dest, sandbox, act_for(n), log=log) for n in (names or ATTEMPTS)}


def summary(reports: dict[str, dict]) -> str:
    lines = [f"{'attempt':16} {'reward':>7} {'gated':>6}  per table   rebuild  flags"]
    for n, r in reports.items():
        per = " ".join(f"{table_score(t):.3f}" for t in r.get("tables", {}).values())
        lines.append(f"{n:16} {r['reward'] if r['reward'] is None else round(r['reward'], 4):>7} "
                     f"{str(r.get('gated')):>6}  {per:11} {str((r.get('rebuild') or {}).get('same', '-')):7}  "
                     f"{','.join(r.get('flags', []))}")
    invalid = sum(r["status"] == "invalid" for r in reports.values())
    lines.append(f"invalid attempts: {invalid} of {len(reports)}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--docker", action="store_true")
    ap.add_argument("--runs", type=Path, default=REPO / "runs")
    ap.add_argument("--kind", default="local", choices=["local", "local_postgres"])
    args = ap.parse_args()
    print(summary(run_all(args.runs, args.docker, kind=args.kind)))
