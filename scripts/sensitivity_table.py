"""Rescore every saved report under the candidate reward settings. Nothing is rerun: reports hold raw counts.

    python scripts/sensitivity_table.py ~/work/hand/rollouts ~/work/hand/train

For each candidate (load and transform weights 0.2/0.8, 0.25/0.75, 0.3/0.7; partial factor 0, 0.25, 0.5 and 0.75;
overflow penalty 0 and 0.1; bypass gate on and off) it reports:
- the share of groups whose rewards are not all equal (a group with equal rewards moves no weights);
- in how many groups the ranking of attempts differs from the ranking under the current settings;
- how many attempts get a different reward than under the current settings.

A group is a folder that holds two or more attempt folders (each with a report.json) of the same task and mode. An
attempt alone in its folder is rescored and counted, but belongs to no group. Invalid attempts are left out.
The script describes; it recommends nothing.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from elt_rlvr.reward import reward  # noqa: E402
from elt_rlvr.settings import DEFAULT, RewardSettings  # noqa: E402

WEIGHTS = ((0.2, 0.8), (0.25, 0.75), (0.3, 0.7))
PARTIAL = (0.0, 0.25, 0.5, 0.75)  # what a table with the right row count earns per share of creditable columns
OVERFLOW = (0.0, 0.1)
BYPASS = (True, False)
SAME = 1e-12  # two rewards closer than this are the same reward


def candidates() -> list[RewardSettings]:
    return [RewardSettings(load_weight=load, transform_weight=transform, partial_factor=partial,
                           overflow_penalty=penalty, bypass_gate=gate)
            for (load, transform), partial, penalty, gate in itertools.product(WEIGHTS, PARTIAL, OVERFLOW, BYPASS)]


def partial_alone() -> list[RewardSettings]:
    """The partial factor varied on its own, every other setting as it is now."""
    return [RewardSettings(partial_factor=partial) for partial in PARTIAL]


def load(folders: list[Path]) -> tuple[dict[str, list[dict]], list[dict]]:
    """(groups by name, attempts alone in their folder). Reads report.json files, graded attempts only."""
    by_folder = defaultdict(list)
    for folder in folders:
        for path in sorted(Path(folder).expanduser().rglob("report.json")):
            report = json.loads(path.read_text())
            if report.get("status") != "graded" or "tables" not in report:
                continue
            report["_path"] = str(path.parent)
            by_folder[(str(path.parent.parent), report["task"], report["mode"])].append(report)
    groups = {f"{folder} [{task}, {mode}]": reports for (folder, task, mode), reports in by_folder.items()
              if len(reports) > 1}
    alone = [reports[0] for reports in by_folder.values() if len(reports) == 1]
    return groups, alone


def constant(rewards: list[float]) -> bool:
    return max(rewards) - min(rewards) <= SAME


def ranking(rewards: list[float]) -> tuple[int, ...]:
    """For every pair of attempts, which one is ahead (-1, 0 for a tie, 1). Two settings rank a group the same way
    exactly when these agree."""
    return tuple(0 if abs(a - b) <= SAME else (1 if a > b else -1) for a, b in itertools.combinations(rewards, 2))


def row(groups: dict[str, list[dict]], alone: list[dict], s: RewardSettings) -> dict:
    varied, reranked, moved = 0, [], 0
    for name, reports in groups.items():
        now = [reward(r, s) for r in reports]
        base = [reward(r, DEFAULT) for r in reports]
        varied += not constant(now)
        if ranking(now) != ranking(base):
            reranked.append(name)
        moved += sum(abs(a - b) > SAME for a, b in zip(now, base))
    moved += sum(abs(reward(r, s) - reward(r, DEFAULT)) > SAME for r in alone)
    return {"load_weight": s.load_weight, "transform_weight": s.transform_weight, "partial_factor": s.partial_factor,
            "overflow_penalty": s.overflow_penalty, "bypass_gate": s.bypass_gate,
            "current": s == DEFAULT, "groups": len(groups), "groups_not_constant": varied,
            "share_not_constant": varied / len(groups) if groups else None,
            "groups_ranked_differently": len(reranked), "which": reranked, "attempts_with_another_reward": moved}


def facts(groups: dict[str, list[dict]], alone: list[dict]) -> dict:
    """What in the saved reports the candidate settings could act on at all."""
    everything = [r for reports in groups.values() for r in reports] + alone
    overflow = [r for r in everything if r.get("context_overflow") or r.get("stop_reason") == "context_overflow"]
    bypass = [r for r in everything if (r.get("gate") or {}).get("loaded_without_airbyte")]
    partial = [r for r in everything if any(
        t.get("status") == "ok" and not t.get("match") and t.get("rows_got") == t.get("rows_expected")
        and t.get("creditable_matched") for t in r["tables"].values())]
    return {"attempts": len(everything), "in_groups": len(everything) - len(alone), "alone": len(alone),
            "with_a_partly_right_table": len(partial),
            "full_mode": sum(r["mode"] == "full" for r in everything),
            "full_mode_in_groups": sum(r["mode"] == "full" for reports in groups.values() for r in reports),
            "ended_by_context_overflow": len(overflow), "caught_by_the_bypass_gate": len(bypass)}


def table(rows: list[dict]) -> str:
    lines = ["| load / transform | partial factor | overflow penalty | bypass gate | groups not constant | "
             "ranked differently | attempts with another reward |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        share = "no groups" if r["share_not_constant"] is None else (
            f"{r['groups_not_constant']} of {r['groups']} ({r['share_not_constant']:.0%})")
        mark = " (current)" if r["current"] else ""
        lines.append(f"| {r['load_weight']} / {r['transform_weight']}{mark} | {r['partial_factor']} | {r['overflow_penalty']} | "
                     f"{'on' if r['bypass_gate'] else 'off'} | {share} | {r['groups_ranked_differently']} | "
                     f"{r['attempts_with_another_reward']} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="folders searched for report.json files")
    parser.add_argument("--json", type=Path, help="also save the rows and the per-group rewards here")
    args = parser.parse_args()
    groups, alone = load(args.folders)
    rows = [row(groups, alone, s) for s in candidates()]
    print(json.dumps(facts(groups, alone), indent=1))
    print()
    print(table(rows))
    print()
    print("The partial factor alone, every other setting as it is now:")
    print(table([row(groups, alone, s) for s in partial_alone()]))
    print()
    for name, reports in groups.items():
        print(f"{name}: {[round(reward(r, DEFAULT), 4) for r in reports]}")
    for r in alone:
        print(f"{r['_path']} [{r['task']}, {r['mode']}] (alone): {round(reward(r, DEFAULT), 4)}")
    if args.json:
        detail = {name: {json.dumps(s.as_dict()): [reward(r, s) for r in reports] for s in candidates()}
                  for name, reports in groups.items()}
        args.json.write_text(json.dumps({"facts": facts(groups, alone), "rows": rows, "groups": detail,
                                         "partial_factor_alone": [row(groups, alone, s) for s in partial_alone()]}, indent=1))


if __name__ == "__main__":
    main()
