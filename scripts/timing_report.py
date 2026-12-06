"""Where the time of saved attempts and batches went: time per phase and each phase's share of a batch.

    python scripts/timing_report.py <folder> [<folder> ...] [--out <folder outside git>]

Read from saved records only: no sampling, no warehouse. A folder is one of
- a run folder of scripts/train.py: per batch the loop's timers (batch.json, `loop_metrics`) and each attempt's
  own timers (`seconds` in its report: setup, attempt, grade, rebuild);
- a folder of saved attempts without training (run_rollout.py, run_group.py): the attempts' own timers only. These
  hold no per-step timer, so model sampling and environment steps cannot be told apart there, and the script says so.

How the phases are separated in a training run:
- model sampling = the loop's `policy_sample` timer (one count per step); environment = its `env_step` timer;
- the last environment step of an attempt grades it, runs the rebuild check and frees it, so grading and the rebuild
  check (from the reports) are taken out of the environment timer and shown on their own;
- per attempt: setup + sampling + environment steps + grading + rebuild check;
- share of a batch: the attempts of a batch run side by side, so the batch's rollout time is its longest attempt.
  That attempt's time is split like the average attempt's, and divided by the batch's wall clock (`time/total`).
  What the rollout phase took beyond its longest attempt is "cleanup and other inside rollouts"; then the
  training step, building the training examples, and saving the state. Batches that did not train have no loop
  timers and are left out of the shares.
- parallel speed-up = the attempts' summed time over the rollout phase's wall clock.

Output: <out>/timing_report.json and timing_report.md (default <first folder>/analysis).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PHASES = ("setup", "sampling", "environment_steps", "grading", "rebuild_check")
BATCH_PARTS = (*PHASES, "cleanup_and_other_in_rollouts", "training_step", "building_examples", "saving_state", "other")
LABELS = {"setup": "attempt setup", "sampling": "model sampling", "environment_steps": "environment steps (tools)",
          "grading": "grading", "rebuild_check": "rebuild check",
          "cleanup_and_other_in_rollouts": "cleanup and other inside rollouts", "training_step": "training step",
          "building_examples": "building training examples", "saving_state": "saving state", "other": "other"}


def _own(report: dict) -> dict:
    s = report.get("seconds") or {}
    return {k: float(s.get(k) or 0) for k in ("setup", "attempt", "grade", "rebuild")}


def batches(run: Path) -> list[dict]:
    """One row per batch of a training run that has loop timers (a batch that did not train has none)."""
    out = []
    for b in sorted(run.glob("batch_*/batch.json")):
        m = json.loads(b.read_text()).get("loop_metrics") or {}
        if "time/total" not in m:
            continue
        own = [_own(a.get("report") or {}) for g in sorted(b.parent.glob("group_*.json")) for a in json.loads(g.read_text())["attempts"]]
        whole = [sum(s.values()) for s in own]
        out.append({"batch": int(b.parent.name.split("_")[1]), "attempts": len(own), "steps": m["time/policy_sample:count"],
                    "sampling": m["time/policy_sample:total"], "environment": m["time/env_step:total"],
                    "rollouts_wall": m["time/sampling"], "wall": m["time/total"],
                    "training_step": m.get("time/train_step", 0.0),
                    "building_examples": m.get("time/assemble_training_data", 0.0) + m.get("time/prepare_minibatch", 0.0),
                    "saving_state": m.get("time/save_checkpoint", 0.0),
                    "longest_attempt": max(whole), "attempts_sum": sum(whole),
                    **{k: sum(s[k] for s in own) for k in ("setup", "grade", "rebuild")}})
    return out


def training_table(rows: list[dict]) -> dict:
    n, steps = sum(r["attempts"] for r in rows), sum(r["steps"] for r in rows)
    per = lambda key: sum(r[key] for r in rows) / n  # noqa: E731: seconds per attempt
    mean = lambda f: statistics.mean(f(r) for r in rows)  # noqa: E731: seconds per batch
    seconds = {"setup": per("setup"), "sampling": per("sampling"),
               "environment_steps": per("environment") - per("grade") - per("rebuild"),
               "grading": per("grade"), "rebuild_check": per("rebuild")}
    whole = sum(seconds.values())
    wall, longest = mean(lambda r: r["wall"]), mean(lambda r: r["longest_attempt"])
    parts = {**{k: seconds[k] / whole * longest for k in PHASES},
             "cleanup_and_other_in_rollouts": mean(lambda r: r["rollouts_wall"] - r["longest_attempt"]),
             "training_step": mean(lambda r: r["training_step"]), "building_examples": mean(lambda r: r["building_examples"]),
             "saving_state": mean(lambda r: r["saving_state"])}
    parts["other"] = wall - sum(parts.values())
    return {"kind": "training run", "batches": len(rows), "attempts": n, "steps_per_attempt": steps / n,
            "per_step_seconds": {"sampling": sum(r["sampling"] for r in rows) / steps,
                                 "environment": (sum(r["environment"] for r in rows) - sum(r["grade"] + r["rebuild"] for r in rows)) / steps},
            "per_attempt_seconds": {**seconds, "whole_attempt": whole},
            "batch_wall_seconds": wall, "batch_seconds": parts, "share_of_batch": {k: v / wall for k, v in parts.items()},
            "limit": max(PHASES, key=lambda k: seconds[k]),
            "parallel_speed_up": sum(r["attempts_sum"] for r in rows) / sum(r["rollouts_wall"] for r in rows)}


def attempts_table(folder: Path) -> dict | None:
    """Saved attempts without loop timers: each report's own timers."""
    reports = [json.loads(p.read_text()) for p in sorted(folder.rglob("report.json"))]
    reports = [r for r in reports if r.get("status") == "graded" and r.get("seconds")]
    if not reports:
        return None
    own = [_own(r) for r in reports]
    seconds = {"setup": statistics.mean(s["setup"] for s in own), "attempt (sampling and environment steps together)": statistics.mean(s["attempt"] for s in own),
               "grading": statistics.mean(s["grade"] for s in own), "rebuild_check": statistics.mean(s["rebuild"] for s in own)}
    out = {"kind": "saved attempts", "attempts": len(reports), "turns_per_attempt": statistics.mean(r.get("turns") or 0 for r in reports),
           "modes": sorted({str(r.get("mode")) for r in reports}), "per_attempt_seconds": {**seconds, "whole_attempt": sum(seconds.values())},
           "note": "no per-step timer is saved outside a training run: sampling and environment time cannot be separated here"}
    summary = folder / "group_summary.json"
    if summary.is_file():
        wall = json.loads(summary.read_text()).get("wall_clock_seconds")
        if wall:
            out["group_wall_seconds"] = wall
            out["parallel_speed_up"] = sum(sum(s.values()) for s in own) / wall
    syncs = [r["built"]["first_succeeded_sync_turn"] for r in reports if (r.get("built") or {}).get("first_succeeded_sync_turn")]
    if syncs:
        out["first_succeeded_sync_turn"] = syncs
    return out


def table(folder: Path) -> dict | None:
    rows = batches(folder)
    return training_table(rows) if rows else attempts_table(folder)


def text(result: dict) -> str:
    lines = ["# Timing report", "", "From saved records only. Seconds are means; shares are of a batch's wall clock.", ""]
    for name, t in result.items():
        lines += [f"## {name}", ""]
        if t is None:
            lines += ["No saved timer found.", ""]
            continue
        s = t["per_attempt_seconds"]
        if t["kind"] == "saved attempts":
            lines += [f"{t['attempts']} attempts, mode {', '.join(t['modes'])}, {t['turns_per_attempt']:.1f} turns each. {t['note']}.", "",
                      "| phase | seconds per attempt | share of the attempt |", "|---|---|---|",
                      *(f"| {k} | {v:.1f} | {v / s['whole_attempt']:.1%} |" for k, v in s.items() if k != "whole_attempt"),
                      f"| whole attempt | {s['whole_attempt']:.1f} | |", ""]
            if "group_wall_seconds" in t:
                lines += [f"Group wall clock {t['group_wall_seconds']:.0f} s; parallel speed-up {t['parallel_speed_up']:.1f}x.", ""]
            if "first_succeeded_sync_turn" in t:
                lines += [f"First succeeded Airbyte sync at turn: {', '.join(map(str, t['first_succeeded_sync_turn']))}.", ""]
            continue
        lines += [f"{t['batches']} batches, {t['attempts']} attempts, {t['steps_per_attempt']:.1f} steps each. Per step: model sampling "
                  f"{t['per_step_seconds']['sampling']:.2f} s, environment {t['per_step_seconds']['environment']:.2f} s. "
                  f"Batch wall clock {t['batch_wall_seconds']:.0f} s. Parallel speed-up {t['parallel_speed_up']:.1f}x. "
                  f"The limit among the attempt's phases: {LABELS[t['limit']]}.", "",
                  "| phase | seconds per attempt | seconds of a batch | share of a batch |", "|---|---|---|---|",
                  *(f"| {LABELS[k]} | {s[k]:.1f} | {t['batch_seconds'][k]:.1f} | {t['share_of_batch'][k]:.1%} |" if k in s else
                    f"| {LABELS[k]} | | {t['batch_seconds'][k]:.1f} | {t['share_of_batch'][k]:.1%} |" for k in BATCH_PARTS),
                  f"| whole | {s['whole_attempt']:.1f} | {t['batch_wall_seconds']:.1f} | 100.0% |", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+", help="run folders or folders of saved attempts")
    parser.add_argument("--out", type=Path, default=None, help="where the result goes (default <first folder>/analysis)")
    args = parser.parse_args()
    folders = [f.expanduser().resolve() for f in args.folders]
    out = args.out.expanduser().resolve() if args.out else folders[0] / "analysis"
    if REPO.resolve() in [out, *out.parents] and (REPO / "runs").resolve() not in [out, *out.parents]:
        raise SystemExit(f"{out} is inside the repository; use a folder outside it (or under runs/)")
    result = {str(f): table(f) for f in folders}
    if all(t is None for t in result.values()):
        raise SystemExit("no saved timer found under " + ", ".join(str(f) for f in folders))
    out.mkdir(parents=True, exist_ok=True)
    (out / "timing_report.json").write_text(json.dumps(result, indent=1))
    report = text(result)
    (out / "timing_report.md").write_text(report + "\n")
    print(report)
    print(f"\nsaved: {out}/timing_report.md, timing_report.json")


if __name__ == "__main__":
    main()
