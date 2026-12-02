"""Turn a grade report into a reward. Knows only the report and the settings."""

from __future__ import annotations

import json
from pathlib import Path

from elt_rlvr.settings import DEFAULT, RewardSettings


def table_score(t: dict, s: RewardSettings = DEFAULT) -> float:
    if t.get("status") != "ok":
        return 0.0
    if t["match"]:
        return 1.0
    if t["rows_got"] == t["rows_expected"] and t["creditable"]:
        return s.partial_factor * t["creditable_matched"] / t["creditable"]
    return 0.0


def transform_score(report: dict, s: RewardSettings = DEFAULT) -> float:
    tables = report["tables"].values()
    return sum(table_score(t, s) for t in tables) / len(tables)


def reward(report: dict, s: RewardSettings = DEFAULT) -> float | None:
    """None for an invalid attempt: it is left out of training and counted."""
    if report["status"] == "invalid":
        return None
    if report["gated"]:
        return 0.0
    transform = transform_score(report, s)
    if report["mode"] == "transform_only":
        value = transform
    elif report["mode"] == "full":
        if report.get("load") is None:
            raise ValueError("full mode needs a load score")
        value = s.load_weight * report["load"] + s.transform_weight * transform
    else:
        raise ValueError(f"unknown mode {report['mode']}")
    if report.get("context_overflow") or report.get("stop_reason") == "context_overflow":
        value -= s.overflow_penalty
    return value


def recompute(run_dir: Path, s: RewardSettings) -> dict[str, float | None]:
    """Rewards of every saved report under other settings, without rerunning anything."""
    return {p.parent.name: reward(json.loads(p.read_text()), s) for p in sorted(Path(run_dir).glob("*/report.json"))}
