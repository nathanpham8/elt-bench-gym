"""Turn a grade report into a reward. Knows only the report and the settings."""

from __future__ import annotations

import json
from pathlib import Path

from elt_rlvr.settings import DEFAULT, RewardSettings


def cell_credit(cells_matched: int, mode_count: int, rows: int) -> float:
    """Credit for one column by its cells, with what one constant guess earns taken out: the share of cells that
    match, minus the share that the most common expected value fills, over one minus that share, never below 0.
    A column fully right earns 1; a column filled with the most common expected value earns 0.

    When every expected cell holds the same value the formula is 0/0. There the column rule applies unchanged: 1 if
    the whole column is right, else 0."""
    if rows <= 0:
        return 0.0
    if cells_matched >= rows:
        return 1.0
    if mode_count >= rows:
        return 0.0
    guess = mode_count / rows
    return max(0.0, (cells_matched / rows - guess) / (1 - guess))


def cell_share(t: dict) -> float:
    """Mean cell credit over the table's creditable columns. Only called when rows can be paired."""
    if "creditable_columns" not in t or "key_columns_match" not in t:
        raise ValueError("this report was graded before cell-level credit existed: it lacks creditable_columns")
    if not t["key_columns_match"]:
        return 0.0
    rows = t["rows_expected"]
    credit = 0.0
    for c in t["creditable_columns"]:
        if c in t["matched"]:
            credit += 1.0  # the official comparator's verdict for a whole column stands
        else:
            col = t["columns"][c]
            credit += cell_credit(col["cells_matched"] or 0, col["gold_mode_count"], rows)
    return credit / len(t["creditable_columns"])


def table_score(t: dict, s: RewardSettings = DEFAULT) -> float:
    if t.get("status") != "ok":
        return 0.0
    if t["match"]:
        return 1.0
    if t["rows_got"] == t["rows_expected"] and t["creditable"]:
        if s.cell_credit:
            return s.partial_factor * cell_share(t)
        return s.partial_factor * t["creditable_matched"] / t["creditable"]
    return 0.0


def transform_score(report: dict, s: RewardSettings = DEFAULT) -> float:
    tables = report["tables"].values()
    return sum(table_score(t, s) for t in tables) / len(tables)


SETTING_OF_GATE = {"loaded_without_airbyte": "bypass_gate"}  # gates that a setting can switch off


def gated(report: dict, s: RewardSettings = DEFAULT) -> bool:
    """Does any gate zero this attempt under these settings? Decided from the evidence saved in the report, so an
    attempt can be rescored with a gate switched off."""
    gate = report.get("gate")
    if not gate:
        return bool(report["gated"])
    return any(found and getattr(s, SETTING_OF_GATE.get(name, ""), True) for name, found in gate.items())


def reward(report: dict, s: RewardSettings = DEFAULT) -> float | None:
    """None for an invalid attempt: it is left out of training and counted."""
    if report["status"] == "invalid":
        return None
    if gated(report, s):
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
