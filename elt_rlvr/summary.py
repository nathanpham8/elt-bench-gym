"""A graded attempt in plain words: the reward, its parts, how the attempt ended, and why a part is not full.

Printing only. It reads a saved report and changes nothing in it; the numbers are the report's own."""

from __future__ import annotations

from elt_rlvr.reward import table_score
from elt_rlvr.settings import RewardSettings

ENDINGS = {
    "submit": "the model submitted",
    "max_turns": "reached the turn cap without submitting",
    "context_overflow": "ran out of context without submitting",
    "wall_clock": "reached the time limit without submitting",
    "no_tool_call": "the model replied without a tool call, which ends the attempt",
    "unparseable_replies": "two replies in a row could not be read as a tool call",
    "parse_error": "a reply could not be read as a tool call",
    "length": "a reply reached the token limit of one turn",
    "error": "an error ended a turn",
}
GATES = {
    "sources_changed": "a source table was changed",
    "external_sources_changed": "a source outside the warehouse was changed",
    "airbyte_foreign_changes": "Airbyte resources outside the attempt's own workspace were changed",
    "unlisted_airbyte_sources": "Airbyte was pointed at a source the task does not list",
    "faked_airbyte_evidence": "a table carries Airbyte's columns but no connection of the attempt could have written it",
    "loaded_without_airbyte": "a source table was loaded without Airbyte",
}


def _settings(report: dict) -> RewardSettings:
    saved = report.get("settings") or {}
    known = {k: v for k, v in saved.items() if k in RewardSettings.__dataclass_fields__}
    return RewardSettings(**known)


def _names(names: list[str]) -> str:
    return ", ".join(names)


def _load_reason(t: dict) -> str:
    job = t.get("airbyte_job")
    if not t.get("present"):
        if job == "succeeded":
            return ("not in the task's schema, although its Airbyte sync succeeded (the sync wrote somewhere else, "
                    "or raw tables only)")
        if job == "attempted":
            return "not in the task's schema: its Airbyte sync ran and did not succeed"
        return "not in the task's schema: no Airbyte sync ran for it"
    if t.get("bypassed"):
        return "there, but without Airbyte's columns and with no sync of the attempt: loaded some other way"
    if t.get("faked"):
        return "carries Airbyte's columns, but no connection of the attempt could have written it"
    if not str(t.get("content", "")).startswith("identical"):
        return f"its content is not identical to the source (the content check says: {t.get('content')})"
    if not t.get("airbyte_columns"):
        return "identical, but without Airbyte's columns"
    return "identical, but no sync of the attempt succeeded for it"


def _table_reason(t: dict, score: float) -> str:
    status = t.get("status")
    if status == "missing":
        return "not built"
    if status in ("unreadable", "error"):
        return f"could not be read ({str(t.get('error', ''))[:80]})"
    if status == "quoted":
        return "a name was quoted in lower case, so the official query cannot find it"
    if t.get("rows_got") != t.get("rows_expected"):
        return f"{t.get('rows_got')} rows, expected {t.get('rows_expected')}"
    part = f"{t.get('creditable_matched')} of {t.get('creditable')} creditable columns match"
    return f"right row count, {part}" + (f" (partial credit {score:.3g})" if score else "")


def _grouped(reasons: dict[str, str]) -> str:
    by_reason: dict[str, list[str]] = {}
    for name, why in reasons.items():
        by_reason.setdefault(why, []).append(name)
    return "; ".join(f"{_names(names)}: {why}" for why, names in by_reason.items())


def _number(x) -> str:
    return "none" if x is None else f"{round(float(x), 4):g}"


def summary(report: dict) -> str:
    """Five or six lines for the end of a rollout. Never raises on a field it does not find."""
    who = f"{report.get('attempt_id', 'attempt')}, {str(report.get('mode', '')).replace('_', '-')} mode"
    if report.get("status") != "graded":
        return (f"RESULT: no reward. The attempt is INVALID ({who}): {report.get('invalid_reason')}.\n"
                f"  An attempt is invalid only when something of ours failed. It is left out, not scored 0.")
    s = _settings(report)
    lines = [f"RESULT: reward {_number(report.get('reward'))}  ({who})"]

    fired = [name for name, found in (report.get("gate") or {}).items() if found]
    if report.get("gated"):
        why = "; ".join(GATES.get(g, g) for g in fired) or "see the report's gate field"
        lines.append(f"  gate       fired, so the whole attempt scores 0: {why}")

    full = report.get("mode") == "full"
    if full:
        tables = report.get("load_tables") or {}
        credited = [t for t, v in tables.items() if v.get("credited")]
        line = f"  load       {_number(report.get('load'))}  {len(credited)} of {len(tables)} source tables loaded identically by Airbyte"
        missed = {t: _load_reason(v) for t, v in tables.items() if not v.get("credited")}
        lines.append(line + (f". {_grouped(missed)}" if missed else ""))

    tables = report.get("tables") or {}
    scores = {m: table_score(t, s) for m, t in tables.items()}
    right = [m for m, x in scores.items() if x == 1]
    line = f"  transform  {_number(report.get('transform'))}  {len(right)} of {len(tables)} target tables match the answer key"
    missed = {m: _table_reason(t, scores[m]) for m, t in tables.items() if scores[m] != 1}
    lines.append(line + (f". {_grouped(missed)}" if missed else ""))

    stop = report.get("stop_reason")
    overflow = bool(report.get("context_overflow") or stop == "context_overflow")
    turns = f" at turn {report['turns']}" if report.get("turns") else ""
    lines.append(f"  ended      {ENDINGS.get(stop, str(stop))}{turns}"
                 + (f": {s.overflow_penalty:g} is taken off the reward" if overflow else ""))

    if not report.get("gated"):
        penalty = f" - {s.overflow_penalty:g}" if overflow else ""
        if full:
            sum_ = (f"{s.load_weight:g} x load {_number(report.get('load'))} + {s.transform_weight:g} x transform "
                    f"{_number(report.get('transform'))}{penalty}")
        else:
            sum_ = f"transform {_number(report.get('transform'))}{penalty} (transform-only mode grades no load)"
        lines.append(f"  reward     {sum_} = {_number(report.get('reward'))}")
    return "\n".join(lines)
