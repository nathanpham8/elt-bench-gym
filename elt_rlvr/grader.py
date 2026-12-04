"""Grade the warehouse state an attempt left behind. Knows tasks and tables, never how a warehouse works.

Comparison is ELT-Bench's own: both sides go through a CSV and are read back as text, sorted by the task's sort keys
with sort_by_keys, and compared with check_corretness, exactly as evaluate_stage2 does. evaluate_stage2 itself is not
called: it works in a shared folder, caches tables by folder name, and silently uses no sort key when it cannot find
sort_key.json.

The report holds raw counts, not the reward, so the reward can be recomputed under other settings.
"""

from __future__ import annotations

import hashlib
import importlib.util
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from elt_rlvr.destinations.base import Area, AttemptFault, Destination, DestinationDown
from elt_rlvr.tasks import Task, elt_bench_dir

EVA_STAGE2_SHA256 = "a32084b77e6f72b88217c99ce807a57c83e50d22405545c54461f2d740b82e26"  # ELT-Bench 3b068d5


class GradingInvalid(Exception):
    """Our own failure before any of the attempt's tables were read. The attempt is retried once, then invalid."""


@lru_cache(maxsize=1)
def official():
    """ELT-Bench's evaluation/eva_stage2.py, refused if it is not the version this project was built against."""
    path = elt_bench_dir() / "evaluation/eva_stage2.py"
    if not path.is_file():
        raise GradingInvalid(f"{path} not found: run scripts/setup/clone_elt_bench.sh")
    if hashlib.sha256(path.read_bytes()).hexdigest() != EVA_STAGE2_SHA256:
        raise GradingInvalid(f"{path} differs from ELT-Bench 3b068d5")
    spec = importlib.util.spec_from_file_location("elt_bench_eva_stage2", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _constant_guessable(gold: pd.Series) -> bool:
    """True if a column of all 0 or all NULL would match it: such a column earns no partial credit."""
    ev, n = official(), len(gold)
    for guess in (["0"] * n, [np.nan] * n):
        out = pd.DataFrame({"c": pd.Series(guess, dtype=object)})
        if ev.check_corretness(pd.DataFrame({"c": gold.reset_index(drop=True)}), out)["match"]:
            return True
    return False


def answer_key(task: Task) -> dict[str, dict]:
    """Sorted expected tables and creditable columns. Only the grader calls this."""
    ev, out = official(), {}
    for m in task.models:
        gold = ev.sort_by_keys(task.expected(m), list(task.sort_keys[m]))
        keys = {k.lower() for k in task.sort_keys[m]}
        creditable = [c for c in gold.columns if c.lower() not in keys and not _constant_guessable(gold[c])]
        out[m] = {"gold": gold, "creditable": creditable}
    return out


def _csv_round_trip(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return pd.read_csv(path, dtype=str, keep_default_na=True)


def _cells_matched(gold: pd.Series, out: pd.Series) -> int:
    """How many cells of one column match (see cell_mask)."""
    return int(cell_mask(gold, out).sum())


def cell_mask(gold: pd.Series, out: pd.Series) -> np.ndarray:
    """Which cells of one column match, by the same rules check_corretness applies to the whole column ("typed"):
    numbers within its tolerance (exact for integer columns, last shared decimal place otherwise), text equal
    ignoring case and surrounding spaces, NULL only with NULL. Built from its own helpers; the caller checks that a
    full count agrees with its verdict for the column."""
    ev = official()
    gold, out = gold.reset_index(drop=True), out.reset_index(drop=True)
    n1, n2 = ev._to_numeric_if_possible(gold), ev._to_numeric_if_possible(out)
    if pd.api.types.is_numeric_dtype(n1) and pd.api.types.is_numeric_dtype(n2):
        a, b = n1.to_numpy(dtype=float), n2.to_numpy(dtype=float)
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        with np.errstate(invalid="ignore"):
            diff = np.abs(a - b)
            close = np.isclose(a, b, rtol=1e-2, atol=1e-9)
            if ev._column_decimals(gold) == 0:
                fine = (diff <= 1e-9 + 1e-9 * np.abs(b)) & (diff < 0.5)
                gs, os_ = gold.astype(str).str.strip().to_numpy(), out.astype(str).str.strip().to_numpy()
                for i in np.where(~nan_a & ~nan_b & ((np.abs(a) >= 2 ** 53) | (np.abs(b) >= 2 ** 53)))[0]:
                    if ev._INT_LITERAL.fullmatch(gs[i]) and ev._INT_LITERAL.fullmatch(os_[i]):
                        fine[i] = ev.Decimal(gs[i]) == ev.Decimal(os_[i])
                    elif ev._INT_LITERAL.fullmatch(gs[i]):
                        fine[i] = a[i] == b[i]
            else:
                places = max(min(ev._column_decimals(gold), ev._column_decimals(out)), 1)
                fine = diff <= 10.0 ** -places * 1.000001 + 1e-9 + 1e-9 * np.abs(b)
        return (nan_a & nan_b) | (~nan_a & ~nan_b & close & fine)
    hits = []
    for x, y in zip(gold, out):
        if pd.isna(x) or pd.isna(y):
            hits.append(bool(pd.isna(x) and pd.isna(y)))
        elif isinstance(x, str) and isinstance(y, str):
            hits.append(x.strip().lower() == y.strip().lower())
        else:
            hits.append(bool(x == y))
    return np.array(hits, dtype=bool)


def _compare(gold: pd.DataFrame, got: pd.DataFrame, keys: list[str], creditable: list[str]) -> dict:
    ev = official()
    got = ev.sort_by_keys(got, keys)
    res = ev.check_corretness(gold, got)
    # Raw counts for a finer reward later: per column, matching cells (None if the row counts differ, since rows
    # cannot be paired) and how often the most common expected value occurs (what one constant guess could match).
    actual = {c.lower(): c for c in got.columns}
    columns, disagree = {}, []
    for c in gold.columns:
        cells = None
        if len(got) == len(gold) and c.lower() in actual:
            cells = _cells_matched(gold[c], got[actual[c.lower()]])
            if (cells == len(gold)) != (c in res["matched"]):
                disagree.append(c)
        elif len(got) == len(gold):
            cells = 0
        mode = int(gold[c].value_counts(dropna=False).max()) if len(gold) else 0
        columns[c] = {"cells_matched": cells, "gold_mode_count": mode}
    out = {"rows_expected": len(gold), "rows_got": len(got), "match": bool(res["match"]),
           "matched": res["matched"], "unmatched": res["unmatched"], "missed": res["missed"],
           "creditable": len(creditable), "creditable_matched": len([c for c in res["matched"] if c in creditable]),
           # by name, for the cell-level setting: which columns earn credit, and whether every sort-key column matches
           # (rows are paired by sorting on the keys, so cells can only be counted when the keys are right)
           "creditable_columns": list(creditable),
           "key_columns_match": all(c in res["matched"] for c in gold.columns if c.lower() in {k.lower() for k in keys}),
           "columns": columns}
    if disagree:
        out["cell_count_disagrees"] = disagree  # the official column verdict decides the reward; this is a flag
    return out


class Grader:
    def __init__(self, destination: Destination):
        self.dest = destination

    def grade(self, task: Task, area: Area, before: dict[str, str], *, mode: str, stop_reason: str | None = None) -> dict:
        start = time.time()
        sources = sorted(task.source_rows)
        try:
            key = answer_key(task)
        except DestinationDown:
            raise
        except Exception as e:  # nothing of the attempt has been read yet: this one is ours
            raise GradingInvalid(f"before reading the attempt: {type(e).__name__}: {e}") from e

        # From here on we read what the attempt left. A failure the attempt could have caused scores 0;
        # only DestinationDown (warehouse unreachable) makes the attempt invalid.
        report = {"attempt_id": area.attempt_id, "task": task.name, "destination": self.dest.name, "mode": mode,
                  "status": "graded", "stop_reason": stop_reason, "flags": [], "load": None, "tables": {}}
        if mode == "full":
            # the area started empty: loading the sources was the attempt's job. Its gates and its load score come
            # from elt_rlvr/full.py, which adds them to this report.
            report["gate"], report["gated"] = {}, False
        else:
            after = self.dest.fingerprint(area, sources)
            changed = [t for t in sources if after.get(t) != before.get(t)]
            report["gate"] = {"sources_changed": [t for t in changed if after.get(t) != "missing"],
                              "sources_missing": [t for t in changed if after.get(t) == "missing"]}
            report["gated"] = bool(changed)
        try:
            everything = self.dest.list_tables(area)
        except AttemptFault as e:
            everything = []
            report["flags"].append(f"cannot list tables: {e}")
        present = {t.split(".", 1)[1]: t for t in everything if t.split(".")[0].lower() == task.name.lower()}
        expected_names = {n.lower() for n in [*sources, *task.models]}
        internal = [t for t in everything if t.split(".")[0].lower() == "airbyte_internal"]  # Airbyte's own raw tables
        report["extra_tables"] = sorted(t for t in everything if t not in internal and (
            t.split(".")[0].lower() != task.name.lower() or t.split(".", 1)[1].lower() not in expected_names))
        if internal:
            report["airbyte_internal_tables"] = len(internal)

        for m in task.models:
            report["tables"][m] = self._table(task, area, m, key[m], present)
        if any(t.get("quoted_names") for t in report["tables"].values()):
            report["flags"].append("quoted_names")
        if any(t.get("cell_count_disagrees") for t in report["tables"].values()):
            report["flags"].append("cell_count_disagrees")  # our cell count and the official column verdict differ
        report["grade_seconds"] = round(time.time() - start, 3)
        return report

    def progress(self, task: Task, area: Area, seen: dict) -> dict[str, bool]:
        """Which target tables are fully correct right now. Called after a turn, while the attempt is still running:
        nothing is saved and nothing is scored. A table is compared again only when its fingerprint changed, so a
        turn that built nothing costs one cheap query per target table. `seen` is the caller's memory between calls."""
        if "key" not in seen:
            seen["key"], seen["marks"] = answer_key(task), {}
        key, marks = seen["key"], seen["marks"]
        out = {}
        for model, mark in self.dest.fingerprint(area, list(task.models)).items():
            if marks.get(model, (None, False))[0] != mark:
                correct = False
                if len(mark) == 64:  # the table exists and can be read
                    try:
                        # its name exactly as the warehouse has it, for the quoted-name rule
                        actual = next(t.split(".", 1)[1] for t in self.dest.list_tables(area)
                                      if t.lower() == f"{task.name}.{model}".lower())
                        got = _csv_round_trip(self.dest.fetch(area, actual), area.run_dir / "progress" / f"{model}.csv")
                        result = _compare(key[model]["gold"], got, list(task.sort_keys[model]), key[model]["creditable"])
                        correct = result["match"] and not self._quoted(actual, list(got.columns), task.order_by[model])
                    except DestinationDown:
                        raise
                    except Exception:  # noqa: BLE001: whatever the attempt left half-built is simply not correct yet
                        correct = False
                marks[model] = (mark, correct)
            out[model] = marks[model][1]
        return out

    def _table(self, task: Task, area: Area, model: str, key: dict, present: dict[str, str]) -> dict:
        found = [name for name in present if name.lower() == model.lower()]
        if not found:
            return {"status": "missing"}
        try:
            got = _csv_round_trip(self.dest.fetch(area, found[0]), area.run_dir / "grading" / f"{model}.csv")
            result = _compare(key["gold"], got, list(task.sort_keys[model]), key["creditable"])
        except DestinationDown:
            raise
        except AttemptFault as e:
            return {"status": "unreadable", "error": str(e)[:500]}
        except Exception as e:  # after reading the attempt's table: its content could have caused this
            return {"status": "error", "error": f"{type(e).__name__}: {str(e)[:500]}"}
        quoted = self._quoted(found[0], list(got.columns), task.order_by[model])
        if quoted:
            # The official evaluator's SQL names these unquoted and fails, so the table scores 0 there and here.
            return {"status": "quoted", "quoted_names": quoted, "would_have": result}
        return {"status": "ok", **result}

    def _quoted(self, table: str, columns: list[str], order_by) -> list[str]:
        """Quoted names that make the official query fail. It is SELECT * FROM <task>.<table> ORDER BY <columns>,
        all unquoted, so only the table name and the ORDER BY columns matter: any other quoted column still comes
        back and is matched ignoring case. On a warehouse that folds unquoted names to upper case, a name with a
        lower-case letter can only come from quoting."""
        fold = self.dest.folds_unquoted_to
        if fold is None:
            return []
        norm = str.upper if fold == "upper" else str.lower
        wanted = {c.lower() for c in order_by}
        names = [table] + [c for c in columns if c.lower() in wanted]
        return [n for n in names if n != norm(n)]
