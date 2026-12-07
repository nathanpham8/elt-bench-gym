"""Task loader: turn a task folder into a Task.

A Task keeps two things apart:
  - agent_files: what an attempt may see. Built from an allow-list, so a file nobody listed never gets in.
  - expected(model): the answer key. The only place in the project that reads it, and only the grader calls it.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
AGENT_ALLOWED = ("data_model.yaml", "config.yaml", "schemas")
# full mode adds what ELT-Bench's write_config.py puts in inputs/<task>/, except the grader's credential file
FULL_ALLOWED = (*AGENT_ALLOWED, "documentation", "elt/main.tf", "check_job_status.py")


class TaskError(Exception):
    """The task itself is unusable. Raised at load time, before any attempt starts."""


def elt_bench_dir() -> Path:
    return Path(os.environ.get("ELT_BENCH_DIR", REPO / "third_party/ELT-Bench"))


@dataclass(frozen=True)
class Task:
    name: str
    models: dict[str, tuple[str, ...]]  # model name -> column names, in order
    sort_keys: dict[str, tuple[str, ...]]
    source_rows: dict[str, int]  # source table -> row count
    agent_files: dict[str, bytes] = field(repr=False)  # relative path -> content
    source_dir: Path | None = None  # CSVs and ddl.sql, for a local template
    _expected: dict[str, Path] = field(repr=False, default_factory=dict)  # model -> answer file
    # columns the official evaluation query orders by (unquoted, so a quoted lower-case name fails on Snowflake)
    order_by: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def expected(self, model: str) -> pd.DataFrame:
        """The answer key for one model, read as text exactly as the official evaluator reads it."""
        if model not in self.models:
            raise TaskError(f"{self.name}: unknown model {model}")
        return pd.read_csv(self._expected[model], dtype=str, keep_default_na=True)

    def write_workspace(self, dst: Path) -> None:
        """Write the agent's files, and nothing else, into a new folder."""
        dst.mkdir(parents=True, exist_ok=False)
        for rel, content in self.agent_files.items():
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(content)


def _read_allowed(items: dict[str, Path], allowed: tuple[str, ...] = AGENT_ALLOWED) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for rel, path in items.items():
        if rel not in allowed:
            raise TaskError(f"{rel} is not on the agent allow-list")
        if not path.is_symlink() and not path.exists():
            raise TaskError(f"missing agent file: {path}")
        # a symlink could point at the answer key, so links are refused, not followed
        for p in [path, *sorted(path.rglob("*"))] if path.is_dir() else [path]:
            if p.is_symlink():
                raise TaskError(f"symlink in agent files: {p}")
            if p.is_file():
                name = rel if p == path else f"{rel}/{p.relative_to(path).as_posix()}"
                files[name] = p.read_bytes()
    return files


def _ignoring_case(named: dict, wanted, what: str) -> dict:
    """Match names the way Snowflake matches unquoted ones. Two names that differ only in case are refused."""
    low: dict[str, list] = {}
    for name, value in named.items():
        low.setdefault(name.lower(), []).append(value)
    out = {}
    for w in wanted:
        hits = low.get(w.lower(), [])
        if len(hits) > 1:
            raise TaskError(f"two {what} entries match {w}")
        if hits:
            out[w] = hits[0]
    return out


ORDER_BY = re.compile(r"\border\s+by\s+(.*?);?\s*$", re.I | re.S)


def _order_by(sql_dir: Path, models) -> dict[str, tuple[str, ...]]:
    """The ORDER BY columns of each official evaluation query, or () when there is no query (the table is read whole)."""
    files = _ignoring_case({f.stem: f for f in sorted(sql_dir.glob("*.sql"))}, models, "evaluation query")
    out = {}
    for m in models:
        found = ORDER_BY.search(files[m].read_text()) if m in files else None
        out[m] = tuple(c.split()[0].strip('"') for c in found.group(1).split(",")) if found else ()
    return out


def _build(name: str, files: dict[str, bytes], keys: dict, rows: dict, expected_dir: Path,
           source_dir: Path | None, sql_dir: Path) -> Task:
    """Check everything that would otherwise surface as a wrong score later."""
    try:
        doc = yaml.safe_load(files["data_model.yaml"])
        models = {m["name"]: tuple(c["name"] for c in m["columns"]) for m in doc["models"]}
    except (yaml.YAMLError, KeyError, TypeError) as e:
        raise TaskError(f"{name}: cannot read data_model.yaml: {type(e).__name__}") from e
    keys = _ignoring_case(keys, models, "sort key")
    sort_keys = {m: tuple(keys.get(m) or ()) for m in models}
    answers = _ignoring_case({f.stem: f for f in sorted(expected_dir.glob("*.csv"))}, models, "answer file")
    task = Task(name, models, sort_keys, {t: int(n) for t, n in rows.items()}, files, source_dir, answers,
                _order_by(sql_dir, models))
    if not models or not rows:
        raise TaskError(f"{name}: no models or no source tables listed")
    for m in models:
        if not sort_keys[m]:
            raise TaskError(f"{name}.{m}: no sort key")
        if m not in answers:
            raise TaskError(f"{name}.{m}: no expected output")
        gold = task.expected(m)
        have = {c.lower() for c in gold.columns}
        missing = [k for k in sort_keys[m] if k.lower() not in have]
        if missing:
            raise TaskError(f"{name}.{m}: sort key {missing} is not in the expected output")
        spec = {c.lower() for c in models[m]}
        if spec != have:
            raise TaskError(f"{name}.{m}: data_model.yaml and expected output disagree on columns: {sorted(spec ^ have)}")
    return task


def load_local_task(name: str, root: Path = REPO / "tasks", answer_key: str = "gt_duckdb") -> Task:
    """One of our own tasks: tasks/<name>/{agent,grader,source_data}. `answer_key` names the folder under grader/
    that holds the expected tables; ours was computed on DuckDB (scripts/checks/build_expected.py)."""
    d = root / name
    if not d.is_dir():
        raise TaskError(f"no task folder {d}")
    files = _read_allowed({a: d / "agent" / a for a in AGENT_ALLOWED})
    keys = json.loads((d / "grader/sort_key.json").read_text())[name]
    rows = json.loads((d / "grader/table.json").read_text())[name]
    return _build(name, files, keys, rows, d / "grader" / answer_key, d / "source_data", d / "grader/sql" / name)


def load_official_task(name: str, warehouse: str = "snowflake", root: Path | None = None,
                       expected_root: Path | None = None, mode: str = "transform_only") -> Task:
    """An ELT-Bench task from a clone.

    transform_only: as ELT-Bench's transformation-only variant presents it; config.yaml is reduced to the warehouse
    section. full: the bundle ELT-Bench's write_config.py generated in inputs/<task>/ (documentation, elt/main.tf,
    check_job_status.py and the full config.yaml), minus its credential file. Either way the warehouse login in
    config.yaml is replaced per attempt by the destination.
    """
    root = root or elt_bench_dir()
    d = root / "elt-bench" / warehouse / name
    if not d.is_dir():
        raise TaskError(f"no task folder {d}")
    if mode == "full":
        inputs = root / "inputs" / name
        if not (inputs / "config.yaml").is_file():
            raise TaskError(f"{inputs} not found: full mode needs ELT-Bench's generated inputs (setup/write_config.py)")
        files = _read_allowed({a: inputs / a for a in FULL_ALLOWED}, FULL_ALLOWED)
        return _finish_official(name, files, root, expected_root, warehouse)
    if mode != "transform_only":
        raise TaskError(f"unknown mode {mode}")
    files = _read_allowed({"data_model.yaml": d / "data_model.yaml", "schemas": root / "elt-bench/schemas" / name})
    config = yaml.safe_load((d / "config.yaml").read_text())
    files["config.yaml"] = yaml.safe_dump({warehouse: config[warehouse]}, sort_keys=False).encode()
    return _finish_official(name, files, root, expected_root, warehouse)


def _finish_official(name: str, files: dict[str, bytes], root: Path, expected_root: Path | None, warehouse: str) -> Task:
    keys = json.loads((root / "evaluation/sort_key.json").read_text()).get(name, {})
    rows = json.loads((root / "evaluation/table.json").read_text()).get(name, {})
    gt = expected_root or root / "ground_truth" / f"gt_{warehouse}"
    return _build(name, files, keys, rows, gt / name, None, root / "evaluation/sql" / name)
