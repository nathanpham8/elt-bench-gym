"""Which task loader, warehouse and sandbox go together. Needs neither Tinker nor tinker-cookbook."""

from __future__ import annotations

from pathlib import Path

def backend(kind: str, task_name: str, mode: str, runs: Path):
    """(task, destination, sandbox) for "local" (DuckDB, plain processes, credential-free) or "snowflake"
    (per-attempt database, role and token; container with the network guard)."""
    if kind == "local":
        from elt_rlvr.destinations.duckdb import DuckDBDestination
        from elt_rlvr.sandbox import LocalSandbox
        from elt_rlvr.tasks import load_local_task
        dest = DuckDBDestination(runs)
        return load_local_task(task_name), dest, LocalSandbox(dest)
    if kind == "snowflake":
        from elt_rlvr.destinations.snowflake import SnowflakeDestination
        from elt_rlvr.sandbox_docker import GuardedSandbox
        from elt_rlvr.tasks import load_official_task
        dest = SnowflakeDestination(runs, mode=mode)
        task = load_official_task(task_name, mode=mode, expected_root=SnowflakeDestination.gt_root())
        return task, dest, GuardedSandbox(dest, mode)
    raise ValueError(f"unknown backend {kind}")
