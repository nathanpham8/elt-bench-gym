"""Which task loader, warehouse and sandbox go together. Needs neither Tinker nor tinker-cookbook."""

from __future__ import annotations

from pathlib import Path

from elt_rlvr.settings import DEFAULT_ISOLATION


def backend(kind: str, task_name: str, mode: str, runs: Path, isolation: str = DEFAULT_ISOLATION,
            agent_password_key: str | None = None):
    """(task, destination, sandbox) for "local" (DuckDB, plain processes, credential-free; no isolation),
    "local_container" (DuckDB, one container per attempt with no network: what a model attempt needs, since the
    answer key and the solution are on this machine) or "snowflake" (a database per attempt; container with the
    network guard).

    isolation (Snowflake only): "shared" runs with a stock ELT-Bench setup's own logins; "per_attempt" adds a role
    and a token per attempt. agent_password_key (shared only) names a value in the environment or .env to use in
    place of the password in the task's config.yaml."""
    if kind in ("local", "local_container"):
        from elt_rlvr.destinations.duckdb import DuckDBDestination
        from elt_rlvr.tasks import load_local_task
        dest = DuckDBDestination(runs)
        if kind == "local":
            from elt_rlvr.sandbox import LocalSandbox
            return load_local_task(task_name), dest, LocalSandbox(dest)
        from elt_rlvr.sandbox_docker import OfflineSandbox
        return load_local_task(task_name), dest, OfflineSandbox(dest)
    if kind == "snowflake":
        from elt_rlvr.destinations.snowflake import SnowflakeDestination
        from elt_rlvr.sandbox_docker import GuardedSandbox
        from elt_rlvr.tasks import load_official_task
        dest = SnowflakeDestination(runs, mode=mode, isolation=isolation, agent_password_key=agent_password_key)
        task = load_official_task(task_name, mode=mode, expected_root=SnowflakeDestination.gt_root())
        return task, dest, GuardedSandbox(dest, mode)
    raise ValueError(f"unknown backend {kind}")
