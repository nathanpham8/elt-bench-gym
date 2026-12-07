"""Which task loader, warehouse and sandbox go together. Needs neither Tinker nor tinker-cookbook."""

from __future__ import annotations

from pathlib import Path

from elt_rlvr.settings import DEFAULT_ISOLATION

# kinds whose attempts run their commands as plain processes on this machine, as the user who started the run
HOST_KINDS = ("local", "local_postgres")


class HostBackendRefused(RuntimeError):
    """A sampled model was about to be given a backend that runs its commands on this machine."""


def refuse_host_for_model(kind: str, scripted_policy: bool = False) -> None:
    """Kind "local" has no sandbox: a command sees this process's environment (every secret in .env once a script
    has loaded it), can read .env, the answer key and the solution, and can write wherever the user can. That is fine
    for a scripted attempt, whose commands we wrote ourselves, and for the tests. It is refused for a sampled model.
    `scripted_policy` is said only by code that plays written replies in place of a model; no script says it."""
    if kind in HOST_KINDS and not scripted_policy:
        raise HostBackendRefused(
            f"kind '{kind}' runs the model's commands as plain processes on this machine, with its secrets, the answer "
            f"key and the solution in reach. It is for scripted attempts and tests only. For a model use "
            f"'local_container' (DuckDB, a container with no network) or 'snowflake'.")


def _local(task_name: str, mode: str, runs: Path, **_):
    from elt_rlvr.destinations.duckdb import DuckDBDestination
    from elt_rlvr.sandbox import LocalSandbox
    from elt_rlvr.tasks import load_local_task
    dest = DuckDBDestination(runs)
    return load_local_task(task_name), dest, LocalSandbox(dest)


def _local_container(task_name: str, mode: str, runs: Path, **_):
    from elt_rlvr.destinations.duckdb import DuckDBDestination
    from elt_rlvr.sandbox_docker import OfflineSandbox
    from elt_rlvr.tasks import load_local_task
    dest = DuckDBDestination(runs)
    return load_local_task(task_name), dest, OfflineSandbox(dest)


def _local_postgres(task_name: str, mode: str, runs: Path, **_):
    import dataclasses

    from elt_rlvr.destinations.postgres import PostgresDestination
    from elt_rlvr.sandbox import LocalSandbox
    from elt_rlvr.tasks import load_local_task
    task = load_local_task(task_name)  # its answer key was computed on DuckDB; the oracle test shows it holds here
    # the task's own config.yaml describes its DuckDB area: the attempt gets the destination's section alone
    task = dataclasses.replace(task, agent_files={**task.agent_files, "config.yaml": b"{}\n"})
    dest = PostgresDestination(runs)
    return task, dest, LocalSandbox(dest)


def _snowflake(task_name: str, mode: str, runs: Path, isolation: str = DEFAULT_ISOLATION,
               agent_password_key: str | None = None):
    from elt_rlvr.destinations.snowflake import SnowflakeDestination
    from elt_rlvr.sandbox_docker import GuardedSandbox
    from elt_rlvr.tasks import load_official_task
    dest = SnowflakeDestination(runs, mode=mode, isolation=isolation, agent_password_key=agent_password_key)
    task = load_official_task(task_name, mode=mode, expected_root=SnowflakeDestination.gt_root())
    return task, dest, GuardedSandbox(dest, mode)


# The one place that says which task loader, warehouse and sandbox go together. A new warehouse is registered here:
# one function that returns (task, destination, sandbox), and one line in KINDS (docs/adding_a_warehouse.md).
KINDS = {
    "snowflake": _snowflake,  # official tasks; a database per attempt; a container behind ELT-Bench's network guard
    "local": _local,  # DuckDB, plain processes on this machine: scripted attempts and tests only (HOST_KINDS)
    "local_container": _local_container,  # DuckDB, one container per attempt with no network: for a model
    "local_postgres": _local_postgres,  # Postgres in a throwaway container per attempt, plain processes (HOST_KINDS)
}
ISOLATION_KINDS = ("snowflake",)  # kinds for which settings.ISOLATION means something; elsewhere "not_applicable"


def backend(kind: str, task_name: str, mode: str, runs: Path, isolation: str = DEFAULT_ISOLATION,
            agent_password_key: str | None = None):
    """(task, destination, sandbox) for one of KINDS.

    isolation (Snowflake only): "shared" runs with a stock ELT-Bench setup's own logins; "per_attempt" adds a role
    and a token per attempt. agent_password_key (shared only) names a value in the environment or .env to use in
    place of the password in the task's config.yaml."""
    if kind not in KINDS:
        raise ValueError(f"unknown backend {kind}")
    return KINDS[kind](task_name, mode, Path(runs), isolation=isolation, agent_password_key=agent_password_key)
