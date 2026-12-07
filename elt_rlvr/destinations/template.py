"""A destination to copy when adding a warehouse. Nothing imports it; docs/adding_a_warehouse.md walks through it.

Copy this file to <warehouse>.py, rename the class, and fill in each method. The comments say what the grader and the
episode rely on. The shortest finished example is postgres.py (one server per attempt); duckdb.py is one file per
attempt; snowflake.py is a shared account with a database per attempt.

The rule that sorts every failure: before the attempt has touched the area, a failure is ours (DestinationDown: the
attempt is retried once, then invalid, never scored). After it has, a failure reading the area is the attempt's
(AttemptFault: scores 0), unless the warehouse itself is unreachable (DestinationDown).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from elt_rlvr.destinations.base import ID, Area, AttemptFault, Destination, DestinationDown  # noqa: F401
from elt_rlvr.tasks import REPO, Task


class TemplateDestination(Destination):
    name = "template"  # saved in every report as "destination"
    display_name = "Template"  # how prompts name the warehouse
    # "upper" or "lower" if the official evaluator's SQL names tables unquoted and the warehouse folds unquoted
    # names that way: a table an attempt created under a quoted name the evaluator cannot find then scores 0, as it
    # would there. None: names are matched ignoring case.
    folds_unquoted_to = None
    # isolation stays "not_applicable" unless attempts share logins (then see elt_rlvr.settings.ISOLATION).
    # mode stays "transform_only" unless the warehouse also supports full mode (then create() leaves the area empty).

    def __init__(self, runs: Path = REPO / "runs"):
        self.runs = Path(runs).resolve()  # reports go to runs/<attempt id>/; the episode reads this attribute

    # ---- before the attempt: raise DestinationDown, never AttemptFault

    def health(self, task: Task) -> None:
        """Cheap check that an attempt can start now (login works, template exists, disk is free)."""
        raise NotImplementedError

    def create(self, task: Task, attempt_id: str) -> Area:
        """A new private area that holds the task's source tables and nothing else, under the schema task.name.
        Refuse an id that does not match ID, and fail if the id was used before. `Area.database` is the name the
        attempt's SQL can put in front of schema.table; the rebuild check replaces it in the project's files."""
        raise NotImplementedError

    def has_template(self, task: Task) -> bool:
        """Only if the source tables come from something that must be built first (a template database)."""
        return True

    # ---- what the attempt is told

    def agent_config(self, area: Area, inside_sandbox: bool = False) -> bytes:
        """One top-level section of config.yaml with the attempt's own area and login. It is merged into the
        task's config.yaml by top-level key, so name the section after the warehouse. Every string under a key
        whose name contains pass, secret, token, credential, private or api_key is redacted from what is kept."""
        raise NotImplementedError

    def dbt_profile(self, area: Area, inside_sandbox: bool = False) -> dict:
        """{"elt": {"target": "dev", "outputs": {"dev": {...}}}} for the dbt adapter of this warehouse. With
        inside_sandbox the paths and hosts are as the sandbox sees them (see mounts and network_endpoints)."""
        raise NotImplementedError

    def adapt_prompt(self, text: str) -> str:
        """ELT-Bench's prompt text names a warehouse: put this one's name there."""
        raise NotImplementedError

    def mounts(self, area: Area) -> dict[str, str]:
        """Host folders the sandbox mounts so the attempt reaches its area: a file (DuckDB) or a socket (Postgres).
        A warehouse reached over the network returns {} and names its endpoints below."""
        return {}

    def network_endpoints(self) -> list[tuple[str, int]]:
        """Host and port pairs the network guard lets the attempt's container reach."""
        return []

    # ---- the end of the attempt

    def seal(self, area: Area) -> dict:
        """End the attempt's ability to write before grading (revoke, disable the login, end its sessions).
        Returns raw counts for the report's audit; the reward never reads them."""
        return {}

    # ---- reading what the attempt left: whatever it left runs when it is read (a view, a function), so read
    # with the least privilege that can read, with a time limit and a row limit; failures are AttemptFault

    def fetch(self, area: Area, table: str) -> pd.DataFrame:
        """All rows of schema.table as the warehouse returns them, columns of dtype object so integers stay
        integers. The grader writes it to CSV and reads it back as text, as ELT-Bench's evaluator does."""
        raise NotImplementedError

    def fingerprint(self, area: Area, tables: list[str]) -> dict[str, str]:
        """Per table a 64-character hash of its kind (table or view), column names, column types and rows in any
        order; "missing" if it is not there; "unreadable: ..." if reading failed. Taken before and after the
        attempt: a source table whose hash changed zeroes the attempt."""
        raise NotImplementedError

    def list_tables(self, area: Area) -> list[str]:
        """Every table and view in the area as schema.table."""
        raise NotImplementedError

    def columns(self, area: Area, tables: list[str]) -> dict[str, list[str]]:
        """Full mode only: {table: column names} for those that exist (to see Airbyte's own columns)."""
        raise NotImplementedError

    # ---- removal

    def drop(self, area: Area) -> None:
        """Remove the area and everything made for it (logins, tokens, containers). Reports stay. Safe to call
        twice. Refuse anything that is not one of our attempt ids."""
        raise NotImplementedError

    def sweep(self, min_age_minutes: float = 0) -> dict:
        """Not part of the interface, but every warehouse that can leak needs one: remove what crashed runs left."""
        raise NotImplementedError
