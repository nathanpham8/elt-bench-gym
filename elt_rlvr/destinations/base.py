"""What every warehouse must offer. The grader and the environment use only this."""

from __future__ import annotations

import re
import secrets
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from elt_rlvr.tasks import Task

ID = re.compile(r"^[a-z0-9_]+_[0-9a-f]{8}$")


class AttemptFault(Exception):
    """Reading failed in a way the attempt could have caused. Scores 0."""


class DestinationDown(Exception):
    """Failed in a way the attempt cannot have caused. Retry once, then the attempt is invalid."""


@dataclass(frozen=True)
class Area:
    """One attempt's private place in the warehouse."""
    attempt_id: str
    task: str  # also the schema name
    database: str
    run_dir: Path  # runs/<attempt_id>: ours, never mounted into an attempt


def new_attempt_id(task: str) -> str:
    return f"{task}_{secrets.token_hex(4)}"


class Destination(ABC):
    name: str
    display_name: str  # as prompts name the warehouse
    folds_unquoted_to: str | None = None  # "upper" for Snowflake: then a lower-case name can only come from quoting
    isolation: str = "not_applicable"  # how attempts are kept apart (elt_rlvr.settings.ISOLATION); saved in reports
    mode: str = "transform_only"  # "transform_only": create() puts the source tables in the area. "full": it starts empty
    runs: Path  # the folder that holds runs/<attempt id>; every destination sets it

    def has_template(self, task: Task) -> bool:
        """Can create() make a transform-only area for this task now? Default: yes. A warehouse whose source tables
        come from a template that someone must build first answers from whether it exists."""
        return True

    def options(self) -> dict:
        """What elt_rlvr.backends.backend needs to build another destination like this one (the rebuild check)."""
        return {}

    @abstractmethod
    def health(self, task: Task) -> None:
        """Raise DestinationDown if an attempt should not start now."""

    @abstractmethod
    def create(self, task: Task, attempt_id: str) -> Area:
        """Make a new area holding the task's source tables and nothing else."""

    def columns(self, area: Area, tables: list[str]) -> dict[str, list[str]]:
        """{table: its column names} for those of `tables` that exist in the area. Full mode uses it to see
        whether a loaded table carries Airbyte's own columns."""
        raise NotImplementedError

    def network_endpoints(self) -> list[tuple[str, int]]:
        """Host and port pairs an attempt's sandbox must reach to use this warehouse. Default: none."""
        return []

    def seal(self, area: Area) -> dict:
        """End the attempt's ability to write, before grading. Returns the audit (raw counts, never used by the
        reward), or {}. Default: nothing to end, since the attempt's processes are already stopped."""
        return {}

    @abstractmethod
    def fetch(self, area: Area, table: str) -> pd.DataFrame:
        """All rows of one table, as the warehouse returns them. AttemptFault if it cannot be read."""

    @abstractmethod
    def fingerprint(self, area: Area, tables: list[str]) -> dict[str, str]:
        """One string per table, the same only if its kind, columns, types and rows are the same, in any order."""

    @abstractmethod
    def list_tables(self, area: Area) -> list[str]:
        """Every table and view in the area, as schema.table. Used to log unexpected ones."""

    def mounts(self, area: Area) -> dict[str, str]:
        """Host folders a sandbox must mount for the attempt to reach its area: {host path: path inside}."""
        return {}

    @abstractmethod
    def agent_config(self, area: Area, inside_sandbox: bool = False) -> bytes:
        """The config.yaml the attempt gets, with its own area and login filled in."""

    @abstractmethod
    def dbt_profile(self, area: Area, inside_sandbox: bool = False) -> dict:
        """A dbt profile pointing at the area, as the attempt sees it."""

    @abstractmethod
    def adapt_prompt(self, text: str) -> str:
        """ELT-Bench's prompt text, reworded for this warehouse."""

    @abstractmethod
    def drop(self, area: Area) -> None:
        """Delete the area. Reports stay."""

    def keep(self, area: Area) -> str:
        """Free the area like `drop`, except that its data stays under a name no sweep removes. Returns that name.
        Only a destination with a full mode has a use for it (a loaded database to build a template from)."""
        raise NotImplementedError(f"{self.name} cannot keep an attempt's area")
