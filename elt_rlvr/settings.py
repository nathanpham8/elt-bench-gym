"""Every number the reward depends on, in one place. Reports store raw counts, so rewards can be recomputed later
under other settings without rerunning anything (elt_rlvr.reward.recompute)."""

from dataclasses import asdict, dataclass

# How attempts are kept apart in the warehouse. Not a reward setting: it changes what an attempt can reach.
# - "shared" (default): exactly the logins a stock ELT-Bench setup has. Every attempt still gets its own database,
#   but all attempts use the same agent login, so one attempt can read or change another's database.
# - "per_attempt": a role and a one-day token per attempt, limited to its own database. Needs our one-time
#   ACCOUNTADMIN setup and the grader's key pair (docs/isolation.md).
ISOLATION = ("shared", "per_attempt")
DEFAULT_ISOLATION = "shared"

# Dollars per million tokens for Qwen/Qwen3.6-35B-A3B: Tinker's list prices as recorded in docs/findings.md
# (2026-12-01). Used only to report what a run cost; nothing is scored with them.
PRICE = {"prompt": 0.45, "cached_prompt": 0.09, "sampled": 1.335, "trained": 1.177}


@dataclass(frozen=True)
class RewardSettings:
    load_weight: float = 0.3  # full mode only
    transform_weight: float = 0.7  # full mode only; transform-only mode uses the transform score alone
    partial_factor: float = 0.5  # a table with the right row count earns this times its share of creditable columns
    overflow_penalty: float = 0.1  # subtracted when the attempt ran out of context
    # Off: a creditable column counts 1 if the whole column matches, else 0. On: it counts by its cells
    # (elt_rlvr.reward.cell_credit), and only when the row count and every sort-key column match.
    cell_credit: bool = False
    # full mode: a source table that is in the attempt's database, was not written by a sync of the attempt, and
    # lacks Airbyte's columns zeroes the attempt. Off: such a table only earns no load credit.
    bypass_gate: bool = True

    def __post_init__(self):
        if abs(self.load_weight + self.transform_weight - 1) > 1e-9:
            raise ValueError("load_weight + transform_weight must be 1")
        if not 0 <= self.partial_factor < 1:
            raise ValueError("partial_factor must be in [0, 1): a partial table must earn less than a full match")

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT = RewardSettings()
