"""Every number the reward depends on, in one place. Reports store raw counts, so rewards can be recomputed later
under other settings without rerunning anything (elt_rlvr.reward.recompute)."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RewardSettings:
    load_weight: float = 0.3  # full mode only
    transform_weight: float = 0.7  # full mode only; transform-only mode uses the transform score alone
    partial_factor: float = 0.5  # a table with the right row count earns this times its share of creditable columns
    overflow_penalty: float = 0.1  # subtracted when the attempt ran out of context

    def __post_init__(self):
        if abs(self.load_weight + self.transform_weight - 1) > 1e-9:
            raise ValueError("load_weight + transform_weight must be 1")
        if not 0 <= self.partial_factor < 1:
            raise ValueError("partial_factor must be in [0, 1): a partial table must earn less than a full match")

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT = RewardSettings()
