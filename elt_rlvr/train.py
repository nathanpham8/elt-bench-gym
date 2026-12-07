"""RL training on ELT-Bench with tinker-cookbook's own loop (requirement 3: a Tinker RL step on execution rewards).

Reused from tinker-cookbook, unchanged: tinker_cookbook.rl.train.main and everything under it. Per batch it asks the
dataset for groups, runs each group's attempts with the current weights, centers each group's rewards into advantages
(reward minus the group's mean), builds the training examples, runs forward_backward and one Adam step on Tinker, and
publishes the new weights for the next batch.

Added here:
1. EltDatasetBuilder / EltDataset: each batch is `groups_per_batch` groups of `group_size` attempts at one task.
2. A record of every batch (batch_NNNNNN/batch.json): every attempt's report, each group's rewards and advantages,
   whether a group had constant reward and whether the loop dropped it, the training metrics the loop logged, and the
   sampler path before and after. The record is taken where the loop already calls into our code (the group's
   compute_group_rewards and the dataset's get_batch) and from the files the loop writes, so the loop is not changed.
3. Redaction by value of everything the loop prints or writes (its log, rollout exports and HTML).
4. A spending guard. The loop builds one training example per attempt as long as every prompt extends the one
   before it. A reply the renderer writes back differently from how it was sampled (an extra blank line before a
   closing tag is enough) starts a new example that repeats the whole context, and training is billed per token.
   Each group's record says how many examples and tokens its attempts became, and the run stops before the
   training step if they would cost more than max_training_dollars at list price.

5. One attempt's failure stays one attempt's (KeepValid, a rollout strategy handed to the loop through its own
   setting rollout_error_tolerance). An attempt is invalid only when the failure is ours: it could not be started,
   it could not be graded, or its sampling call failed. It is marked with the reason, logged, and left out of the
   group the loop trains on. A group trains if at least half of its attempts are valid (4 of 8). Otherwise the batch
   is skipped: nothing is trained, the loop goes on to the next batch, and after max_skipped_batches skipped batches
   in a row the run stops.
6. A spending cap for the whole run (max_run_dollars), counting sampling and training at list price over every
   group on record in the run folder, resumed parts included. It is checked before each batch.
   Both stops (5 and 6) are clean: the weights of every trained batch are already saved, the records are written,
   run.json says why, and the run can be resumed.

A constant-reward group is never skipped silently: it is named in the log when it happens and in batch.json.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import chz
from tinker_cookbook.completers import TokenCompleter
from tinker_cookbook.exceptions import AllTrajectoriesFailedError
from tinker_cookbook.rl import train as cookbook
from tinker_cookbook.rl import types
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.rollout_strategy import RolloutResult, RolloutStrategy
from tinker_cookbook.utils.misc_utils import all_same

from elt_rlvr import redact
from elt_rlvr.backends import ISOLATION_KINDS, refuse_host_for_model
from elt_rlvr.env import MODEL, RENDERER, EltEnvGroupBuilder, InvalidAttempt, Limits
from elt_rlvr.settings import DEFAULT_ISOLATION, ISOLATION, PRICE, RewardSettings
from elt_rlvr.tasks import REPO

logger = logging.getLogger(__name__)

COOKBOOK = "cookbook"  # the loop's own folder under the run folder: metrics.jsonl, checkpoints.jsonl, logs.log, exports
RUN = "run.json"
NOT_RESUMED = "not_resumed"  # batch folders of an earlier start of this run that a resume samples again


@dataclass(frozen=True)
class Run:
    """Everything one training run is set by. The defaults are the decided settings; scripts/train.py fills the rest."""

    out: str  # run folder; holds transcripts, so it must stay outside git
    task: str = "human_resources"
    mode: str = "transform_only"
    kind: str = "snowflake"
    isolation: str = DEFAULT_ISOLATION  # "shared": a stock ELT-Bench setup; "per_attempt" is stricter (docs/isolation.md)
    agent_password_key: str | None = None
    group_size: int = 8
    groups_per_batch: int = 1
    batches: int = 1
    max_turns: int = 40
    wall_clock_minutes: float = 30
    learning_rate: float = 1e-5  # as in the cookbook's harbor_rl recipe
    lora_rank: int = 32  # cookbook default
    loss_fn: str = "importance_sampling"  # cookbook default
    remove_constant_reward_groups: bool = False  # cookbook default
    max_training_dollars: float | None = 2.0  # per group, at list price; None: no limit
    max_group_dollars: float | None = None  # per group, sampling plus training, at list price; None: no limit
    max_run_dollars: float | None = 10.0  # the whole run, sampling plus training, at list price; None: no limit
    min_valid_attempts: int | None = None  # a group trains with at least this many valid attempts; None: half of it
    max_skipped_batches: int = 3  # this many skipped batches in a row stop the run
    # a kept checkpoint (training state and sampler weights) after every this many trained batches. Above 1, the
    # state alone is also saved after every other trained batch and replaces the one before, so a resume always
    # starts from the last trained batch (the cookbook's rolling checkpoint)
    save_every: int = 1
    cell_credit: bool = False  # the reward trained on: partial credit by cells instead of by columns (settings.py)
    # the per-turn record of the first turn at which each target table was correct (episode.Attempt). Recorded only,
    # never scored. Off saves a Snowflake connection per turn; reports then say the record was not taken
    progress_check: bool = True
    # a group whose valid attempts all got the same reward is not trained on (every advantage is 0): no training
    # pass, no training cost. Not counted as a skipped batch
    skip_constant_groups: bool = False
    # end the run cleanly after this many batches in a row in which every valid attempt got reward 1; None: never
    stop_after_solved_batches: int | None = None
    print_rollouts: bool = False  # the loop's full-text dump of sampled attempts in the log

    def min_valid(self) -> int:
        return self.min_valid_attempts if self.min_valid_attempts is not None else math.ceil(self.group_size / 2)

    def limits(self) -> Limits:
        return Limits(max_turns=self.max_turns, wall_clock_seconds=self.wall_clock_minutes * 60)

    def reward_settings(self) -> RewardSettings:
        return RewardSettings(cell_credit=self.cell_credit)


def batch_dir(out: str | Path, index: int) -> Path:
    return Path(out) / f"batch_{index:06d}"


class TrainingBudgetExceeded(RuntimeError):
    """A group's training examples would cost more than the run allows. Raised before anything is trained."""


class RunStopped(Exception):
    """The run ends here on purpose, before a batch: the spending cap, or too many skipped batches in a row.
    Raised from the dataset when the loop asks for the next batch; train() ends the run cleanly on it."""


class ConstantGroup(AllTrajectoriesFailedError):
    """Every valid attempt of a group got the same reward and the run is set to leave such groups out. The loop
    answers this error by dropping the group: with one group per batch nothing is trained for the batch."""


NOT_TRAINED = "constant reward, not trained"  # a batch status: sampled and graded, left out on purpose
ROLLING = "rolling_checkpoint_"  # the cookbook's name for the task that saves the state after a batch
KEEP_SECONDS = 7 * 24 * 3600  # how long Tinker keeps a saved state or sampler (the cookbook's default for checkpoints)
SOLVED = 1 - 1e-9


class SamplingFailed(Exception):
    """The sampling call of one attempt raised. Ours or Tinker's, never the attempt's: the attempt is invalid."""


class _TaggedSampler(TokenCompleter):
    """The loop's policy, unchanged, except that an exception from it is known to come from sampling."""

    def __init__(self, inner: TokenCompleter):
        self.inner = inner

    async def __call__(self, model_input, stop, *, max_tokens=None):
        try:
            return await self.inner(model_input, stop, max_tokens=max_tokens)
        except Exception as e:  # noqa: BLE001
            raise SamplingFailed(f"{type(e).__name__}: {e}") from e


def _dollars(prompt: int, cached: int, sampled: int) -> float:
    return ((prompt - cached) * PRICE["prompt"] + cached * PRICE["cached_prompt"] + sampled * PRICE["sampled"]) / 1e6


def invalidate(index: int, env, error: Exception) -> dict:
    """Mark the attempt of a failed rollout invalid, with the reason, and free what it holds. Returns its entry for
    the group record. An attempt that our side could not start or grade already has its invalid report."""
    attempt = env.message_env.attempt
    if isinstance(error, InvalidAttempt):
        reason = str(error)
    elif isinstance(error, SamplingFailed):
        reason = f"sampling: {error}"
    else:  # raised by the loop's own rollout code, outside the attempt's turns
        reason = f"rollout: {type(error).__name__}: {error}"
    attempt.abort(reason)  # does nothing if the attempt already has a report
    getattr(env, "release", lambda: None)()  # full mode, one at a time: the next attempt of the group may start
    report = attempt.report or {}
    usage = dict(getattr(env, "usage", None) or {"turns": 0, "prompt_tokens": 0, "sampled_tokens": 0})
    return {"index": index, "attempt_id": report.get("attempt_id"),
            "reason": report.get("invalid_reason") or reason, "report_status": report.get("status"), **usage,
            # no cache discount is known for a rollout that failed: priced as if nothing was cached
            "dollars_at_list_price": round(_dollars(usage["prompt_tokens"], 0, usage["sampled_tokens"]), 4)}


@dataclass(frozen=True)
class KeepValid(RolloutStrategy):
    """How a group's attempts are run: all at once, and an exception in one of them ends only that one.

    The loop's default (FailFast) ends the whole run on the first exception. Here the failed attempt is marked
    invalid with its reason and left out; the group goes on to training with the valid ones if there are at least
    `min_valid`. With fewer, the group is recorded as skipped and AllTrajectoriesFailedError is raised, which the
    loop answers by training nothing for this batch and going on. Nothing is retried here: the one retry of a step
    that failed on our side is inside the attempt (episode._twice).

    catches_group_errors stays False, so an error of the group as a whole still ends the run: above all the spending
    guards, which must stop a run and not merely skip a batch."""

    min_valid: int = 1

    async def execute(self, env_group_builder, policy: TokenCompleter) -> RolloutResult:
        from tinker_cookbook.rl.rollouts import do_single_rollout
        envs = await env_group_builder.make_envs()
        policy = _TaggedSampler(policy)
        ended = await asyncio.gather(*(do_single_rollout(policy, env) for env in envs), return_exceptions=True)
        for end in ended:
            if isinstance(end, BaseException) and not isinstance(end, Exception):
                raise end  # cancelled or interrupted: not an attempt's failure
        trajectories, kept, invalid, errors = [], [], [], []
        for index, (env, end) in enumerate(zip(envs, ended)):
            if not isinstance(end, Exception):
                trajectories.append(end)
                kept.append(env)
                continue
            entry = await asyncio.to_thread(invalidate, index, env, end)
            invalid.append(entry)
            errors.append(types.RolloutError(error_type=type(end).__name__, error_message=entry["reason"]))
            logger.warning("INVALID ATTEMPT: %s (position %d of %d) is left out of training: %s",
                           entry["attempt_id"], index, len(envs), entry["reason"])
        env_group_builder.invalid = invalid
        if len(trajectories) < self.min_valid:
            why = (f"only {len(trajectories)} of {len(envs)} attempts were valid; at least {self.min_valid} are needed "
                   f"to train on a group")
            env_group_builder.record_skipped(trajectories, kept, why)
            raise AllTrajectoriesFailedError(f"SKIPPED BATCH: {why}. Nothing is trained for this group.")
        return RolloutResult(trajectories=trajectories, envs=kept, errors=errors)


class RecordedGroupBuilder(EltEnvGroupBuilder):
    """EltEnvGroupBuilder that writes down what its group did, at the point where the loop asks for group rewards."""

    def __init__(self, *args, batch: int, group: int, max_training_dollars: float | None = None,
                 max_group_dollars: float | None = None, skip_constant: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch, self.group, self.max_training_dollars = batch, group, max_training_dollars
        self.skip_constant = skip_constant
        self.max_group_dollars = max_group_dollars
        self.invalid: list[dict] = []  # the attempts KeepValid left out of this group, with their reasons

    def _write(self, record: dict) -> None:
        folder = Path(self.runs)
        folder.mkdir(parents=True, exist_ok=True)
        text = redact.redact(json.dumps(record, indent=1, default=str), redact.everything())
        (folder / f"group_{self.group}.json").write_text(text)

    def record_skipped(self, trajectories: list, envs: list, why: str) -> None:
        """Too few valid attempts: the group is on record with what its valid attempts scored, and is not trained."""
        record = group_record(self, trajectories, envs, [0.0] * len(trajectories))
        record["skipped"] = why
        self._write(record)

    async def compute_group_rewards(self, trajectory_group, env_group):
        out = await super().compute_group_rewards(trajectory_group, env_group)  # the cookbook's default: no group bonus
        record = group_record(self, list(trajectory_group), list(env_group), [r for r, _ in out])
        cost, limit = record["training"]["dollars_at_list_price"], self.max_training_dollars
        if limit is not None and cost > limit:
            record["stopped_before_training"] = (
                f"training on this group would cost ${cost:.2f} at list price ({record['training']['tokens']} tokens "
                f"in {record['training']['examples']} examples from {record['group_size']} attempts), above the limit "
                f"of ${limit:.2f} (max_training_dollars)")
        spent, both = record["sampling"]["dollars_at_list_price"], self.max_group_dollars
        if both is not None and spent + cost > both and "stopped_before_training" not in record:
            record["stopped_before_training"] = (
                f"sampling this group cost ${spent:.2f} and training on it would cost ${cost:.2f} at list price, "
                f"together above the limit of ${both:.2f} (max_group_dollars)")
        constant = record["constant_reward"] and "stopped_before_training" not in record
        if constant and self.skip_constant:
            record["not_trained"] = (f"all {len(record['rewards'])} valid attempts got reward "
                                     f"{record['rewards'][0] if record['rewards'] else None}: every advantage is 0, so "
                                     f"the training pass is left out (skip_constant_groups)")
        self._write(record)
        if "stopped_before_training" in record:
            raise TrainingBudgetExceeded(f"batch {self.batch} group {self.group}: {record['stopped_before_training']}")
        if "not_trained" in record:
            raise ConstantGroup(f"CONSTANT REWARD, NOT TRAINED: batch {self.batch} group {self.group}: {record['not_trained']}")
        if record["constant_reward"]:
            logger.warning("CONSTANT REWARD: batch %d group %d: all %d attempts got reward %s. Every advantage is 0, "
                           "so training on this group changes no weight.", self.batch, self.group,
                           len(record["rewards"]), record["rewards"][0] if record["rewards"] else None)
        return out


def splits(trajectory, tokenizer=None, context: int = 12) -> list[dict]:
    """Where an attempt stops being one training example. The loop keeps one example while each prompt is exactly the
    previous prompt plus the reply as sampled. When the renderer writes a reply back differently, the next prompt no
    longer extends it and the loop starts a new example that repeats the whole context. For each such place: the
    turn whose reply came back changed, how far into that reply the first different token is (negative: an earlier
    part of the prompt changed), and the text around it as sampled and as written back."""
    out = []
    for turn, (before, after) in enumerate(zip(trajectory.transitions, trajectory.transitions[1:]), start=1):
        try:
            prompt, nxt = before.ob.to_ints(), after.ob.to_ints()
        except Exception:  # noqa: BLE001: a prompt that is not plain tokens cannot be compared here
            continue
        sampled = [*prompt, *before.ac.tokens]
        if nxt[:len(sampled)] == sampled:
            continue
        at = next((i for i, (a, b) in enumerate(zip(sampled, nxt)) if a != b), min(len(sampled), len(nxt)))
        place = {"turn": turn, "offset_in_reply": at - len(prompt), "reply_tokens": len(before.ac.tokens)}
        if tokenizer is not None:
            lo = max(at - context, 0)
            place["as_sampled"] = tokenizer.decode(sampled[lo:at + context])
            place["as_written_back"] = tokenizer.decode(nxt[lo:at + context])
        out.append(place)
    return out


def group_record(builder: RecordedGroupBuilder, trajectories: list, envs: list, group_rewards: list[float]) -> dict:
    """Rewards as the loop will total them, advantages by the loop's own function, and each attempt's report."""
    group = types.TrajectoryGroup(trajectories, group_rewards, [{} for _ in trajectories])
    rewards = [float(r) for r in group.get_total_rewards()]
    centered = compute_advantages([group])
    advantages = [float(a) for a in centered[0].tolist()] if rewards else []
    # the training examples the loop will build from these attempts, by its own function
    data, about = assemble_training_data([group], centered)
    examples = [[d.model_input.length for d, m in zip(data, about) if m["traj_idx"] == i] for i in range(len(rewards))]
    attempts, usage = [], {"prompt_tokens": 0, "cached_prompt_tokens": 0, "sampled_tokens": 0}
    started = [id(a) for a in getattr(builder, "_attempts", [])]  # position in the group as it was started
    for i, (trajectory, env) in enumerate(zip(trajectories, envs)):
        prompt = sum(t.ob.length for t in trajectory.transitions)
        cached = sum(t.ac.prompt_cache_hit_tokens or 0 for t in trajectory.transitions)
        sampled = sum(len(t.ac.tokens) for t in trajectory.transitions)
        report = getattr(getattr(env, "message_env", None), "attempt", None)
        report = (report.report if report is not None else None) or {}
        own = getattr(getattr(env, "message_env", None), "attempt", None)
        attempts.append({"index": started.index(id(own)) if id(own) in started else i,
                         "attempt_id": report.get("attempt_id"), "reward": rewards[i],
                         "advantage": advantages[i], "turns": len(trajectory.transitions),
                         "stop_reason": report.get("stop_reason"), "submitted": report.get("submitted"),
                         "prompt_tokens": prompt, "cached_prompt_tokens": cached, "sampled_tokens": sampled,
                         "longest_prompt": max((t.ob.length for t in trajectory.transitions), default=0),
                         "training_examples": len(examples[i]), "training_tokens": sum(examples[i]),
                         "splits": splits(trajectory, getattr(getattr(env, "renderer", None), "tokenizer", None)),
                         "report": report})
        usage["prompt_tokens"] += prompt
        usage["cached_prompt_tokens"] += cached
        usage["sampled_tokens"] += sampled
    # what the invalid attempts sampled before they failed was paid for too: it counts in the group's sampling cost
    invalid = list(getattr(builder, "invalid", []))
    lost = {"attempts": len(invalid), "prompt_tokens": sum(x["prompt_tokens"] for x in invalid),
            "sampled_tokens": sum(x["sampled_tokens"] for x in invalid),
            "dollars_at_list_price": round(sum(x["dollars_at_list_price"] for x in invalid), 4)}
    usage["invalid_attempts"] = lost
    usage["dollars_at_list_price"] = round(
        _dollars(usage["prompt_tokens"], usage["cached_prompt_tokens"], usage["sampled_tokens"])
        + lost["dollars_at_list_price"], 4)
    tokens = sum(sum(e) for e in examples)
    training = {"examples": len(data), "tokens": tokens, "longest_example": max((max(e) for e in examples if e), default=0),
                "dollars_at_list_price": round(tokens * PRICE["trained"] / 1e6, 4)}
    return {"batch": builder.batch, "group": builder.group, "task": builder.task_name, "mode": builder.mode,
            "kind": builder.kind, "isolation": builder.isolation if builder.kind in ISOLATION_KINDS else "not_applicable",
            # group_size: the attempts the loop trains on (the valid ones). attempts_started: the group as asked for.
            "group_size": len(rewards), "attempts_started": len(rewards) + len(invalid),
            "rewards": rewards, "reward_mean": sum(rewards) / len(rewards) if rewards else None,
            "advantages": advantages, "constant_reward": all_same(rewards), "sampling": usage, "training": training,
            "attempts": attempts, "invalid_attempts": invalid}


class EltDataset(types.RLDataset):
    def __init__(self, settings: "EltDatasetBuilder"):
        self.settings = settings

    def __len__(self) -> int:
        return self.settings.batches

    def get_batch(self, index: int) -> Sequence[types.EnvGroupBuilder]:
        s = self.settings
        # the batches before this one are done: write their records, redact their exports
        records = finish(s.out, upto=index)
        why = why_stop(s.out, records, index, s.max_run_dollars, s.max_skipped_batches, s.stop_after_solved_batches)
        if why:
            raise RunStopped(f"before batch {index}: {why}")
        folder = batch_dir(s.out, index)
        folder.mkdir(parents=True, exist_ok=True)
        limits = Limits(max_turns=s.max_turns, wall_clock_seconds=s.wall_clock_seconds)
        return [RecordedGroupBuilder(s.task, s.group_size, kind=s.kind, mode=s.mode, model_name=s.model_name,
                                     renderer_name=s.renderer_name, limits=limits, runs=str(folder),
                                     isolation=s.isolation, agent_password_key=s.agent_password_key,
                                     batch=index, group=g, max_training_dollars=s.max_training_dollars,
                                     max_group_dollars=s.max_group_dollars, skip_constant=s.skip_constant_groups,
                                     settings=RewardSettings(cell_credit=s.cell_credit),
                                     progress_check=s.progress_check)
                for g in range(s.groups_per_batch)]


@chz.chz
class EltDatasetBuilder(types.RLDatasetBuilder):
    """What the loop is given as its dataset: `batches` batches of attempts at one task. No test set."""

    out: str
    task: str = "human_resources"
    mode: str = "transform_only"
    kind: str = "snowflake"
    isolation: str = DEFAULT_ISOLATION
    agent_password_key: str | None = None
    group_size: int = 8
    groups_per_batch: int = 1
    batches: int = 1
    max_turns: int = 40
    wall_clock_seconds: float = 1800
    max_training_dollars: float | None = 2.0
    max_group_dollars: float | None = None
    max_run_dollars: float | None = None
    max_skipped_batches: int = 3
    cell_credit: bool = False
    progress_check: bool = True
    skip_constant_groups: bool = False
    stop_after_solved_batches: int | None = None
    model_name: str = MODEL
    renderer_name: str = RENDERER

    async def __call__(self) -> tuple[types.RLDataset, types.RLDataset | None]:
        return EltDataset(self), None


def config(run: Run, scripted_policy: bool = False) -> cookbook.Config:
    """The cookbook's Config for a run. Left at the cookbook's defaults: Adam (beta1 0.9, beta2 0.95, eps 1e-8),
    temperature 1, one optimizer step per batch, no KL penalty. Ours: the rollout strategy KeepValid in place of the
    loop's fail-fast, and the checkpoints. With save_every=1 every trained batch leaves a kept checkpoint (state and
    sampler path). With save_every=N a kept checkpoint every N batches, and after every other trained batch the
    state alone (the loop's rolling checkpoint, which replaces the one before), kept as long as a checkpoint is, so
    a resume starts from the last trained batch either way.

    The loop samples from a model, so a kind that runs commands on this machine is refused. `scripted_policy` is for
    code that replaces Tinker with written replies (the tests)."""
    refuse_host_for_model(run.kind, scripted_policy)
    if run.isolation not in ISOLATION:
        raise ValueError(f"isolation must be one of {ISOLATION}")
    if run.save_every < 1:
        raise ValueError("save_every must be at least 1")
    if run.stop_after_solved_batches is not None and run.stop_after_solved_batches < 1:
        raise ValueError("stop_after_solved_batches must be at least 1")
    if not 1 <= run.min_valid() <= run.group_size:
        raise ValueError(f"min_valid_attempts must be between 1 and the group size ({run.group_size})")
    builder = EltDatasetBuilder(
        out=str(run.out), task=run.task, mode=run.mode, kind=run.kind, isolation=run.isolation,
        agent_password_key=run.agent_password_key, group_size=run.group_size, groups_per_batch=run.groups_per_batch,
        batches=run.batches, max_turns=run.max_turns, wall_clock_seconds=run.wall_clock_minutes * 60,
        max_training_dollars=run.max_training_dollars, max_group_dollars=run.max_group_dollars,
        max_run_dollars=run.max_run_dollars, max_skipped_batches=run.max_skipped_batches, cell_credit=run.cell_credit,
        progress_check=run.progress_check,
        skip_constant_groups=run.skip_constant_groups, stop_after_solved_batches=run.stop_after_solved_batches)
    made = cookbook.Config(
        learning_rate=run.learning_rate, dataset_builder=builder, model_name=MODEL, renderer_name=RENDERER,
        recipe_name="elt_bench_rlvr", max_tokens=run.limits().max_generation_tokens,
        log_path=str(Path(run.out) / COOKBOOK), loss_fn=run.loss_fn, lora_rank=run.lora_rank,
        save_every=run.save_every, rolling_save_every=1 if run.save_every > 1 else 0, rolling_ttl_seconds=KEEP_SECONDS,
        remove_constant_reward_groups=run.remove_constant_reward_groups,
        rollout_error_tolerance=KeepValid(min_valid=run.min_valid()))
    if not isinstance(made.effective_rollout_strategy(), KeepValid):
        raise ValueError("the cookbook did not take our rollout strategy")
    return made


def group_cost(group: dict) -> float:
    """What a recorded group cost at list price: its sampling, and its training unless it was skipped or stopped
    before the training step. A group recorded as about to train counts as trained."""
    cost = group["sampling"]["dollars_at_list_price"]
    if not group.get("skipped") and not group.get("stopped_before_training") and not group.get("not_trained"):
        cost += group["training"]["dollars_at_list_price"]
    return cost


def spent(out: str | Path) -> dict:
    """Dollars at list price over every group on record in the run folder: its batches, and the batches a resume set
    aside (their sampling was paid for too). What a batch sampled before the process was killed is on no record."""
    out = Path(out)
    batches: dict[str, float] = {}
    for path in [*out.glob("batch_[0-9]*/group_*.json"), *out.glob(f"{NOT_RESUMED}/*/group_*.json")]:
        name = str(path.parent.relative_to(out))
        batches[name] = batches.get(name, 0.0) + group_cost(json.loads(path.read_text()))
    return {"dollars_at_list_price": round(sum(batches.values()), 4),
            "largest_batch": round(max(batches.values(), default=0.0), 4), "batches": len(batches)}


def why_stop(out: str | Path, records: list[dict], index: int, max_run_dollars: float | None,
             max_skipped_batches: int, stop_after_solved_batches: int | None = None) -> str | None:
    """Should the run end before batch `index`? `records` are the batch records before it."""
    if stop_after_solved_batches:
        solved = 0
        for record in sorted(records, key=lambda r: -r["batch"]):
            if not record.get("solved"):
                break
            solved += 1
        if solved >= stop_after_solved_batches:
            return (f"in each of the last {solved} batches every valid attempt got reward 1 "
                    f"(stop_after_solved_batches={stop_after_solved_batches}): the task is solved at these settings")
    skipped = 0
    for record in sorted(records, key=lambda r: -r["batch"]):
        if record["status"] != "skipped":
            break
        skipped += 1
    if skipped >= max_skipped_batches:
        return (f"the last {skipped} batches were skipped for too few valid attempts (max_skipped_batches="
                f"{max_skipped_batches}): something on our side keeps failing")
    if max_run_dollars is not None:
        so_far = spent(out)
        total, largest = so_far["dollars_at_list_price"], so_far["largest_batch"]
        if total >= max_run_dollars:
            return f"the run has cost ${total:.2f} at list price, at or above its cap of ${max_run_dollars:.2f} (max_run_dollars)"
        if total + largest > max_run_dollars:
            return (f"the run has cost ${total:.2f} at list price and its most expensive batch cost ${largest:.2f}: "
                    f"one more like it would pass the cap of ${max_run_dollars:.2f} (max_run_dollars)")
    return None


def dropped_by_cookbook(constant: list[bool], remove: bool) -> list[int]:
    """Which groups of a batch the cookbook's synchronous loop leaves out of training, by its own rule
    (rl.data_processing.remove_constant_reward_groups): none unless remove_constant_reward_groups is on; then every
    constant-reward group, except that when all are constant it keeps the first so the batch is not empty."""
    if not remove:
        return []
    if all(constant):
        return list(range(1, len(constant)))
    return [i for i, c in enumerate(constant) if c]


def _jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def finish(out: str | Path, upto: int | None = None) -> list[dict]:
    """Write batch.json for every batch folder (those before `upto`, or all), from the group records and the files
    the loop wrote, then replace known secret values in everything under the run folder. Safe to repeat."""
    out = Path(out)
    log = out / COOKBOOK
    settings = json.loads((out / RUN).read_text()) if (out / RUN).is_file() else {}
    remove = bool(settings.get("remove_constant_reward_groups", False))
    metrics: dict[int, dict] = {}
    for row in _jsonl(log / "metrics.jsonl"):
        if row.get("step") is not None:
            metrics.setdefault(row["step"], {}).update(row)
    # Saved after a batch (row["batch"] is the batch that samples from it): a kept checkpoint has a state path and a
    # sampler path, a rolling one the state path alone. The first row of a batch is the one written right after the
    # training step. A batch that trained nothing saved nothing: the weights stay those of the last row before it.
    saved: dict[int, dict] = {}
    for row in _jsonl(log / "checkpoints.jsonl"):
        if row.get("batch") is not None and (row.get("sampler_path") or row.get("state_path")):
            first = saved.setdefault(row["batch"], {})
            for key in ("sampler_path", "state_path"):
                if row.get(key) and not first.get(key):
                    first[key] = row[key]
    records = []
    for folder in sorted(out.glob("batch_[0-9]*")):
        index = int(folder.name.split("_")[1])
        if upto is not None and index >= upto:
            continue
        groups = [json.loads(p.read_text()) for p in sorted(folder.glob("group_*.json"))]
        constant = [g["group"] for g in groups if g["constant_reward"]]
        dropped = [groups[i]["group"] for i in dropped_by_cookbook([g["constant_reward"] for g in groups], remove)]
        row = metrics.get(index)
        trained = row is not None and any(k.startswith("optim/") and k != "optim/lr" for k in row)
        reports = sorted(str(p.relative_to(out)) for p in folder.glob("*/report.json"))
        notes = []
        for g in groups:
            if g["constant_reward"]:
                kept = ("left out of training" if g.get("not_trained") else
                        "dropped by the loop before training" if g["group"] in dropped else
                        "not dropped: the loop trained on it" if trained else "not dropped")
                notes.append(f"group {g['group']}: CONSTANT REWARD, all {g['group_size']} attempts got "
                             f"{g['rewards'][0] if g['rewards'] else None}. Every advantage is 0, so it gives no "
                             f"training signal ({kept}).")
            if g.get("stopped_before_training"):
                notes.append(f"group {g['group']}: STOPPED BEFORE TRAINING: {g['stopped_before_training']}")
            if g.get("skipped"):
                notes.append(f"group {g['group']}: SKIPPED, nothing trained: {g['skipped']}")
            if g.get("not_trained"):
                notes.append(f"group {g['group']}: NOT TRAINED: {g['not_trained']}")
            for x in g.get("invalid_attempts", []):
                notes.append(f"group {g['group']}: INVALID ATTEMPT {x['attempt_id']} (position {x['index']}), left out "
                             f"of training: {x['reason']}")
        if not groups:
            notes.append("no group was graded: the batch stopped before the loop asked for group rewards "
                         "(see the attempt reports and the loop's logs.log)")
        last = max((b for b in saved if b <= index), default=None)  # the last save before this batch sampled
        before, after = saved.get(last) if last is not None else None, saved.get(index + 1) if trained else None
        skipped = bool(groups) and all(g.get("skipped") for g in groups)
        left_out = bool(groups) and all(g.get("not_trained") or g.get("skipped") for g in groups) and not skipped
        dropped = sorted({*dropped, *(g["group"] for g in groups if g.get("not_trained"))})
        record = {
            "batch": index,
            "status": ("trained" if trained else "skipped" if skipped else NOT_TRAINED if left_out
                       else "sampled and graded, not trained" if groups else "failed before grading"),
            # every valid attempt of every group got reward 1 (a skipped batch is not solved)
            "solved": bool(groups) and all(not g.get("skipped") and g["rewards"] and min(g["rewards"]) >= SOLVED
                                           for g in groups),
            "valid_attempts": [g["group_size"] for g in groups],
            "invalid_attempts": [len(g.get("invalid_attempts", [])) for g in groups],
            "cost_at_list_price": round(sum(group_cost(g) for g in groups), 4),
            "rewards": [g["rewards"] for g in groups], "advantages": [g["advantages"] for g in groups],
            "constant_reward_groups": constant, "dropped_groups": dropped,
            "training_signal": bool(groups) and any(not g["constant_reward"] for g in groups
                                                    if g["group"] not in dropped and not g.get("skipped")),
            "notes": notes,
            # the weights this batch sampled from: the sampler path if that save was a kept checkpoint, and the
            # training state saved at the same moment (what a resume loads)
            "sampler_path_before": before.get("sampler_path") if before else None,
            "state_path_before": before.get("state_path") if before else None,
            "weights_before_saved_after_batch": last - 1 if last is not None else None,
            "sampler_before_note": None if before else (
                f"{settings.get('model', MODEL)} with a new LoRA adapter (nothing trained yet, no saved path)"),
            "sampler_path_after": after.get("sampler_path") if after else None,
            "state_path_after": after.get("state_path") if after else None,
            "training_metrics": row if trained else None,
            "loop_metrics": row,
            "attempt_reports": reports,
            "groups": groups,
        }
        (folder / "batch.json").write_text(redact.redact(json.dumps(record, indent=1, default=str), redact.everything()))
        records.append(record)
    redact.redact_tree(out, redact.everything())
    return records


def redact_logging(print_rollouts: bool = False) -> None:
    """Known secret values are replaced in every log record before any handler (console, the loop's logs.log) sees
    it. The loop also logs the full text of up to four sampled attempts per batch; unless asked for, that record is
    replaced by one line (the attempts' transcripts are kept, redacted, beside their reports)."""
    base = redact.known()
    make = logging.getLogRecordFactory()
    if getattr(make, "elt_redacting", False):
        return

    def factory(*args, **kwargs):
        record = make(*args, **kwargs)
        try:
            text = record.getMessage()
        except Exception:  # noqa: BLE001: a record that cannot be formatted is the logging module's to report
            return record
        if not print_rollouts and record.name == cookbook.logger.name and "====== Trajectory Group ======" in text:
            text = f"(full text of sampled attempts not printed: {len(text)} characters; see each attempt's transcript.json)"
        clean = redact.redact(text, {**base, **redact.SEEN})
        if clean != record.msg:
            record.msg, record.args = clean, None
        return record

    factory.elt_redacting = True
    logging.setLogRecordFactory(factory)


def check_out(out: Path, resume: bool = False) -> None:
    out = out.expanduser().resolve()
    inside = REPO.resolve() in out.parents or out == REPO.resolve()
    if inside and (REPO / "runs").resolve() not in (out, *out.parents):
        raise SystemExit(f"{out} is inside the repository: a run keeps transcripts, which stay out of git. "
                         f"Use a folder outside it (or under runs/, which is git-ignored).")
    if (out / COOKBOOK / "checkpoints.jsonl").is_file() and not resume:
        raise SystemExit(f"{out} already holds a training run. Use a new folder, or resume it on purpose.")


def set_aside(out: Path) -> tuple[int, list[str]]:
    """Before a resume. The loop starts again at the batch its last saved weights belong to (the last line of
    checkpoints.jsonl with a state path). Batch folders from that batch on were sampled by the earlier start and
    were never trained into saved weights: they are moved under not_resumed/, so the batch folders hold only what
    the resumed run does. Their group records stay there and still count toward the spending cap.
    Returns (the batch the loop will start at, the folders moved)."""
    rows = [r for r in _jsonl(out / COOKBOOK / "checkpoints.jsonl") if r.get("state_path") and r.get("batch") is not None]
    start = rows[-1]["batch"] if rows else 0
    moved = []
    for folder in sorted(out.glob("batch_[0-9]*")):
        if int(folder.name.split("_")[1]) >= start:
            (out / NOT_RESUMED).mkdir(exist_ok=True)
            n = len(list((out / NOT_RESUMED).glob(f"{folder.name}_*")))
            folder.rename(out / NOT_RESUMED / f"{folder.name}_{n}")
            moved.append(f"{NOT_RESUMED}/{folder.name}_{n}")
    return start, moved


async def train(run: Run, resume: bool = False, scripted_policy: bool = False) -> list[dict]:
    """Run the cookbook's loop for `run`, then write the batch records. Spends Tinker money.

    Ends without an exception when every batch was done, and also when the run stopped itself on purpose (RunStopped:
    the spending cap or too many skipped batches in a row); run.json then says why under "stopped"."""
    out = Path(run.out).expanduser().resolve()
    run = Run(**{**asdict(run), "out": str(out)})
    check_out(out, resume)
    made = config(run, scripted_policy)
    out.mkdir(parents=True, exist_ok=True)
    resumed_at, moved = set_aside(out) if resume else (None, [])
    settings = {**asdict(run), "model": MODEL, "renderer": RENDERER, "limits": asdict(run.limits()),
                "max_tokens_per_turn": made.max_tokens, "temperature": made.temperature,
                "adam": {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8}, "num_substeps": made.num_substeps,
                "rollout_strategy": type(made.effective_rollout_strategy()).__name__, "save_every": made.save_every,
                "rolling_save_every": made.rolling_save_every, "reward_settings": run.reward_settings().as_dict(),
                "min_valid": run.min_valid(), "resumed_at_batch": resumed_at, "set_aside_by_resume": moved,
                "prices_per_million": PRICE, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / RUN).write_text(json.dumps(settings, indent=1))
    redact_logging(run.print_rollouts)
    # attempts block in threads (warehouse, containers, dbt): give a group enough of them
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=max(16, 4 * run.group_size * run.groups_per_batch)))
    started, error, stopped = time.time(), None, None
    try:
        await cookbook.main(made)
    except RunStopped as e:  # on purpose, before a batch: every trained batch has its weights saved
        stopped = str(e)
        # a rolling save is started after a training step and not waited for: let the last one finish
        await asyncio.gather(*(t for t in asyncio.all_tasks() if t.get_name().startswith(ROLLING)), return_exceptions=True)
        logger.warning("RUN STOPPED %s", stopped)
    except BaseException as e:  # the records below are written however the loop ended
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        records = finish(out)
        saved = [r for r in _jsonl(out / COOKBOOK / "checkpoints.jsonl") if r.get("state_path")]
        final = [r for r in saved if r.get("name") == "final"]
        settings.update({
            "ended": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - started, 1),
            "error": redact.redact(error, redact.everything()) if error else None,
            "stopped": redact.redact(stopped, redact.everything()) if stopped else None,
            "final_sampler_path": final[-1].get("sampler_path") if final else None,
            "final_state_path": final[-1].get("state_path") if final else None,
            # the weights a resume would start from, whether or not the loop reached its own end
            "last_saved_batch": saved[-1].get("batch") if saved else None,
            "last_saved_sampler_path": saved[-1].get("sampler_path") if saved else None,
            "last_saved_state_path": saved[-1].get("state_path") if saved else None,
            "spent": spent(out),
            "batches_skipped": sum(r["status"] == "skipped" for r in records),
            "invalid_attempts": sum(sum(r["invalid_attempts"]) for r in records),
            "batches_recorded": [{k: r[k] for k in ("batch", "status", "rewards", "advantages", "valid_attempts",
                                                     "invalid_attempts", "cost_at_list_price", "constant_reward_groups",
                                                     "dropped_groups", "training_signal", "solved", "sampler_path_before",
                                                     "state_path_before", "sampler_path_after", "state_path_after")}
                                 for r in records]})
        (out / RUN).write_text(json.dumps(settings, indent=1, default=str))
    return records


def describe(records: list[dict]) -> str:
    lines = []
    for r in records:
        lines.append(f"batch {r['batch']}: {r['status']}  (valid attempts {r['valid_attempts']}, invalid "
                     f"{r['invalid_attempts']}, ${r['cost_at_list_price']} at list price)")
        for g in r["groups"]:
            lines.append(f"  group {g['group']}: rewards {g['rewards']}  mean {g['reward_mean']:.4g}")
            lines.append(f"           advantages {[round(a, 4) for a in g['advantages']]}")
            lines.append(f"           sampling ${g['sampling']['dollars_at_list_price']}; training examples "
                         f"{g['training']['examples']} from {g['group_size']} attempts, {g['training']['tokens']} tokens, "
                         f"${g['training']['dollars_at_list_price']} at list price")
        for note in r["notes"]:
            lines.append(f"  NOTE {note}")
        lines.append(f"  weights sampled from: {r['sampler_path_before'] or r.get('state_path_before') or r['sampler_before_note']}")
        lines.append(f"  saved after: sampler {r['sampler_path_after']}, state {r.get('state_path_after')}")
        rules = [a["report"].get("reward_by_rule") for g in r["groups"] for a in g["attempts"]]
        if rules and all(rules):
            lines.append(f"  rewards by rule: column {[x['column_rule'] for x in rules]}")
            lines.append(f"                   cell   {[x['cell_rule'] for x in rules]}")
        if r["training_metrics"]:
            shown = {k: v for k, v in r["training_metrics"].items() if k.startswith(("optim/", "tokens/", "cost/"))}
            lines.append(f"  training metrics: {json.dumps(shown, default=str)}")
    return "\n".join(lines)
