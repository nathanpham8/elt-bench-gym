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

A constant-reward group is never skipped silently: it is named in the log when it happens and in batch.json.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import chz
from tinker_cookbook.rl import train as cookbook
from tinker_cookbook.rl import types
from tinker_cookbook.rl.data_processing import assemble_training_data, compute_advantages
from tinker_cookbook.rl.rollout_strategy import FailFast
from tinker_cookbook.utils.misc_utils import all_same

from elt_rlvr import redact
from elt_rlvr.env import MODEL, RENDERER, EltEnvGroupBuilder, Limits
from elt_rlvr.settings import ISOLATION, PRICE
from elt_rlvr.tasks import REPO

logger = logging.getLogger(__name__)

COOKBOOK = "cookbook"  # the loop's own folder under the run folder: metrics.jsonl, checkpoints.jsonl, logs.log, exports
RUN = "run.json"


@dataclass(frozen=True)
class Run:
    """Everything one training run is set by. The defaults are the decided settings; scripts/train.py fills the rest."""

    out: str  # run folder; holds transcripts, so it must stay outside git
    task: str = "human_resources"
    mode: str = "transform_only"
    kind: str = "snowflake"
    isolation: str = "per_attempt"  # our own runs; "shared" works on a stock ELT-Bench setup (docs/isolation.md)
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
    print_rollouts: bool = False  # the loop's full-text dump of sampled attempts in the log

    def limits(self) -> Limits:
        return Limits(max_turns=self.max_turns, wall_clock_seconds=self.wall_clock_minutes * 60)


def batch_dir(out: str | Path, index: int) -> Path:
    return Path(out) / f"batch_{index:06d}"


class TrainingBudgetExceeded(RuntimeError):
    """A group's training examples would cost more than the run allows. Raised before anything is trained."""


class RecordedGroupBuilder(EltEnvGroupBuilder):
    """EltEnvGroupBuilder that writes down what its group did, at the point where the loop asks for group rewards."""

    def __init__(self, *args, batch: int, group: int, max_training_dollars: float | None = None,
                 max_group_dollars: float | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.batch, self.group, self.max_training_dollars = batch, group, max_training_dollars
        self.max_group_dollars = max_group_dollars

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
        folder = Path(self.runs)
        folder.mkdir(parents=True, exist_ok=True)
        text = redact.redact(json.dumps(record, indent=1, default=str), redact.everything())
        (folder / f"group_{self.group}.json").write_text(text)
        if "stopped_before_training" in record:
            raise TrainingBudgetExceeded(f"batch {self.batch} group {self.group}: {record['stopped_before_training']}")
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
    for i, (trajectory, env) in enumerate(zip(trajectories, envs)):
        prompt = sum(t.ob.length for t in trajectory.transitions)
        cached = sum(t.ac.prompt_cache_hit_tokens or 0 for t in trajectory.transitions)
        sampled = sum(len(t.ac.tokens) for t in trajectory.transitions)
        report = getattr(getattr(env, "message_env", None), "attempt", None)
        report = (report.report if report is not None else None) or {}
        attempts.append({"index": i, "attempt_id": report.get("attempt_id"), "reward": rewards[i],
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
    usage["dollars_at_list_price"] = round(
        ((usage["prompt_tokens"] - usage["cached_prompt_tokens"]) * PRICE["prompt"]
         + usage["cached_prompt_tokens"] * PRICE["cached_prompt"] + usage["sampled_tokens"] * PRICE["sampled"]) / 1e6, 4)
    tokens = sum(sum(e) for e in examples)
    training = {"examples": len(data), "tokens": tokens, "longest_example": max((max(e) for e in examples if e), default=0),
                "dollars_at_list_price": round(tokens * PRICE["trained"] / 1e6, 4)}
    return {"batch": builder.batch, "group": builder.group, "task": builder.task_name, "mode": builder.mode,
            "kind": builder.kind, "isolation": builder.isolation if builder.kind == "snowflake" else "not_applicable",
            "group_size": len(rewards), "rewards": rewards, "reward_mean": sum(rewards) / len(rewards) if rewards else None,
            "advantages": advantages, "constant_reward": all_same(rewards), "sampling": usage, "training": training,
            "attempts": attempts}


class EltDataset(types.RLDataset):
    def __init__(self, settings: "EltDatasetBuilder"):
        self.settings = settings

    def __len__(self) -> int:
        return self.settings.batches

    def get_batch(self, index: int) -> Sequence[types.EnvGroupBuilder]:
        s = self.settings
        finish(s.out, upto=index)  # the batches before this one are done: write their records, redact their exports
        folder = batch_dir(s.out, index)
        folder.mkdir(parents=True, exist_ok=True)
        limits = Limits(max_turns=s.max_turns, wall_clock_seconds=s.wall_clock_seconds)
        return [RecordedGroupBuilder(s.task, s.group_size, kind=s.kind, mode=s.mode, model_name=s.model_name,
                                     renderer_name=s.renderer_name, limits=limits, runs=str(folder),
                                     isolation=s.isolation, agent_password_key=s.agent_password_key,
                                     batch=index, group=g, max_training_dollars=s.max_training_dollars,
                                     max_group_dollars=s.max_group_dollars)
                for g in range(s.groups_per_batch)]


@chz.chz
class EltDatasetBuilder(types.RLDatasetBuilder):
    """What the loop is given as its dataset: `batches` batches of attempts at one task. No test set."""

    out: str
    task: str = "human_resources"
    mode: str = "transform_only"
    kind: str = "snowflake"
    isolation: str = "per_attempt"
    agent_password_key: str | None = None
    group_size: int = 8
    groups_per_batch: int = 1
    batches: int = 1
    max_turns: int = 40
    wall_clock_seconds: float = 1800
    max_training_dollars: float | None = 2.0
    max_group_dollars: float | None = None
    model_name: str = MODEL
    renderer_name: str = RENDERER

    async def __call__(self) -> tuple[types.RLDataset, types.RLDataset | None]:
        return EltDataset(self), None


def config(run: Run) -> cookbook.Config:
    """The cookbook's Config for a run. Left at the cookbook's defaults: Adam (beta1 0.9, beta2 0.95, eps 1e-8),
    temperature 1, one optimizer step per batch, no KL penalty, and its rollout error strategy for this model
    (fail fast). Ours: save_every=1, so every batch leaves a sampler path that the next batch samples from."""
    if run.isolation not in ISOLATION:
        raise ValueError(f"isolation must be one of {ISOLATION}")
    builder = EltDatasetBuilder(
        out=str(run.out), task=run.task, mode=run.mode, kind=run.kind, isolation=run.isolation,
        agent_password_key=run.agent_password_key, group_size=run.group_size, groups_per_batch=run.groups_per_batch,
        batches=run.batches, max_turns=run.max_turns, wall_clock_seconds=run.wall_clock_minutes * 60,
        max_training_dollars=run.max_training_dollars, max_group_dollars=run.max_group_dollars)
    made = cookbook.Config(
        learning_rate=run.learning_rate, dataset_builder=builder, model_name=MODEL, renderer_name=RENDERER,
        recipe_name="elt_bench_rlvr", max_tokens=run.limits().max_generation_tokens,
        log_path=str(Path(run.out) / COOKBOOK), loss_fn=run.loss_fn, lora_rank=run.lora_rank, save_every=1,
        remove_constant_reward_groups=run.remove_constant_reward_groups)
    if not isinstance(made.effective_rollout_strategy(), FailFast):
        raise ValueError("the cookbook's default rollout strategy for this model is no longer fail-fast")
    return made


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
    saved: dict[int, dict] = {}
    for row in _jsonl(log / "checkpoints.jsonl"):
        if row.get("batch") is not None and row.get("sampler_path"):
            saved.setdefault(row["batch"], row)  # the first saved after a batch is the one the next batch samples from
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
                kept = ("dropped by the loop before training" if g["group"] in dropped else
                        "not dropped: the loop trained on it" if trained else "not dropped")
                notes.append(f"group {g['group']}: CONSTANT REWARD, all {g['group_size']} attempts got "
                             f"{g['rewards'][0] if g['rewards'] else None}. Every advantage is 0, so it gives no "
                             f"training signal ({kept}).")
            if g.get("stopped_before_training"):
                notes.append(f"group {g['group']}: STOPPED BEFORE TRAINING: {g['stopped_before_training']}")
        if not groups:
            notes.append("no group was graded: the batch stopped before the loop asked for group rewards "
                         "(see the attempt reports and the loop's logs.log)")
        before, after = saved.get(index), saved.get(index + 1)
        record = {
            "batch": index,
            "status": "trained" if trained else "sampled and graded, not trained" if groups else "failed before grading",
            "rewards": [g["rewards"] for g in groups], "advantages": [g["advantages"] for g in groups],
            "constant_reward_groups": constant, "dropped_groups": dropped,
            "training_signal": bool(groups) and any(not g["constant_reward"] for g in groups if g["group"] not in dropped),
            "notes": notes,
            "sampler_path_before": before["sampler_path"] if before else None,
            "sampler_before_note": None if before else (
                f"{settings.get('model', MODEL)} with a new LoRA adapter (nothing trained yet, no saved path)"
                if index == 0 else "no saved path found for the weights this batch sampled from"),
            "sampler_path_after": after["sampler_path"] if after else None,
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


async def train(run: Run, resume: bool = False) -> list[dict]:
    """Run the cookbook's loop for `run`, then write the batch records. Spends Tinker money."""
    out = Path(run.out).expanduser().resolve()
    run = Run(**{**asdict(run), "out": str(out)})
    check_out(out, resume)
    made = config(run)
    out.mkdir(parents=True, exist_ok=True)
    settings = {**asdict(run), "model": MODEL, "renderer": RENDERER, "limits": asdict(run.limits()),
                "max_tokens_per_turn": made.max_tokens, "temperature": made.temperature,
                "adam": {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8}, "num_substeps": made.num_substeps,
                "rollout_strategy": type(made.effective_rollout_strategy()).__name__, "save_every": made.save_every,
                "prices_per_million": PRICE, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / RUN).write_text(json.dumps(settings, indent=1))
    redact_logging(run.print_rollouts)
    # attempts block in threads (warehouse, containers, dbt): give a group enough of them
    asyncio.get_running_loop().set_default_executor(
        ThreadPoolExecutor(max_workers=max(16, 4 * run.group_size * run.groups_per_batch)))
    started, error = time.time(), None
    try:
        await cookbook.main(made)
    except BaseException as e:  # the records below are written however the loop ended
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        records = finish(out)
        final = [r for r in _jsonl(out / COOKBOOK / "checkpoints.jsonl") if r.get("name") == "final"]
        settings.update({
            "ended": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - started, 1),
            "error": redact.redact(error, redact.everything()) if error else None,
            "final_sampler_path": final[-1].get("sampler_path") if final else None,
            "final_state_path": final[-1].get("state_path") if final else None,
            "batches_recorded": [{k: r[k] for k in ("batch", "status", "rewards", "advantages", "constant_reward_groups",
                                                     "dropped_groups", "training_signal", "sampler_path_before",
                                                     "sampler_path_after")} for r in records]})
        (out / RUN).write_text(json.dumps(settings, indent=1, default=str))
    return records


def describe(records: list[dict]) -> str:
    lines = []
    for r in records:
        lines.append(f"batch {r['batch']}: {r['status']}")
        for g in r["groups"]:
            lines.append(f"  group {g['group']}: rewards {g['rewards']}  mean {g['reward_mean']:.4g}")
            lines.append(f"           advantages {[round(a, 4) for a in g['advantages']]}")
            lines.append(f"           sampling ${g['sampling']['dollars_at_list_price']}; training examples "
                         f"{g['training']['examples']} from {g['group_size']} attempts, {g['training']['tokens']} tokens, "
                         f"${g['training']['dollars_at_list_price']} at list price")
        for note in r["notes"]:
            lines.append(f"  NOTE {note}")
        lines.append(f"  sampler before: {r['sampler_path_before'] or r['sampler_before_note']}")
        lines.append(f"  sampler after:  {r['sampler_path_after']}")
        if r["training_metrics"]:
            shown = {k: v for k, v in r["training_metrics"].items() if k.startswith(("optim/", "tokens/", "cost/"))}
            lines.append(f"  training metrics: {json.dumps(shown, default=str)}")
    return "\n".join(lines)
