"""RL training on one ELT-Bench task with tinker-cookbook's training loop (requirement 3).

    python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40 --dry-run   # no Tinker call, no cost
    python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40 --stand-in  # the whole loop with
                                                              # written replies in place of Tinker: no Tinker call, no cost
    python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40             # costs money

Each batch: one group of 8 attempts at the task with the current weights, each graded by execution; rewards centered
within the group; one optimizer step on Tinker; new weights for the next batch. The loop is tinker-cookbook's
rl.train.main, unchanged (elt_rlvr/train.py says what is ours).

Decided settings (elt_rlvr.train.Run): human_resources, transform-only, isolation shared (the less isolated mode;
--isolation per_attempt is the stricter one), Qwen/Qwen3.6-35B-A3B with thinking off, group size 8, one group per
batch, loss importance_sampling, LoRA rank 32, learning rate 1e-5, the cookbook's Adam. The turn cap and the number
of batches are arguments.

An attempt that fails for a reason of ours (it cannot be started or graded, or its sampling call fails) is invalid:
marked with the reason and left out of training. A batch trains with at least 4 valid attempts of 8, else it is
skipped; three skipped batches in a row stop the run. --max-run-dollars caps the whole run. Both stops are clean
(exit code 3) and the run can be continued with --resume.

The run folder gets: run.json (settings and outcome), batch_NNNNNN/batch.json (rewards, advantages, constant-reward
and dropped groups, training metrics, sampler path before and after, every attempt's report), each attempt's own
folder beside it, and cookbook/ (the loop's metrics, checkpoints list, log and rollout exports). Known secret values
are replaced by value in all of it.

Needs requirements-tinker.txt, TINKER_API_KEY in the environment or in .env, and what the backend needs
(docs/isolation.md; for --kind local_container only Docker).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from elt_rlvr import train  # noqa: E402
from elt_rlvr.backends import ISOLATION_KINDS, KINDS, HostBackendRefused, refuse_host_for_model  # noqa: E402
from elt_rlvr.settings import ISOLATION  # noqa: E402


def load_env_file() -> None:
    path = REPO / ".env"
    for line in path.read_text().splitlines() if path.is_file() else []:
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v.strip().strip('"').strip("'"))


def main() -> int:
    d = train.Run(out="")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="run folder, outside git (it keeps transcripts)")
    ap.add_argument("--batches", type=int, default=d.batches, help="training steps; each samples its own group(s)")
    ap.add_argument("--max-turns", type=int, default=d.max_turns, help="turn cap per attempt")
    ap.add_argument("--wall-clock-minutes", type=float, default=d.wall_clock_minutes, help="time cap per attempt")
    ap.add_argument("--task", default=d.task)
    ap.add_argument("--kind", default=d.kind, choices=list(KINDS))
    ap.add_argument("--mode", default=d.mode, choices=["transform_only", "full"],
                    help="full: the attempt also loads the sources through Airbyte (Snowflake only). The attempts of a "
                         "full-mode group run one after another, because they share Airbyte")
    ap.add_argument("--isolation", default=d.isolation, choices=ISOLATION,
                    help="Snowflake only. shared (default): ELT-Bench's stock logins; attempts in a group can reach "
                         "each other. per_attempt: a role and a token per attempt (docs/isolation.md)")
    ap.add_argument("--agent-password-key", default=None, help="shared only: see docs/isolation.md")
    ap.add_argument("--group-size", type=int, default=d.group_size)
    ap.add_argument("--groups-per-batch", type=int, default=d.groups_per_batch)
    ap.add_argument("--learning-rate", type=float, default=d.learning_rate)
    ap.add_argument("--remove-constant-reward-groups", action="store_true",
                    help="the cookbook's option; with one group per batch it changes nothing (it keeps one group)")
    ap.add_argument("--max-training-dollars", type=float, default=d.max_training_dollars,
                    help="stop before the training step if one group's training examples would cost more than this "
                         "at list price (0: no limit)")
    ap.add_argument("--max-group-dollars", type=float, default=0,
                    help="stop before the training step if sampling one group plus training on it would cost more "
                         "than this at list price (0: no limit)")
    ap.add_argument("--max-run-dollars", type=float, default=d.max_run_dollars,
                    help="stop cleanly before a batch if the whole run (sampling plus training, at list price, resumed "
                         "parts included) has reached this, or one more batch like its most expensive would pass it "
                         "(0: no limit)")
    ap.add_argument("--min-valid-attempts", type=int, default=None,
                    help="a group is trained on with at least this many valid attempts, else its batch is skipped "
                         "(default: half the group, rounded up)")
    ap.add_argument("--save-every", type=int, default=d.save_every,
                    help="a kept checkpoint (state and sampler weights) after every this many trained batches. Above "
                         "1, the state alone is also saved after every other trained batch, replacing the one "
                         "before, so --resume always starts from the last trained batch")
    ap.add_argument("--cell-credit", action="store_true",
                    help="train on the cell rule for partial credit instead of the column rule (every report holds "
                         "the reward under both)")
    ap.add_argument("--no-progress-check", action="store_true",
                    help="do not compare the target tables with the answer key after every turn. That check only "
                         "records the first turn at which each table was correct and is never scored; on Snowflake "
                         "it costs seconds per turn. Reports then say the record was not taken")
    ap.add_argument("--skip-constant-groups", action="store_true",
                    help="leave a group whose valid attempts all got the same reward out of training: no training "
                         "pass and no training cost for it (its advantages are all 0)")
    ap.add_argument("--stop-after-solved-batches", type=int, default=0,
                    help="stop cleanly after this many batches in a row in which every valid attempt got reward 1 "
                         "(0: never)")
    ap.add_argument("--stand-in", action="store_true",
                    help="run the whole loop with Tinker replaced by written replies and a training client that "
                         "changes nothing (elt_rlvr/stand_in.py): no Tinker call, no cost. Local task only")
    ap.add_argument("--print-rollouts", action="store_true", help="let the loop log the full text of sampled attempts")
    ap.add_argument("--resume", action="store_true", help="continue a run that already has checkpoints in --out")
    ap.add_argument("--dry-run", action="store_true", help="build the settings and print them; no Tinker call")
    args = ap.parse_args()
    try:  # before anything is started or sampled, and for --dry-run too
        refuse_host_for_model(args.kind)
    except HostBackendRefused as e:
        ap.error(str(e))

    run = train.Run(
        out=str(args.out.expanduser().resolve()), task=args.task, kind=args.kind, mode=args.mode,
        isolation=args.isolation,
        agent_password_key=args.agent_password_key, group_size=args.group_size, groups_per_batch=args.groups_per_batch,
        batches=args.batches, max_turns=args.max_turns, wall_clock_minutes=args.wall_clock_minutes,
        learning_rate=args.learning_rate, remove_constant_reward_groups=args.remove_constant_reward_groups,
        max_training_dollars=args.max_training_dollars or None, max_group_dollars=args.max_group_dollars or None,
        max_run_dollars=args.max_run_dollars or None, min_valid_attempts=args.min_valid_attempts,
        save_every=args.save_every, cell_credit=args.cell_credit, skip_constant_groups=args.skip_constant_groups,
        progress_check=not args.no_progress_check,
        stop_after_solved_batches=args.stop_after_solved_batches or None, print_rollouts=args.print_rollouts)
    if args.stand_in and args.task != "wall_fasteners":
        ap.error("--stand-in has written replies for wall_fasteners only")
    train.check_out(Path(run.out), args.resume)
    config = train.config(run)
    if args.dry_run:
        dataset, _ = asyncio.run(config.dataset_builder())
        shown = {**asdict(run), "isolation": run.isolation if run.kind in ISOLATION_KINDS else "not_applicable"}
        print(json.dumps({**shown, "model": config.model_name, "renderer": config.renderer_name,
                          "loss_fn": config.loss_fn, "lora_rank": config.lora_rank, "learning_rate": config.learning_rate,
                          "max_tokens_per_turn": config.max_tokens, "temperature": config.temperature,
                          "rollout_strategy": type(config.effective_rollout_strategy()).__name__,
                          "save_every": config.save_every, "rolling_save_every": config.rolling_save_every,
                          "reward_settings": run.reward_settings().as_dict(),
                          "batches_in_dataset": len(dataset), "attempts_in_all": len(dataset) * run.group_size * run.groups_per_batch,
                          "cookbook_log_path": config.log_path}, indent=1))
        print("dry run: nothing sampled, nothing trained, nothing written")
        return 0
    stopped = None
    try:
        if args.stand_in:
            from elt_rlvr import stand_in
            print("STAND-IN: written replies in place of Tinker. Nothing is sampled from a model, no weight changes, "
                  "nothing is spent. Dollar figures below are what the same tokens would cost at list price.")
            with stand_in.installed() as state:
                records = asyncio.run(train.train(run, resume=args.resume))
            print(f"STAND-IN: optimizer steps {len(state.training.adam)}; training client "
                  f"{'loaded from ' + state.resumed_from[-1] if state.resumed_from else 'new (' + str(state.asked) + ')'}; "
                  f"sampling calls by batch "
                  f"{ {b: state.sampler.batches.count(b) for b in sorted(set(state.sampler.batches))} }; "
                  f"this sampler stands for {state.sampler.weights or 'a new adapter'}")
        else:
            load_env_file()
            records = asyncio.run(train.train(run, resume=args.resume))
    finally:
        if (Path(run.out) / train.RUN).is_file():
            print(train.describe(train.finish(run.out)))
            summary = json.loads((Path(run.out) / train.RUN).read_text())
            stopped = summary.get("stopped")
            print(f"spent at list price: ${summary.get('spent', {}).get('dollars_at_list_price')}; batches skipped: "
                  f"{summary.get('batches_skipped')}; invalid attempts: {summary.get('invalid_attempts')}")
            if stopped:
                print(f"RUN STOPPED {stopped}\nweights last saved: {summary.get('last_saved_state_path')}\n"
                      f"to go on: the same command with --resume")
            print(f"run folder: {run.out}")
    if stopped:
        return 3
    done = ("trained", train.NOT_TRAINED)  # a constant group left out on purpose is not a failure
    return 0 if len(records) == run.batches and all(r["status"] in done for r in records) else 2


if __name__ == "__main__":
    sys.exit(main())
