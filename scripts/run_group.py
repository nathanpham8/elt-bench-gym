"""A group of model attempts at one task, run in parallel, each graded by execution.

    python scripts/run_group.py --task human_resources --mode transform_only --group-size 8 --out <folder outside git>

Samples with Tinker: costs money. Uses the same environment builder the training loop will use
(elt_rlvr.env.EltEnvGroupBuilder) and tinker-cookbook's sampler and rollout loop. Every attempt gets its own warehouse
area, container and network guard. Saves one report per attempt (in <out>/<attempt id>/) and <out>/group_summary.json.
Known secret values are replaced by value in everything that is kept.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from run_rollout import PRICE, Counting, load_env_file  # noqa: E402
from tinker_cookbook import tokenizer_utils  # noqa: E402
from tinker_cookbook.completers import TinkerTokenCompleter  # noqa: E402
from tinker_cookbook.rl.rollouts import do_single_rollout  # noqa: E402

from elt_rlvr import redact  # noqa: E402
from elt_rlvr.env import MODEL, EltEnvGroupBuilder, InvalidAttempt, Limits  # noqa: E402
from elt_rlvr.backends import ISOLATION_KINDS, KINDS, HostBackendRefused, refuse_host_for_model  # noqa: E402
from elt_rlvr.settings import DEFAULT_ISOLATION, ISOLATION  # noqa: E402


async def one(index: int, env, sampler, limits: Limits, tokenizer) -> dict:
    """One attempt. A failure of ours in one attempt must not take the others down."""
    policy = Counting(TinkerTokenCompleter(sampler, max_tokens=limits.max_generation_tokens, temperature=1.0,
                                           context_window=limits.context_window))
    attempt, started, error = env.message_env.attempt, time.time(), None
    try:
        await do_single_rollout(policy, env)
    except InvalidAttempt as e:
        error = f"invalid: {e}"
    except Exception as e:  # noqa: BLE001: an API failure, a crash of ours
        error = f"{type(e).__name__}: {e}"
        await asyncio.to_thread(attempt.abort, f"aborted: {type(e).__name__}")
    usage = policy.usage()
    turn, history = -1, env.message_env.history[len(env.message_env.initial_messages):]
    for message in history:  # tokens of tool output that followed each reply
        if message["role"] == "assistant":
            turn += 1
        elif 0 <= turn < len(usage["per_turn"]):
            tokens = len(tokenizer.encode(str(message["content"]), add_special_tokens=False))
            usage["per_turn"][turn]["tool_output"] = usage["per_turn"][turn].get("tool_output", 0) + tokens
    report = attempt.report or {}
    if attempt.area is not None:
        (attempt.area.run_dir / "usage.json").write_text(json.dumps(usage, indent=1))
    return {"index": index, "attempt_id": report.get("attempt_id"), "status": report.get("status"), "error": error,
            "isolation": report.get("isolation"),
            "reward": report.get("reward"), "transform": report.get("transform"), "gated": report.get("gated"),
            "tables": {m: {"status": t.get("status"), "match": t.get("match"), "rows_got": t.get("rows_got"),
                           "rows_expected": t.get("rows_expected"), "unmatched": t.get("unmatched"),
                           "missed": t.get("missed"), "creditable_matched": t.get("creditable_matched"),
                           "creditable": t.get("creditable")} for m, t in (report.get("tables") or {}).items()},
            "turns": report.get("turns"), "submitted": report.get("submitted"), "stop_reason": report.get("stop_reason"),
            "built": report.get("built"), "reply_errors": report.get("reply_errors"),
            "peak_context": (report.get("tokens") or {}).get("peak_prompt"), "rebuild": report.get("rebuild"),
            "audit": report.get("audit"), "seconds": report.get("seconds"), "flags": report.get("flags"),
            "wall_seconds": round(time.time() - started, 1),
            "usage": {k: v for k, v in usage.items() if k != "per_turn"}}


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="human_resources")
    ap.add_argument("--mode", default="transform_only", choices=["transform_only"])  # full mode runs one at a time
    ap.add_argument("--kind", default="snowflake", choices=list(KINDS))
    ap.add_argument("--group-size", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=Limits().max_turns)
    ap.add_argument("--wall-clock-minutes", type=float, default=Limits().wall_clock_seconds / 60)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--isolation", default=DEFAULT_ISOLATION, choices=ISOLATION,
                    help="Snowflake only. shared: ELT-Bench's stock logins, attempts not isolated from each other. "
                         "per_attempt: a role and a token per attempt (docs/isolation.md)")
    ap.add_argument("--agent-password-key", default=None,
                    help="shared only: name of a value in the environment or .env to use in place of the password in "
                         "the task's config.yaml (for accounts that refuse password logins)")
    ap.add_argument("--no-progress-check", action="store_true",
                    help="do not compare the target tables with the answer key after every turn. That check only "
                         "records the first turn at which each table was correct and is never scored; on Snowflake "
                         "it costs seconds per turn. Reports then say the record was not taken")
    ap.add_argument("--model-path", default=None,
                    help="sample from saved sampler weights (a tinker:// path, for example a run's "
                         "final_sampler_path) in place of the base model. Nothing is trained")
    args = ap.parse_args()
    try:  # before anything is started or sampled, and for --dry-run too
        refuse_host_for_model(args.kind)
    except HostBackendRefused as e:
        ap.error(str(e))

    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=4 * args.group_size))
    limits = Limits(max_turns=args.max_turns, wall_clock_seconds=args.wall_clock_minutes * 60)
    tokenizer = tokenizer_utils.get_tokenizer(MODEL)
    builder = EltEnvGroupBuilder(args.task, args.group_size, kind=args.kind, mode=args.mode, limits=limits,
                                 runs=str(args.out), isolation=args.isolation,
                                 agent_password_key=args.agent_password_key,
                                 progress_check=not args.no_progress_check)
    import tinker
    load_env_file()
    service = tinker.ServiceClient()
    sampler = (service.create_sampling_client(model_path=args.model_path) if args.model_path
               else service.create_sampling_client(base_model=MODEL))
    started = time.time()
    try:
        envs = await builder.make_envs()
        setup_seconds = time.time() - started
        results = await asyncio.gather(*(one(i, env, sampler, limits, tokenizer) for i, env in enumerate(envs)))
    finally:
        await builder.cleanup()  # frees whatever an unfinished attempt still holds
    wall = time.time() - started

    rewards = [r["reward"] for r in results if r["reward"] is not None]
    usage = [r["usage"] for r in results]
    cost = sum(u["dollars_at_list_price"] for u in usage)
    summary = {
        "task": args.task, "mode": args.mode, "model": MODEL, "group_size": args.group_size, "limits": limits.__dict__,
        "sampled_from": args.model_path or "the base model, no adapter",
        "isolation": args.isolation if args.kind in ISOLATION_KINDS else "not_applicable",
        "wall_clock_seconds": round(wall, 1), "setup_seconds": round(setup_seconds, 1),
        "graded": sum(r["status"] == "graded" for r in results), "invalid_or_failed": sum(r["status"] != "graded" for r in results),
        "rewards": rewards,
        "reward_min_mean_max": [min(rewards), round(statistics.mean(rewards), 4), max(rewards)] if rewards else None,
        "reward_stdev": round(statistics.pstdev(rewards), 4) if len(rewards) > 1 else None,
        "distinct_rewards": sorted(set(round(x, 4) for x in rewards)),
        "ran_out_of_turns": sum(r["stop_reason"] == "max_turns" for r in results),
        "submitted": sum(bool(r["submitted"]) for r in results),
        "stop_reasons": {s: sum(r["stop_reason"] == s for r in results) for s in sorted({str(r["stop_reason"]) for r in results})},
        "total_dollars_at_list_price": round(cost, 4),
        "prompt_tokens": sum(u["prompt_tokens"] for u in usage), "cached_prompt_tokens": sum(u["cached_prompt_tokens"] for u in usage),
        "sampled_tokens": sum(u["sampled_tokens"] for u in usage), "prices_per_million": PRICE,
        "attempts": results,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "group_summary.json").write_text(redact.redact(json.dumps(summary, indent=1, default=str), redact.known()))
    print(json.dumps({k: v for k, v in summary.items() if k != "attempts"}, indent=1, default=str))
    print("idx reward  turns  submitted  ended         first-correct turns                 cost    attempt")
    for r in results:
        firsts = (r.get("built") or {}).get("first_correct_turn")
        print(f"{r['index']:3} {str(r['reward']):6} {str(r['turns']):6} {str(r['submitted']):10} {str(r['stop_reason']):13} "
              f"{json.dumps(firsts):35} ${r['usage']['dollars_at_list_price']:.3f}  {r['attempt_id']} {r['error'] or ''}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
