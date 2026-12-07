"""One model attempt on one task, graded by execution (requirement 2).

    python scripts/run_rollout.py --task human_resources --mode transform_only            # samples with Tinker: costs money
    python scripts/run_rollout.py --task human_resources --mode transform_only --dry-run  # no sampling, no cost

--dry-run starts a real attempt (warehouse area, container, network guard), prints the exact prompt the model would
get and its length in tokens, then frees everything without sampling.

Needs requirements-tinker.txt, TINKER_API_KEY in the environment or in .env (not for --dry-run), and for the snowflake backend the
Snowflake login, the task image and ELT-Bench with inputs and ground truth (ELT_BENCH_DIR).
Reuses tinker-cookbook's TinkerTokenCompleter and do_single_rollout for the sampling loop.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tinker_cookbook import tokenizer_utils  # noqa: E402
from tinker_cookbook.completers import TinkerTokenCompleter, TokenCompleter  # noqa: E402
from tinker_cookbook.renderers import get_renderer  # noqa: E402
from tinker_cookbook.rl.rollouts import do_single_rollout  # noqa: E402

from elt_rlvr.env import MODEL, RENDERER, InvalidAttempt, Limits, backend, build_env  # noqa: E402
from elt_rlvr.episode import Attempt  # noqa: E402
from elt_rlvr.backends import KINDS, HostBackendRefused, refuse_host_for_model  # noqa: E402
from elt_rlvr.settings import DEFAULT_ISOLATION, ISOLATION, PRICE  # noqa: E402
from elt_rlvr.summary import summary  # noqa: E402


class Counting(TokenCompleter):
    """Wraps the sampler to add up what each turn was billed for."""

    def __init__(self, inner: TokenCompleter):
        self.inner, self.turns = inner, []

    async def __call__(self, model_input, stop, *, max_tokens=None):
        out = await self.inner(model_input, stop, max_tokens=max_tokens)
        self.turns.append({"prompt": model_input.length, "cached": out.prompt_cache_hit_tokens, "sampled": len(out.tokens)})
        return out

    def usage(self) -> dict:
        prompt, cached = sum(t["prompt"] for t in self.turns), sum(t["cached"] for t in self.turns)
        sampled = sum(t["sampled"] for t in self.turns)
        cost = ((prompt - cached) * PRICE["prompt"] + cached * PRICE["cached_prompt"] + sampled * PRICE["sampled"]) / 1e6
        return {"turns": len(self.turns), "prompt_tokens": prompt, "cached_prompt_tokens": cached,
                "sampled_tokens": sampled, "dollars_at_list_price": round(cost, 4), "per_turn": self.turns}


def load_env_file() -> None:
    """Values from .env, if there is one; what is already in the environment wins."""
    path = REPO / ".env"
    for line in path.read_text().splitlines() if path.is_file() else []:
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v.strip().strip('"').strip("'"))


def closing_lines(report: dict, usage: dict, task: str, keep_loaded: bool = False,
                  run_dir: Path | None = None) -> list[str]:
    """Everything printed after an attempt: the report's main fields, the token counts, the per-turn table and, last,
    the result in plain words (elt_rlvr.summary). Reads the report and the usage; changes neither."""
    lines = [json.dumps({k: report.get(k) for k in (
        "attempt_id", "status", "invalid_reason", "mode", "reward", "load", "transform", "gated", "gate", "stop_reason",
        "submitted", "turns", "built", "reply_errors", "context_overflow", "flags", "seconds")}, indent=1, default=str)]
    if keep_loaded:
        kept = report.get("kept_database")
        lines.append(f"kept database: {kept}\nmake the template from it: python scripts/setup/make_snowflake_template.py "
                     f"{task} --from {kept}" if kept else
                     "kept database: none (the load score was not 1, a gate fired, or it could not be kept)")
    lines.append(json.dumps({k: v for k, v in usage.items() if k != "per_turn"}, indent=1))
    lines.append("turn  context  cached  reply  tool_output")
    for n, t in enumerate(usage.get("per_turn", []), 1):
        lines.append(f"{n:4} {t['prompt']:8} {t['cached']:7} {t['sampled']:6} {t.get('tool_output', 0):12}")
    lines += ["", summary(report)]
    if run_dir is not None:
        lines.append(f"  report     {run_dir / 'report.json'}")
    return lines


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="human_resources")
    ap.add_argument("--mode", default="transform_only", choices=["transform_only", "full"])
    ap.add_argument("--backend", default="snowflake", choices=list(KINDS))
    ap.add_argument("--max-turns", type=int, default=Limits().max_turns)
    ap.add_argument("--wall-clock-minutes", type=float, default=Limits().wall_clock_seconds / 60)
    ap.add_argument("--runs", type=Path, default=REPO / "runs")
    ap.add_argument("--isolation", default=DEFAULT_ISOLATION, choices=ISOLATION,
                    help="Snowflake only. shared: ELT-Bench's stock logins, attempts not isolated from each other. "
                         "per_attempt: a role and a token per attempt (docs/isolation.md)")
    ap.add_argument("--agent-password-key", default=None,
                    help="shared only: name of a value in the environment or .env to use in place of the password in "
                         "the task's config.yaml (for accounts that refuse password logins)")
    ap.add_argument("--keep-loaded-database", action="store_true",
                    help="--mode full only: if the load score is 1 and no gate fired, keep the attempt's database "
                         "as ELT_KEPT_<attempt id> instead of dropping it, to make a transform-only template from "
                         "(scripts/setup/make_snowflake_template.py <task> --from ELT_KEPT_<attempt id>)")
    ap.add_argument("--no-progress-check", action="store_true",
                    help="do not compare the target tables with the answer key after every turn. That check only "
                         "records the first turn at which each table was correct and is never scored; on Snowflake "
                         "it costs seconds per turn. Reports then say the record was not taken")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.keep_loaded_database and (args.mode != "full" or args.backend != "snowflake"):
        ap.error("--keep-loaded-database belongs to --mode full on Snowflake: only there does the attempt load the sources")
    try:  # before anything is started or sampled, and for --dry-run too
        refuse_host_for_model(args.backend)
    except HostBackendRefused as e:
        ap.error(str(e))

    limits = Limits(max_turns=args.max_turns, wall_clock_seconds=args.wall_clock_minutes * 60)
    tokenizer = tokenizer_utils.get_tokenizer(MODEL)
    renderer = get_renderer(RENDERER, tokenizer)
    task, dest, sandbox = backend(args.backend, args.task, args.mode, args.runs, isolation=args.isolation,
                                  agent_password_key=args.agent_password_key)
    attempt = Attempt(task, dest, sandbox, mode=args.mode, log=None if args.dry_run else args.runs / "run_log.jsonl",
                      keep_loaded=args.keep_loaded_database, progress_check=not args.no_progress_check)
    if not attempt.start():
        print("INVALID before the first turn:", attempt.report["invalid_reason"])
        return 2
    try:
        env = build_env(attempt, renderer, limits)
        if args.dry_run:
            messages = env.message_env.initial_messages
            prompt = renderer.build_generation_prompt(messages)
            print(tokenizer.decode(prompt.to_ints()))
            print(f"\n[first prompt: {prompt.length} tokens; limits: {limits}]")
            return 0
        import tinker
        load_env_file()
        sampler = tinker.ServiceClient().create_sampling_client(base_model=MODEL)
        policy = Counting(TinkerTokenCompleter(sampler, max_tokens=limits.max_generation_tokens, temperature=1.0,
                                               context_window=limits.context_window))
        try:
            await do_single_rollout(policy, env)
        except InvalidAttempt as e:
            print("INVALID:", e)
        report = attempt.report or {}
        usage = policy.usage()
        # tokens of tool output that followed each reply, from the transcript
        turn, history = -1, env.message_env.history[len(env.message_env.initial_messages):]
        for message in history:
            if message["role"] == "assistant":
                turn += 1
            elif 0 <= turn < len(usage["per_turn"]):
                tokens = len(tokenizer.encode(str(message["content"]), add_special_tokens=False))
                usage["per_turn"][turn]["tool_output"] = usage["per_turn"][turn].get("tool_output", 0) + tokens
        if attempt.area is not None:
            (attempt.area.run_dir / "usage.json").write_text(json.dumps(usage, indent=1))
        print("\n".join(closing_lines(report, usage, args.task, args.keep_loaded_database,
                                      attempt.area.run_dir if attempt.area is not None else None)))
        return 0 if report.get("status") == "graded" else 2
    finally:
        # frees the area and the container if the attempt did not reach its normal end
        attempt.abort("dry run" if args.dry_run else "aborted before grading")


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
