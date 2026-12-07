"""The attempt loop for a model: tinker-cookbook's tool-using environment, with our attempt around it.

Reused from tinker-cookbook, unchanged:
- AgentToolMessageEnv: the turn loop (run the tool calls of each turn, stop on submit, on a turn with no tool call,
  or at the turn cap) and its tool dispatch;
- EnvFromMessageEnv: turning messages into tokens and back with the model's renderer;
- EnvGroupBuilder: how the training loop asks for a group of environments.

Added here, for two reasons.

1. The cookbook ends some episodes WITHOUT calling the grader (a turn that hit its token cap, a response it could not
   parse, its own context-window check), and returns a flat reward. Our rule is that an attempt is always graded on
   the warehouse state it reached, and its area is always cleaned up. So EltMessageEnv ends the episode itself, before
   the cookbook's limits: when the next prompt would not fit the context window (stop reason context_overflow, the
   -0.1 from settings.overflow_penalty) or the wall clock ran out. EltEnv is the safety net: if the cookbook still
   ends an episode without grading, it grades it then.
2. A reply that cannot be acted on (malformed tool call, broken framing, cut off at the token limit) does not end
   the attempt. The model gets a plain error as the tool result (wording in prompts.REPLY_ERRORS) and the attempt
   goes on; two such replies in a row end it, graded as it stands, with no penalty. Each counts as a turn. The
   model's reply stays in the history exactly as it wrote it.

An attempt our side could not grade (status invalid) raises InvalidAttempt, so nothing ever trains on it.

3. An error inside one attempt stays inside it. An exception while a turn is carried out (a tool, the renderer, our
   own bookkeeping) ends that attempt, graded on the state it reached, with stop reason "error" and a flag in its
   report: the attempt's own reply or files could have caused it, so it is not invalid and it keeps its reward. An
   attempt that could not be started stands in its group as a NotStarted environment, whose rollout raises
   InvalidAttempt at once, so the rest of the group runs. What ends an attempt as invalid is only a failure of ours:
   it could not be started, it could not be graded, or the sampling call failed (elt_rlvr/train.py).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Sequence

import tinker
from tinker_cookbook.renderers import Renderer, get_renderer
from tinker_cookbook.renderers.base import Message, classify_parse_failure
from tinker_cookbook.rl import types
from tinker_cookbook.rl.message_env import EnvFromMessageEnv, MessageStepResult
from tinker_cookbook.tool_use.agent_tool_message_env import AgentToolMessageEnv

from elt_rlvr import prompts
from elt_rlvr.backends import backend
from elt_rlvr.episode import Attempt
from elt_rlvr.settings import DEFAULT, DEFAULT_ISOLATION, RewardSettings
from elt_rlvr.tasks import REPO
from elt_rlvr.tools import EltTools

logger = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3.6-35B-A3B"
RENDERER = "qwen3_5_disable_thinking"  # thinking off


@dataclass(frozen=True)
class Limits:
    max_turns: int = 40  # decision D10 for the first rollouts; 100 for benchmark conditions
    max_generation_tokens: int = 4096  # per turn
    context_window: int = 65_536  # Qwen3.6-35B-A3B
    context_margin: int = 512  # we stop this many tokens before the cookbook's own check would
    wall_clock_seconds: float = 1800
    bad_replies_in_a_row: int = 2  # this many replies in a row that could not be acted on end the attempt


class InvalidAttempt(Exception):
    """The attempt could not be graded for a reason it cannot have caused. Carries the report."""

    def __init__(self, report: dict):
        super().__init__(report.get("invalid_reason", "invalid attempt"))
        self.report = report


async def _never(_history: list[Message]) -> tuple[float, dict[str, float]]:
    raise AssertionError("EltMessageEnv grades through Attempt.finish, not reward_fn")


def _json(o):
    return o.model_dump() if hasattr(o, "model_dump") else str(o)


@dataclass
class EltMessageEnv(AgentToolMessageEnv):
    attempt: Attempt | None = None
    elt_tools: EltTools | None = None
    count_tokens: Callable[[list[Message]], int] | None = None  # length of the next prompt
    limits: Limits = Limits()
    stop_reason: str | None = field(default=None, init=False)
    result: tuple[float, dict[str, float]] | None = field(default=None, init=False)
    peak_tokens: int = field(default=0, init=False)
    error: str | None = field(default=None, init=False)  # the exception that ended a turn, if one did
    reply_errors: dict[str, int] = field(default_factory=lambda: {k: 0 for k in prompts.REPLY_ERRORS}, init=False)
    _bad_in_a_row: int = field(default=0, init=False)
    _t0: float = field(default_factory=time.time, init=False)

    async def _grade(self) -> tuple[float, dict[str, float]]:
        """Every way an episode ends comes through here exactly once: stop, seal, grade, save, drop."""
        if self.result is not None:
            return self.result
        if self.stop_reason is None:
            last = next((m for m in reversed(self.history) if m["role"] == "assistant"), {})
            self.stop_reason = ("submit" if self.elt_tools.submitted else
                                "no_tool_call" if not last.get("tool_calls") else "max_turns")
        run_dir = self.attempt.area.run_dir
        run_dir.mkdir(parents=True, exist_ok=True)
        # kept beside the report, under runs/ (gitignored): transcripts on official tasks are never published
        (run_dir / "transcript.json").write_text(json.dumps(self.history, default=_json, indent=1))
        outcome = {"stop_reason": self.stop_reason, "commands": list(self.elt_tools.commands),
                   "turns": self._turn_count, "tokens": {"peak_prompt": self.peak_tokens},
                   "reply_errors": dict(self.reply_errors), "submitted": self.elt_tools.submitted}
        if self.error:
            outcome["error"] = self.error
        report = await asyncio.to_thread(self.attempt.finish, outcome)  # never raises: graded or invalid
        if report["status"] != "graded":
            raise InvalidAttempt(report)
        metrics = {"elt/reward": report["reward"], "elt/transform": report["transform"] or 0.0,
                   "elt/gated": float(report["gated"]), "elt/turns": float(self._turn_count),
                   f"elt/stop/{self.stop_reason}": 1.0}
        self.result = (report["reward"], metrics)
        return self.result

    async def _end(self, reason: str, step: MessageStepResult) -> MessageStepResult:
        self.stop_reason = self.stop_reason or reason
        reward, metrics = await self._grade()
        return MessageStepResult(reward=reward, episode_done=True, next_messages=self.history,
                                 metrics={**step.metrics, **metrics}, logs=step.logs)

    def _error_result(self, text: str) -> None:
        self.history.append({"role": "tool", "content": text, "tool_call_id": "", "name": ""})

    async def bad_reply(self, message: Message, kind: str, text: str) -> MessageStepResult:
        """A reply that could not be acted on: keep it, answer with a plain error, go on. It counts as a turn."""
        self._turn_count += 1
        self.history.append(message)
        self._error_result(text)
        self.reply_errors[kind] += 1
        self._bad_in_a_row += 1
        step = MessageStepResult(reward=0.0, episode_done=False, next_messages=self.history,
                                 metrics={"parse_error": 1.0}, logs={"reply_error": text})
        if self._bad_in_a_row >= self.limits.bad_replies_in_a_row:
            return await self._end("unparseable_replies", step)
        if self._turn_count >= self.max_turns:
            return await self._end("max_turns", step)
        return await self._after_turn(step)

    async def step(self, message: Message) -> MessageStepResult:
        unparsed = list(message.get("unparsed_tool_calls") or [])
        if unparsed and not message.get("tool_calls"):
            reason = "; ".join(tc.error for tc in unparsed)
            return await self.bad_reply(message, "malformed_tool_call",
                                        prompts.REPLY_ERRORS["malformed_tool_call"].format(reason=reason))
        self._bad_in_a_row = 0
        step = await super().step(message)  # the cookbook's turn: tool calls, submit, turn cap
        for tc in unparsed:  # valid calls ran; say plainly which did not
            self._error_result(prompts.REPLY_ERRORS["malformed_beside_valid"].format(reason=tc.error))
            self.reply_errors["malformed_beside_valid"] += 1
        if self.result is None:  # still running: note which target tables are correct after this turn
            await asyncio.to_thread(self.attempt.progress, self._turn_count)
        if step.episode_done:
            # ended there. If it somehow skipped the grader, grade now.
            return step if self.result is not None else await self._end("parse_error", step)
        return await self._after_turn(step)

    async def _after_turn(self, step: MessageStepResult) -> MessageStepResult:
        """Our own limits, checked before the cookbook's."""
        if time.time() - self._t0 > self.limits.wall_clock_seconds:
            return await self._end("wall_clock", step)
        if self.count_tokens is not None:
            tokens = await asyncio.to_thread(self.count_tokens, self.history)
            self.peak_tokens = max(self.peak_tokens, tokens)
            room = self.limits.context_window - self.limits.context_margin
            if tokens + self.limits.max_generation_tokens > room:
                return await self._end("context_overflow", step)
        return step


class EltEnv(EnvFromMessageEnv):
    """EnvFromMessageEnv, plus: an episode it ends on its own is still graded; an exception in a turn ends the
    attempt graded instead of leaving the rollout; and a count of what was sampled, which is the only record of an
    attempt's tokens when its rollout fails (the loop then has no trajectory for it)."""

    message_env: EltMessageEnv

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.usage = {"turns": 0, "prompt_tokens": 0, "sampled_tokens": 0}
        self._prompt_tokens = 0  # length of the prompt the next reply answers

    @property
    def attempt(self) -> Attempt:
        return self.message_env.attempt

    async def initial_observation(self):
        out = await super().initial_observation()
        if isinstance(out, types.InitialObservationOverflow):  # the first prompt alone does not fit
            self.message_env.stop_reason = "context_overflow"
            reward, metrics = await self.message_env._grade()
            return types.InitialObservationOverflow(reward=reward, metrics={**out.metrics, **metrics}, logs=out.logs)
        self._prompt_tokens = out[0].length
        return out

    def _raw_reply(self, action: types.Action) -> Message:
        """The reply exactly as the model wrote it, without its end token."""
        tokens = list(action)
        while tokens and tokens[-1] in self._base_stop_condition:
            tokens.pop()
        return {"role": "assistant", "content": self.renderer.tokenizer.decode(tokens)}

    async def step(self, action: types.Action, *, extra: types.ActionExtra | None = None) -> types.StepResult:
        self.usage["turns"] += 1
        self.usage["prompt_tokens"] += self._prompt_tokens
        self.usage["sampled_tokens"] += len(action)
        try:
            result = await self._turn(action, extra)
        except (InvalidAttempt, asyncio.CancelledError):
            raise
        except Exception as e:  # noqa: BLE001: whatever a turn raised, the attempt is graded as it stands
            result = await self._ended_by_error(e)
        self._prompt_tokens = result.next_observation.length
        return result

    async def _ended_by_error(self, error: Exception) -> types.StepResult:
        env = self.message_env
        # the traceback goes into the message, not exc_info: only the message is redacted (train.redact_logging)
        logger.error("attempt %s: a turn raised; the attempt ends here and is graded on the state it reached\n%s",
                     env.attempt.area.attempt_id if env.attempt.area else None,
                     "".join(traceback.format_exception(error)))
        if env.result is None:  # not graded yet (if it was, the error came after the grade and changes nothing)
            env.error = f"{type(error).__name__}: {str(error)[:300]}"
            env.stop_reason = "error"
            try:
                await env._grade()  # raises InvalidAttempt if our side cannot grade it
            except InvalidAttempt:
                raise
            except Exception as again:  # noqa: BLE001: it cannot even be ended: ours, so it is invalid
                await asyncio.to_thread(env.attempt.abort, f"ending the attempt: {type(again).__name__}: {again}")
                raise InvalidAttempt(env.attempt.report) from again
        reward, metrics = env.result
        return types.StepResult(reward=reward, episode_done=True, next_observation=tinker.ModelInput.empty(),
                                next_stop_condition=self._base_stop_condition, metrics=metrics, logs={})

    async def _turn(self, action: types.Action, extra: types.ActionExtra | None) -> types.StepResult:
        env = self.message_env
        message, termination = self.renderer.parse_response(action)
        kind = text = None
        if (extra or {}).get("stop_reason", "stop") == "length":
            kind, text = "truncated", prompts.REPLY_ERRORS["truncated"].format(limit=env.limits.max_generation_tokens)
        elif not termination.is_clean:
            reason = classify_parse_failure(message, termination)[1]
            kind, text = "unparseable", prompts.REPLY_ERRORS["unparseable"].format(reason=reason)
        elif message.get("unparsed_tool_calls") and not message.get("tool_calls"):
            reason = "; ".join(tc.error for tc in message["unparsed_tool_calls"])
            kind, text = "malformed_tool_call", prompts.REPLY_ERRORS["malformed_tool_call"].format(reason=reason)
        if kind is not None:
            step = await env.bad_reply(self._raw_reply(action), kind, text)
            observation = await self._render_in_thread(step.next_messages)
            return types.StepResult(reward=step.reward, episode_done=step.episode_done, next_observation=observation,
                                    next_stop_condition=self._base_stop_condition, metrics=step.metrics, logs=step.logs)
        result = await super().step(action, extra=extra)
        if result.episode_done and env.result is None:
            m = result.metrics
            env.stop_reason = ("context_overflow" if m.get("context_overflow") else
                               "length" if m.get("max_tokens_reached") else "parse_error")
            reward, metrics = await env._grade()
            result = dataclasses.replace(result, reward=reward, metrics={**m, **metrics})
        return result


def build_env(attempt: Attempt, renderer: Renderer, limits: Limits = Limits()) -> EltEnv:
    """The environment for one started attempt: its tools, ELT-Bench's prompts, and the limits."""
    sandbox, area, dest = attempt.sandbox, attempt.area, attempt.dest
    tools = EltTools(sandbox.session(area))
    guarded = getattr(sandbox, "enforces_network", False)  # the container sandbox: its network guard is on
    system = prompts.system_prompt(
        attempt.mode, dest, container=sandbox.name(area) if hasattr(sandbox, "name") else f"local-{area.attempt_id}",
        image=getattr(sandbox, "image", "none"), network="elt-docker_elt_network" if guarded else None)
    prefix = renderer.create_conversation_prefix_with_tools(tools=[t.to_spec() for t in tools.tools], system_prompt=system)
    initial = prefix + [{"role": "user", "content": prompts.user_prompt(attempt.mode, dest, attempt.task.name)}]
    message_env = EltMessageEnv(
        tools=tools.tools, initial_messages=initial, max_turns=limits.max_turns, reward_fn=_never,
        tool_execution="sequential",  # the tools of one turn act on one container, in the order the model gave
        attempt=attempt, elt_tools=tools, limits=limits,
        count_tokens=lambda messages: renderer.build_generation_prompt(messages).length)
    return EltEnv(renderer=renderer, message_env=message_env, failed_parse_reward=0.0, terminate_on_parse_error=True,
                  max_trajectory_tokens=limits.context_window, max_generation_tokens=limits.max_generation_tokens,
                  context_overflow_reward=0.0, terminate_on_length=True)


class NotStarted(types.Env):
    """Stands in a group for an attempt that could not be started (a failure of ours, after one retry). Its rollout
    raises InvalidAttempt before anything is sampled, so the other attempts of the group run without it."""

    def __init__(self, attempt: Attempt):
        self.attempt = attempt
        self.message_env = SimpleNamespace(attempt=attempt, history=[], initial_messages=[])
        self.usage = {"turns": 0, "prompt_tokens": 0, "sampled_tokens": 0}

    async def initial_observation(self):
        raise InvalidAttempt(self.attempt.report)

    async def step(self, action, *, extra=None):
        raise InvalidAttempt(self.attempt.report)


_FULL_TURN: dict = {}  # event loop -> the one lock every full-mode attempt of the process takes its turn on


def full_mode_turn() -> asyncio.Lock:
    """One lock for the running event loop, shared by every group: with several groups in a batch the attempts of
    different groups must not overlap either."""
    loop = asyncio.get_running_loop()
    if loop not in _FULL_TURN:
        _FULL_TURN.clear()  # an earlier loop is over
        _FULL_TURN[loop] = asyncio.Lock()
    return _FULL_TURN[loop]


class OneAtATime(types.Env):
    """A full-mode attempt in a group of more than one. Full mode tells an attempt's Airbyte resources apart by "new
    since the snapshot", so two full-mode attempts must never be under way together. This environment starts its
    attempt only when its turn comes (one lock for the whole process), and gives the turn on when the attempt has ended:
    its last step, a failure, or `release`. Nothing else differs from the environment build_env makes."""

    def __init__(self, attempt: Attempt, renderer: Renderer, limits: Limits, turn: asyncio.Lock):
        self.attempt, self.renderer, self._limits, self._turn = attempt, renderer, limits, turn
        self._inner: EltEnv | None = None
        self._holds = False
        self._waiting = SimpleNamespace(attempt=attempt, history=[], initial_messages=[])

    @property
    def message_env(self):
        return self._inner.message_env if self._inner is not None else self._waiting

    @property
    def usage(self) -> dict:
        return self._inner.usage if self._inner is not None else {"turns": 0, "prompt_tokens": 0, "sampled_tokens": 0}

    def release(self) -> None:
        """Give the turn on. Safe to repeat. Whoever ends this attempt from outside (a failed rollout) calls it
        after freeing what the attempt holds."""
        if self._holds:
            self._holds = False
            self._turn.release()

    def _end(self, error: BaseException) -> None:
        self.attempt.abort(f"rollout: {type(error).__name__}: {error}")  # does nothing if it already has a report
        self.release()

    async def initial_observation(self):
        await self._turn.acquire()
        self._holds = True
        try:
            if not await asyncio.to_thread(self.attempt.start):
                raise InvalidAttempt(self.attempt.report)
            self._inner = build_env(self.attempt, self.renderer, self._limits)
            return await self._inner.initial_observation()
        except BaseException as e:
            self._end(e)
            raise

    async def step(self, action, *, extra=None):
        try:
            result = await self._inner.step(action, extra=extra)
        except BaseException as e:
            self._end(e)
            raise
        if result.episode_done:  # graded and freed inside the step
            self.release()
        return result


class EltEnvGroupBuilder(types.EnvGroupBuilder):
    """A group of attempts at one task, for the training loop. Holds only settings, so it can be pickled; the
    warehouse areas and containers are made in make_envs and always freed in cleanup."""

    def __init__(self, task_name: str, group_size: int, *, kind: str = "snowflake", mode: str = "transform_only",
                 model_name: str = MODEL, renderer_name: str = RENDERER, limits: Limits = Limits(),
                 runs: str = str(REPO / "runs"), rebuild: bool = True, isolation: str = DEFAULT_ISOLATION,
                 agent_password_key: str | None = None, settings: RewardSettings = DEFAULT,
                 progress_check: bool = True):
        self.task_name, self.group_size, self.kind, self.mode = task_name, group_size, kind, mode
        self.progress_check = progress_check  # the per-turn record of correct tables (episode.Attempt); never scored
        self.model_name, self.renderer_name, self.limits = model_name, renderer_name, limits
        self.runs, self.rebuild, self.settings = runs, rebuild, settings  # settings: what the reward is computed with
        self.isolation, self.agent_password_key = isolation, agent_password_key  # Snowflake only (settings.ISOLATION)
        self._attempts: list[Attempt] = []  # the group made last
        self._made: list[Attempt] = []  # every attempt this builder started (a retry strategy calls make_envs again)
        self._envs: list[OneAtATime] = []  # full mode, a group of more than one: the environments that take turns

    def __getstate__(self):
        return {**self.__dict__, "_attempts": [], "_made": [], "_envs": []}

    async def make_envs(self) -> Sequence[types.Env]:
        from tinker_cookbook import tokenizer_utils
        renderer = get_renderer(self.renderer_name, tokenizer_utils.get_tokenizer(self.model_name))
        task, dest, sandbox = backend(self.kind, self.task_name, self.mode, Path(self.runs),
                                      isolation=self.isolation, agent_password_key=self.agent_password_key)
        log = Path(self.runs) / "run_log.jsonl"
        self._attempts = [Attempt(task, dest, sandbox, mode=self.mode, settings=self.settings, rebuild=self.rebuild,
                                  log=log, progress_check=self.progress_check)
                          for _ in range(self.group_size)]
        self._made.extend(self._attempts)
        if self.mode == "full" and self.group_size > 1:
            # full-mode attempts run one at a time: each starts when the one before it has been graded and freed
            turn = full_mode_turn()
            self._envs = [OneAtATime(a, renderer, self.limits, turn) for a in self._attempts]
            return self._envs
        started = await asyncio.gather(*(asyncio.to_thread(a.start) for a in self._attempts))
        # an attempt that could not be started is invalid on its own; the group keeps its size and its order
        return [build_env(a, renderer, self.limits) if ok else NotStarted(a) for a, ok in zip(self._attempts, started)]

    async def cleanup(self) -> None:
        """Free whatever an unfinished attempt still holds (a crash, a dropped rollout). Safe to repeat."""
        await asyncio.gather(*(asyncio.to_thread(a.abort) for a in self._made))
        for env in self._envs:
            env.release()

    def logging_tags(self) -> list[str]:
        return ["elt", self.task_name, self.mode]
