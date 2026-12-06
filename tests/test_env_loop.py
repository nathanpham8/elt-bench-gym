"""The model attempt loop, driven by a scripted policy instead of a model: no Tinker call, no credentials.
The policy emits text in the Qwen renderer's own tool-call format, so parsing, tools, grading and cleanup all run
exactly as they will for the model. Needs tinker-cookbook (requirements-tinker.txt); skipped without it.

Every way an episode can end must leave a graded report and no area behind.
"""

import asyncio
import json

import pytest

pytest.importorskip("tinker_cookbook")

from tinker_cookbook import tokenizer_utils  # noqa: E402
from tinker_cookbook.completers import TokenCompleter, TokensWithLogprobs  # noqa: E402
from tinker_cookbook.renderers import get_renderer  # noqa: E402
from tinker_cookbook.rl.rollouts import do_single_rollout  # noqa: E402

from elt_rlvr.destinations.base import DestinationDown  # noqa: E402
from elt_rlvr.env import MODEL, RENDERER, EltEnvGroupBuilder, InvalidAttempt, Limits, backend, build_env  # noqa: E402
from elt_rlvr.episode import Attempt  # noqa: E402
from elt_rlvr.stand_in import END, call, oracle_turns, turn  # noqa: E402, F401

@pytest.fixture(scope="module")
def renderer():
    try:
        tok = tokenizer_utils.get_tokenizer(MODEL)
    except Exception as e:  # noqa: BLE001: no network and no cached tokenizer
        pytest.skip(f"tokenizer for {MODEL} not available: {type(e).__name__}")
    return get_renderer(RENDERER, tok), tok


class Scripted(TokenCompleter):
    def __init__(self, tok, turns, stop_reason="stop"):
        self.tok, self.turns, self.stop_reason, self.prompts = tok, list(turns), stop_reason, []

    async def __call__(self, model_input, stop, *, max_tokens=None):
        self.prompts.append(model_input.length)
        item = self.turns.pop(0)  # a reply, or (reply, the sampler's stop reason)
        text, reason = item if isinstance(item, tuple) else (item, self.stop_reason)
        tokens = self.tok.encode(text, add_special_tokens=False)
        return TokensWithLogprobs(tokens=tokens, maybe_logprobs=[0.0] * len(tokens), stop_reason=reason)


def start(tmp_path, limits=Limits(), dest_class=None):
    task, dest, sandbox = backend("local", "wall_fasteners", "transform_only", tmp_path)
    if dest_class is not None:
        dest = dest_class(tmp_path)
        sandbox.dest = dest
    attempt = Attempt(task, dest, sandbox, log=tmp_path / "log.jsonl")
    assert attempt.start()
    return attempt, limits


def run(attempt, renderer, turns, limits=Limits(), stop_reason="stop"):
    r, tok = renderer
    env = build_env(attempt, r, limits)
    policy = Scripted(tok, turns, stop_reason)
    trajectory = asyncio.run(do_single_rollout(policy, env))
    return attempt.report, trajectory, env, policy


def gone(attempt):
    return not (attempt.area.run_dir / "area").exists()


def test_oracle_through_the_loop_scores_one(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    report, trajectory, env, policy = run(attempt, renderer, oracle_turns(attempt))
    assert report["status"] == "graded" and report["reward"] == 1 and report["stop_reason"] == "submit"
    assert report["rebuild"]["same"] and report["turns"] == 4 and gone(attempt)
    assert trajectory.transitions[-1].reward == 1 and sum(t.reward for t in trajectory.transitions) == 1
    transcript = json.loads((attempt.area.run_dir / "transcript.json").read_text())
    assert transcript[0]["role"] == "system" and "bash" in transcript[0]["content"]
    assert report["audit"]["transcript"]["commands"] == 6  # 2 bash commands and 4 files
    assert policy.prompts == sorted(policy.prompts)  # the prompt only grows: earlier turns are never edited
    # recorded, never scored: submit was called, and both tables were first correct after the dbt run in turn 3
    assert report["submitted"] is True and report["turns"] == 4
    assert report["built"]["first_correct_turn"] == {"wall_system_market": 3, "fastener_type_opportunity": 3}
    assert report["built"]["last_table_first_correct_turn"] == 3 and report["built"]["progress_errors"] == 0


def test_no_tool_call_ends_and_is_graded(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    report, *_ = run(attempt, renderer, ["I am done." + END])
    assert (report["status"], report["reward"], report["stop_reason"]) == ("graded", 0, "no_tool_call") and gone(attempt)
    assert report["submitted"] is False and report["built"]["last_table_first_correct_turn"] is None


def test_turn_cap_ends_and_is_graded(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    report, *_ = run(attempt, renderer, [turn("a", call("bash", command="true"))] * 2, Limits(max_turns=2))
    assert (report["status"], report["reward"], report["stop_reason"]) == ("graded", 0, "max_turns") and gone(attempt)


def test_we_end_the_episode_before_the_context_limit_and_still_grade(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    turns = oracle_turns(attempt)[:3] + [turn("more", call("bash", command="seq 1 3000"))] * 5
    r, tok = renderer
    first = build_env(attempt, r).message_env.initial_messages  # only to measure the first prompt
    limits = Limits(context_window=r.build_generation_prompt(first).length + 4096 + 512 + 4000, max_generation_tokens=4096)
    report, trajectory, env, _ = run(attempt, renderer, turns, limits)
    assert report["stop_reason"] == "context_overflow" and report["context_overflow"] is True
    assert report["status"] == "graded" and report["transform"] == 1  # the state it reached was graded
    assert report["reward"] == pytest.approx(0.9) and gone(attempt)  # minus settings.overflow_penalty
    assert "context_overflow" not in trajectory.transitions[-1].metrics  # ours ended it, not the cookbook's check


BAD = {  # reply text, the sampler's stop reason, the exact tool result the model must get back
    "malformed_tool_call": ('broken\n\n<tool_call>\n{"name": "bash", "arguments": {"command": }\n</tool_call>' + END, "stop",
                            "error: the tool call could not be parsed: Invalid JSON: Expecting value: line 1 column 43 "
                            "(char 42). Nothing was executed."),
    "unparseable": ("a response that never ends", "stop",
                    "error: the reply could not be parsed: response did not terminate cleanly (termination=malformed): "
                    "expected the renderer's stop signal or EOS, so the message framing is broken. Nothing was executed."),
    "truncated": ("writing\n\n<tool_call>\n<function=write_file>\n<parameter=path>\nelt/a.sql\n</parameter>\n<parameter=content>\nselect 1",
                  "length", "error: the reply reached the limit of 4096 tokens before the tool call was complete. "
                            "Nothing was executed."),
}


@pytest.mark.parametrize("kind", list(BAD))
def test_one_bad_reply_gets_a_plain_error_and_the_attempt_goes_on(renderer, tmp_path, kind):
    attempt, _ = start(tmp_path)
    text, stop, expected = BAD[kind]
    good = oracle_turns(attempt)
    report, trajectory, env, _ = run(attempt, renderer, good[:2] + [(text, stop)] + good[2:])
    assert report["status"] == "graded" and report["reward"] == 1 and report["stop_reason"] == "submit"
    assert report["reply_errors"] == {**{k: 0 for k in report["reply_errors"]}, kind: 1}
    assert report["turns"] == 5 and gone(attempt)  # the bad reply counted as a turn
    history = env.message_env.history
    i = next(n for n, m in enumerate(history) if m["role"] == "tool" and m["content"] == expected)
    assert history[i - 1] == {"role": "assistant", "content": text.removesuffix(END)}  # kept exactly as written
    assert not (attempt.sandbox.workspace(attempt.area) / "elt/a.sql").exists()  # nothing was executed


def test_two_bad_replies_in_a_row_end_the_attempt_graded_without_penalty(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    report, trajectory, *_ = run(attempt, renderer, oracle_turns(attempt)[:3] + [BAD["truncated"][:2], BAD["unparseable"][:2]])
    assert report["status"] == "graded" and report["stop_reason"] == "unparseable_replies" and gone(attempt)
    assert report["transform"] == 1 and report["reward"] == 1  # the state it reached, no penalty
    assert report["reply_errors"]["truncated"] == 1 and report["reply_errors"]["unparseable"] == 1
    assert trajectory.transitions[-1].reward == 1 and report["turns"] == 5


def test_a_good_reply_between_two_bad_ones_resets_the_count(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    turns = [BAD["unparseable"][:2], turn("a", call("bash", command="true")), BAD["malformed_tool_call"][:2],
             turn("done", call("submit"))]
    report, *_ = run(attempt, renderer, turns)
    assert report["stop_reason"] == "submit" and report["turns"] == 4
    assert report["reply_errors"]["unparseable"] == 1 and report["reply_errors"]["malformed_tool_call"] == 1


def test_bad_replies_count_toward_the_turn_cap(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    report, *_ = run(attempt, renderer, [BAD["malformed_tool_call"][:2]], Limits(max_turns=1))
    assert (report["status"], report["stop_reason"], report["turns"]) == ("graded", "max_turns", 1) and gone(attempt)


def test_valid_calls_run_and_a_malformed_one_beside_them_is_reported(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    mixed = ("both\n\n" + call("bash", command="echo ran > /workspace/elt/ran.txt") + "\n<tool_call>\n"
             '{"name": "bash", "arguments": {"command": }\n</tool_call>' + END)
    report, _, env, _ = run(attempt, renderer, [mixed, turn("done", call("submit"))])
    results = [m["content"] for m in env.message_env.history if m["role"] == "tool"]
    assert results[0] == "exit code: 0\n"
    assert results[1] == ("error: a tool call in the reply could not be parsed: Invalid JSON: Expecting value: line 1 "
                          "column 43 (char 42). It was not executed.")
    assert report["reply_errors"]["malformed_beside_valid"] == 1 and report["reply_errors"]["malformed_tool_call"] == 0
    assert report["turns"] == 2 and report["stop_reason"] == "submit"


def test_a_command_that_runs_and_fails_returns_its_exit_code_and_output_unchanged(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    turns = [turn("try", call("bash", command="echo before; ls /no/such/dir; exit 7")), turn("done", call("submit"))]
    report, _, env, _ = run(attempt, renderer, turns)
    result = next(m["content"] for m in env.message_env.history if m["role"] == "tool")
    assert result == "exit code: 7\nbefore\nls: cannot access '/no/such/dir': No such file or directory\n"
    assert sum(report["reply_errors"].values()) == 0


def test_wall_clock_ends_and_is_graded(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    report, *_ = run(attempt, renderer, [turn("a", call("bash", command="true"))] * 3, Limits(wall_clock_seconds=0))
    assert (report["status"], report["stop_reason"], report["turns"]) == ("graded", "wall_clock", 1) and gone(attempt)


def test_an_invalid_attempt_raises_instead_of_returning_a_reward(renderer, tmp_path):
    from elt_rlvr.destinations.duckdb import DuckDBDestination

    class Unreachable(DuckDBDestination):
        def list_tables(self, area):
            raise DestinationDown("unreachable")

    attempt, _ = start(tmp_path, dest_class=Unreachable)
    with pytest.raises(InvalidAttempt):
        run(attempt, renderer, ["done" + END])
    assert attempt.report["status"] == "invalid" and attempt.report["reward"] is None


def test_tools_refuse_writes_outside_elt_and_cut_long_output(renderer, tmp_path):
    attempt, _ = start(tmp_path)
    turns = [turn("try", call("write_file", path="/workspace/config.yaml", content="x"),
                  call("write_file", path="elt/../../escape.txt", content="x"),
                  call("bash", command="seq 1 20000")),
             turn("done", call("submit"))]
    report, _, env, _ = run(attempt, renderer, turns)
    results = [m["content"] for m in env.message_env.history if m["role"] == "tool"]
    assert results[0].startswith("error:") and results[1].startswith("error:")
    assert "bytes of output omitted" in results[2] and len(results[2]) < 17_000
    assert results[2].startswith("exit code: 0\n1\n2\n") and results[2].rstrip().endswith("20000")
    assert not (tmp_path / "escape.txt").exists() and report["reward"] == 0


def test_group_builder_makes_envs_and_frees_unfinished_attempts(renderer, tmp_path):
    builder = EltEnvGroupBuilder("wall_fasteners", 2, kind="local", runs=str(tmp_path))
    envs = asyncio.run(builder.make_envs())
    assert len(envs) == 2
    _, tok = renderer
    asyncio.run(do_single_rollout(Scripted(tok, ["done" + END]), envs[0]))
    first, second = builder._attempts
    assert first.report["status"] == "graded" and not second.finished
    asyncio.run(builder.cleanup())
    asyncio.run(builder.cleanup())
    assert second.report["status"] == "invalid" and gone(second)
    import pickle
    assert pickle.loads(pickle.dumps(builder)).task_name == "wall_fasteners"


def test_group_builder_frees_every_group_it_made_when_asked_twice(tmp_path):
    """tinker-cookbook's retry strategies call make_envs again on the same builder. The first group must not be lost."""
    builder = EltEnvGroupBuilder("wall_fasteners", 1, kind="local", runs=str(tmp_path))
    asyncio.run(builder.make_envs())
    (first,) = builder._attempts
    asyncio.run(builder.make_envs())
    (second,) = builder._attempts
    assert first is not second and not first.finished and not second.finished
    asyncio.run(builder.cleanup())
    assert first.report["status"] == second.report["status"] == "invalid" and gone(first) and gone(second)


def test_an_exception_in_a_turn_ends_the_attempt_graded_on_the_state_it_reached(renderer, tmp_path):
    """Something raises while the third turn is carried out, after the tables were built. The rollout does not
    raise: the attempt ends there, is graded as it stands and keeps what it earned."""
    attempt, _ = start(tmp_path)
    r, tok = renderer
    env = build_env(attempt, r)
    count, calls = env.message_env.count_tokens, []

    def failing(messages):
        calls.append(1)
        if len(calls) == 3:  # after the turn that ran dbt
            raise RuntimeError("something broke while the turn was carried out")
        return count(messages)

    env.message_env.count_tokens = failing
    trajectory = asyncio.run(do_single_rollout(Scripted(tok, oracle_turns(attempt)), env))
    report = attempt.report
    assert (report["status"], report["reward"], report["stop_reason"]) == ("graded", 1, "error")
    assert report["turns"] == 3 and report["submitted"] is False and gone(attempt)
    assert report["flags"] == ["ended by an error in a turn: RuntimeError: something broke while the turn was carried out"]
    assert len(trajectory.transitions) == 3 and trajectory.transitions[-1].reward == 1  # the loop gets the reward
    assert trajectory.transitions[-1].episode_done and env.usage["turns"] == 3 and env.usage["sampled_tokens"] > 0


def test_an_attempt_that_cannot_start_stands_in_its_group_and_the_others_run(renderer, tmp_path, monkeypatch):
    from elt_rlvr.env import NotStarted
    from elt_rlvr.sandbox import LocalSandbox
    real, failures = LocalSandbox.start, []

    def start_once_broken(self, area, task=None):
        if len(failures) < 2:  # the first attempt to ask fails, and so does its one retry
            failures.append(area.attempt_id)
            raise DestinationDown("simulated: the sandbox cannot be started")
        return real(self, area, task)

    monkeypatch.setattr(LocalSandbox, "start", start_once_broken)
    builder = EltEnvGroupBuilder("wall_fasteners", 1, kind="local", runs=str(tmp_path))
    (env,) = asyncio.run(builder.make_envs())  # no exception: the group keeps its place for it
    assert isinstance(env, NotStarted) and len(failures) == 2 and failures[0] != failures[1]
    _, tok = renderer
    policy = Scripted(tok, ["done" + END])
    with pytest.raises(InvalidAttempt, match="setup: simulated: the sandbox cannot be started"):
        asyncio.run(do_single_rollout(policy, env))
    assert policy.prompts == []  # nothing was sampled for it
    report = env.attempt.report
    assert report["status"] == "invalid" and report["reward"] is None and report["reward_by_rule"]["cell_rule"] is None
    assert not list(tmp_path.glob("*/area"))  # both tries were freed
    (env,) = asyncio.run(builder.make_envs())  # the next group starts normally
    asyncio.run(do_single_rollout(Scripted(tok, ["done" + END]), env))
    assert env.attempt.report["status"] == "graded"
    asyncio.run(builder.cleanup())


class OracleOnceStarted(Scripted):
    """The oracle's replies, made at the first call: an attempt that waits for its turn has no paths before that."""

    def __init__(self, tok, attempt):
        super().__init__(tok, [])
        self.attempt = attempt

    async def __call__(self, model_input, stop, *, max_tokens=None):
        if not self.prompts:
            self.turns = list(oracle_turns(self.attempt))
        return await super().__call__(model_input, stop, max_tokens=max_tokens)


def _taking_turns(tmp_path, renderer, n, monkeypatch):
    """n unstarted local attempts behind OneAtATime, as the builder makes them for a full-mode group, and the order
    in which their starts and ends happen."""
    from elt_rlvr.env import OneAtATime
    r, _ = renderer
    events, real_start, real_finish, real_abort = [], Attempt.start, Attempt.finish, Attempt.abort

    def start(self):
        ok = real_start(self)
        events.append(("start", id(self)))
        return ok

    def finish(self, outcome):
        events.append(("end", id(self)))
        return real_finish(self, outcome)

    def abort(self, reason="aborted"):
        if self.report is None:
            events.append(("end", id(self)))
        return real_abort(self, reason)

    monkeypatch.setattr(Attempt, "start", start)
    monkeypatch.setattr(Attempt, "finish", finish)
    monkeypatch.setattr(Attempt, "abort", abort)
    task, dest, sandbox = backend("local", "wall_fasteners", "transform_only", tmp_path)
    attempts = [Attempt(task, dest, sandbox, log=tmp_path / "log.jsonl") for _ in range(n)]
    turn = asyncio.Lock()
    return attempts, [OneAtATime(a, r, Limits(), turn) for a in attempts], events


def test_full_mode_attempts_of_one_group_run_one_after_another(renderer, tmp_path, monkeypatch):
    _, tok = renderer
    attempts, envs, events = _taking_turns(tmp_path, renderer, 3, monkeypatch)
    assert all(a.area is None for a in attempts)  # nothing is started when the group is made

    async def group():
        return await asyncio.gather(*(do_single_rollout(OracleOnceStarted(tok, a), env)
                                      for a, env in zip(attempts, envs)))

    trajectories = asyncio.run(group())
    # start, end, start, end, start, end: no attempt starts before the one ahead of it has ended
    assert [kind for kind, _ in events] == ["start", "end"] * 3
    assert [events[i][1] for i in (0, 2, 4)] == [events[i][1] for i in (1, 3, 5)]
    assert [a.report["reward"] for a in attempts] == [1, 1, 1] and all(gone(a) for a in attempts)
    assert [t.transitions[-1].reward for t in trajectories] == [1, 1, 1]
    assert all(env.message_env.attempt is a and env.usage["turns"] > 0 for env, a in zip(envs, attempts))


def test_a_full_mode_attempt_that_fails_gives_the_turn_to_the_next(renderer, tmp_path, monkeypatch):
    from elt_rlvr import train
    from elt_rlvr.sandbox import LocalSandbox
    _, tok = renderer
    attempts, envs, events = _taking_turns(tmp_path, renderer, 3, monkeypatch)
    real, failures = LocalSandbox.start, []

    def start_once_broken(self, area, task=None):
        if len(failures) < 2:  # the first attempt to ask fails, and so does its one retry
            failures.append(area.attempt_id)
            raise DestinationDown("simulated: the sandbox cannot be started")
        return real(self, area, task)

    monkeypatch.setattr(LocalSandbox, "start", start_once_broken)

    async def group():
        with pytest.raises(InvalidAttempt, match="setup: simulated"):  # 1: cannot start, nothing sampled
            await do_single_rollout(Scripted(tok, ["done" + END]), envs[0])
        await envs[1].initial_observation()  # 2: started, then its sampling fails outside any step
        waiting = asyncio.ensure_future(do_single_rollout(OracleOnceStarted(tok, attempts[2]), envs[2]))
        await asyncio.sleep(0.2)
        assert attempts[2].area is None and not waiting.done()  # 3 waits while 2 holds the turn
        entry = train.invalidate(1, envs[1], train.SamplingFailed("simulated"))  # what the rollout strategy does
        assert entry["reason"] == "sampling: simulated" and attempts[1].report["status"] == "invalid"
        return await waiting

    trajectory = asyncio.run(group())
    assert trajectory.transitions[-1].reward == 1 and attempts[2].report["reward"] == 1
    assert attempts[0].report["status"] == "invalid" and envs[0].usage["turns"] == 0
    assert not list(tmp_path.glob("*/area"))  # everything freed


def test_a_full_mode_group_of_four_is_built_and_the_training_script_takes_the_mode(tmp_path):
    import subprocess
    import sys
    from elt_rlvr.env import OneAtATime
    from elt_rlvr.tasks import REPO
    from elt_rlvr.env import full_mode_turn
    builder = EltEnvGroupBuilder("wall_fasteners", 4, kind="local", mode="full", runs=str(tmp_path))  # no refusal
    assert builder.mode == "full" and builder.group_size == 4 and OneAtATime.__mro__[1].__name__ == "Env"

    async def two_groups():  # every group of the process takes its turns on the same lock
        return full_mode_turn() is full_mode_turn()

    assert asyncio.run(two_groups())
    done = subprocess.run([sys.executable, str(REPO / "scripts/train.py"), "--kind", "local_container", "--task",
                           "wall_fasteners", "--mode", "full", "--group-size", "4", "--dry-run", "--out",
                           str(tmp_path / "run")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    shown = json.loads(done.stdout[done.stdout.index("{"):done.stdout.rindex("}") + 1])
    assert shown["mode"] == "full" and shown["group_size"] == 4 and shown["attempts_in_all"] == 4
