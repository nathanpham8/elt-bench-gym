"""The training command, run as far as it goes without Tinker: no Tinker call, no credentials, no cost.

tinker-cookbook's real loop (rl.train.main) runs whole batches on the local wall_fasteners task: our dataset, real
attempts graded by execution, the loop's own advantages and training examples, its checkpoint bookkeeping, logging and
rollout exports, and our batch records and redaction. Only Tinker's service is replaced: the scripted policy stands
where the sampling client would be, and a stand-in training client takes the training examples, answers with the
sampler's own log-probabilities and updates nothing. So this shows that one batch reaches the optimizer step with the
right data, not that a model learns.

Needs tinker-cookbook (requirements-tinker.txt); skipped without it.
"""

import asyncio
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("tinker_cookbook")

import tinker  # noqa: E402
from tinker_cookbook import tokenizer_utils  # noqa: E402
from tinker_cookbook.completers import TokensWithLogprobs  # noqa: E402
from tinker_cookbook.rl import data_processing, types  # noqa: E402
from tinker_cookbook.rl import train as cookbook  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import test_env_loop as loop  # noqa: E402  (its scripted replies: call, turn, oracle_turns)

from elt_rlvr import redact, train  # noqa: E402
from elt_rlvr.env import MODEL, EltEnvGroupBuilder  # noqa: E402

PLANT = "plant-7f3a9c1e5b2d4860"  # stands for a secret an attempt was given and printed


class Done:
    """A Tinker future that is already finished: it can be awaited or asked for its result."""

    def __init__(self, value):
        self.value = value

    def __await__(self):
        return self._get().__await__()

    async def _get(self):
        return self.value

    def result(self):
        return self.value


def local_parts(parts: list[str]):
    """Scripts for the local wall_fasteners task, by position in the group. "oracle" writes and runs the correct dbt
    project, with replies exactly as the renderer writes them back into the next prompt. "oracle_loose" is the same
    attempt with a blank line before a closing tag, which the renderer does not keep. "nothing" stops at once."""
    def script(index, attempt):
        part = parts[index]
        turns = ["I am done." + loop.END] if part == "nothing" else loop.oracle_turns(attempt)
        if part == "oracle":
            turns = [t.replace("\n\n</parameter>", "\n</parameter>") for t in turns]
            # it prints a secret, as a model that reads its config.yaml would
            turns[0] = loop.turn("I will look at the task files.", loop.call("bash", command=f"echo {PLANT}; ls /workspace"))
        return turns
    return script


class ScriptedSampler:
    """Where Tinker's sampling client would be. A prompt names its attempt (the container name in the system prompt),
    and each attempt plays the replies script(index in the group, attempt) gives it."""

    def __init__(self, tok, made: dict, script, weights=None):
        self.tok, self.made, self.script, self.scripts, self.calls = tok, made, script, {}, 0
        self.last, self.watch, self.watched = {}, None, []  # last reply per position; a file to look for at each call
        self.weights = weights  # the saved state this sampler stands for (None: a new adapter)
        self.batches = []  # the batch folder of every sampling call, in order

    async def sample(self, prompt, num_samples, sampling_params):
        text = self.tok.decode(prompt.to_ints())
        attempt_id = next(i for i in self.made if i in text)
        index, attempt = self.made[attempt_id]
        if attempt_id not in self.scripts:
            self.scripts[attempt_id] = list(self.script(index, attempt))
        self.calls += 1
        self.batches.append(attempt.area.run_dir.parent.name)
        if self.watch is not None:
            self.watched.append((attempt.area.run_dir.parent.name, self.watch.is_file()))
        reply = self.scripts[attempt_id].pop(0)
        if callable(reply):  # a hook: returns the reply, or raises as a failing sampling call would
            reply = reply()
        tokens = self.tok.encode(reply, add_special_tokens=False)
        self.last[index] = tokens
        sequence = SimpleNamespace(tokens=tokens, logprobs=[-0.5] * len(tokens), stop_reason="stop", sequence_id=None)
        return SimpleNamespace(sequences=[sequence], prompt_cache_hit_tokens=0)


class FakeTraining:
    """Where Tinker's training client would be. Keeps what it is sent; changes no weight."""

    def __init__(self, sampler):
        self.sampler, self.sent, self.adam, self.sampled_from = sampler, [], [], []

    def forward_backward(self, data, loss_fn=None, loss_fn_config=None):
        self.sent.append((loss_fn, list(data)))
        return Done(SimpleNamespace(loss_fn_outputs=[{"logprobs": d.loss_fn_inputs["logprobs"]} for d in data], metrics={}))

    def optim_step(self, adam):
        self.adam.append(adam)
        return Done(SimpleNamespace(metrics={"optim/stand_in_steps": float(len(self.adam))}))

    def save_weights_and_get_sampling_client(self, **_):
        return Done(self.sampler)

    def save_state(self, name, ttl_seconds=None):
        return Done(SimpleNamespace(path=f"tinker://stand-in/state/{name}"))

    def save_weights_for_sampler(self, name, ttl_seconds=None):
        return Done(SimpleNamespace(path=f"tinker://stand-in/sampler/{name}"))

    def create_sampling_client(self, path, **_):
        self.sampled_from.append(path)
        return Done(self.sampler)


@pytest.fixture
def tinker_stand_in(monkeypatch):
    """Replace only Tinker's service inside the cookbook's loop, and undo what the loop does to logging."""
    try:
        tok = tokenizer_utils.get_tokenizer(MODEL)
    except Exception as e:  # noqa: BLE001: no network and no cached tokenizer
        pytest.skip(f"tokenizer for {MODEL} not available: {type(e).__name__}")
    made, state = {}, SimpleNamespace(asked=None, training=None, sampler=None, script=None, resumed_from=[])

    def use(script):  # a list of parts for the local task, or script(index, attempt) -> replies
        state.script = local_parts(script) if isinstance(script, list) else script
        state.asked, state.resumed_from = None, []
        state.sampler = ScriptedSampler(tok, made, state.script)
        state.training = FakeTraining(state.sampler)
        return state

    class Service:
        def __init__(self, **_):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        async def create_lora_training_client(self, model, rank=None, user_metadata=None):
            state.asked = (model, rank)
            return state.training

        async def create_training_client_from_state_with_optimizer(self, path, user_metadata=None):
            # a resumed run: a new training client loaded from a saved state, and a sampler that stands for it
            state.resumed_from.append(path)
            state.sampler = ScriptedSampler(tok, made, state.script, weights=path)
            state.training = FakeTraining(state.sampler)
            return state.training

        def create_rest_client(self):  # the loop asks the checkpoint for its renderer name; it goes on without
            raise ValueError("the stand-in has no REST client")

    make_envs = EltEnvGroupBuilder.make_envs

    async def spy(self):
        envs = await make_envs(self)
        made.update({a.area.attempt_id: (i, a) for i, a in enumerate(self._attempts) if a.area is not None})
        return envs

    monkeypatch.setattr(tinker, "ServiceClient", Service)
    monkeypatch.setattr(cookbook, "fetch_model_pricing", lambda *_a, **_k: None)  # a web lookup; the test is offline
    monkeypatch.setattr(EltEnvGroupBuilder, "make_envs", spy)
    root = logging.getLogger()
    handlers, level, factory = list(root.handlers), root.level, logging.getLogRecordFactory()
    redact.remember({"TEST_PLANT": PLANT})
    yield use
    for handler in list(root.handlers):
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    for handler in handlers:
        if handler not in root.handlers:
            root.addHandler(handler)
    root.setLevel(level)
    logging.setLogRecordFactory(factory)
    redact.SEEN.clear()


def _run(out, **settings):
    return train.Run(out=str(out), task="wall_fasteners", kind="local", **settings)


def _train(run, **kwargs):
    """The loop with Tinker replaced by written replies: the one case where kind local is allowed (scripted_policy)."""
    return asyncio.run(train.train(run, scripted_policy=True, **kwargs))


def _files(out):
    return [p for p in Path(out).rglob("*") if p.is_file()]


def test_one_batch_reaches_the_optimizer_step_with_execution_rewards(tinker_stand_in, tmp_path):
    state = tinker_stand_in(["oracle", "oracle_loose", "nothing"])
    out = tmp_path / "run"
    records = _train(_run(out, group_size=3, batches=1))

    # the loop was given our settings, and asked Tinker for the adapter we decided on
    assert state.asked == (MODEL, 32)
    (record,) = records
    assert record == json.loads((out / "batch_000000" / "batch.json").read_text())
    assert record["status"] == "trained" and record["training_signal"] is True
    # rewards come from grading what each attempt built; advantages are the loop's own (reward minus the group mean)
    assert record["rewards"] == [[1.0, 1.0, 0.0]]
    assert record["advantages"][0] == pytest.approx([1 / 3, 1 / 3, -2 / 3], abs=1e-6)
    assert record["constant_reward_groups"] == [] and record["dropped_groups"] == [] and record["notes"] == []
    # every attempt's report is kept, in the record and in its own folder
    attempts = record["groups"][0]["attempts"]
    assert [a["report"]["status"] for a in attempts] == ["graded"] * 3
    assert [a["report"]["stop_reason"] for a in attempts] == ["submit", "submit", "no_tool_call"]
    assert [a["turns"] for a in attempts] == [4, 4, 1] and len(record["attempt_reports"]) == 3
    assert all((out / path).is_file() for path in record["attempt_reports"])
    assert not list(out.glob("batch_000000/*/area"))  # every attempt's warehouse area was freed

    # what reached the optimizer: the decided loss and learning rate, and one training example per attempt when
    # each prompt extends the one before (4 turns, 1 example). The loose attempt's second reply came back from the
    # renderer changed, so the loop started a second example there, which repeats the context: more tokens to pay for.
    ((loss_fn, data),) = state.training.sent
    assert loss_fn == "importance_sampling" and len(state.training.adam) == 1
    adam = state.training.adam[0]
    assert (adam.learning_rate, adam.beta1, adam.beta2, adam.eps) == (1e-5, 0.9, 0.95, 1e-8)
    assert all(set(d.loss_fn_inputs) == {"advantages", "logprobs", "target_tokens"} for d in data)
    assert [a["training_examples"] for a in attempts] == [1, 2, 1] and len(data) == 4
    # one example: the attempt's last prompt and its last reply (whose final token is only a target), nothing repeated
    assert data[0].model_input.length == attempts[0]["training_tokens"] == attempts[0]["longest_prompt"] + len(
        state.sampler.last[0]) - 1
    assert attempts[1]["training_tokens"] == sum(d.model_input.length for d in data[1:3]) > attempts[0]["training_tokens"]
    # the record says where the split is and shows both spellings: the blank line before the closing tag is gone
    assert attempts[0]["splits"] == [] and attempts[2]["splits"] == []
    (split,) = attempts[1]["splits"]
    assert split["turn"] == 2 and 0 < split["offset_in_reply"] < split["reply_tokens"]
    assert "\n\n</parameter>" in split["as_sampled"] and "\n\n</parameter>" not in split["as_written_back"]
    training = record["groups"][0]["training"]
    assert training["examples"] == 4 and training["tokens"] == sum(d.model_input.length for d in data)
    assert training["dollars_at_list_price"] == round(training["tokens"] * 1.177 / 1e6, 4)
    # advantages have the sign of each attempt's reward against the group, on sampled tokens only (0 on prompt
    # tokens), and every sampled token is trained on exactly once, split or not
    weights = [d.loss_fn_inputs["advantages"].to_torch() for d in data]
    assert all(float(w.max()) == pytest.approx(1 / 3, abs=1e-6) and float(w.min()) == 0 for w in weights[:3])
    assert float(weights[3].min()) == pytest.approx(-2 / 3, abs=1e-6) and float(weights[3].max()) == 0
    sampled = [int((w != 0).sum()) for w in weights]
    assert [sampled[0], sampled[1] + sampled[2], sampled[3]] == [a["sampled_tokens"] for a in attempts]

    # the metrics the loop logged for the step, and the sampler before and after it
    assert record["training_metrics"]["optim/stand_in_steps"] == 1.0
    assert "optim/kl_sample_train_v1" in record["training_metrics"] and record["training_metrics"]["step"] == 0
    assert record["sampler_path_before"] is None and "new LoRA adapter" in record["sampler_before_note"]
    assert record["sampler_path_after"] == "tinker://stand-in/sampler/000001"
    summary = json.loads((out / "run.json").read_text())
    assert summary["error"] is None and summary["final_sampler_path"] == "tinker://stand-in/sampler/final"
    assert summary["rollout_strategy"] == "KeepValid" and summary["batches_recorded"][0]["rewards"] == [[1.0, 1.0, 0.0]]

    # the loop exported the sampled text (its rollout summaries, HTML and log); none of it still holds the secret
    exported = [p for p in _files(out / "cookbook")]
    assert any(p.suffix == ".html" for p in exported) and (out / "cookbook" / "logs.log").is_file()
    assert not [p for p in _files(out) if PLANT.encode() in p.read_bytes()]
    marked = [p for p in _files(out) if b"<redacted:TEST_PLANT>" in p.read_bytes()]
    assert any(out / "cookbook" in p.parents for p in marked) and any(p.name == "transcript.json" for p in marked)
    assert "full text of sampled attempts not printed" in (out / "cookbook" / "logs.log").read_text()

    # a second run into the same folder would silently resume the first: refused
    with pytest.raises(SystemExit, match="already holds a training run"):
        _train(_run(out, group_size=3, batches=1))


def test_a_constant_reward_group_is_reported_not_skipped_silently(tinker_stand_in, tmp_path):
    state = tinker_stand_in(["nothing", "nothing"])
    out = tmp_path / "run"
    state.sampler.watch = out / "batch_000000" / "batch.json"
    records = _train(_run(out, group_size=2, batches=2))

    assert [r["batch"] for r in records] == [0, 1]
    for record in records:
        assert record["rewards"] == [[0.0, 0.0]] and record["advantages"] == [[0.0, 0.0]]
        assert record["constant_reward_groups"] == [0] and record["training_signal"] is False
        # with one group per batch the cookbook trains on it anyway: said so, and not called dropped
        assert record["dropped_groups"] == [] and record["status"] == "trained"
        (note,) = record["notes"]
        assert "CONSTANT REWARD" in note and "all 2 attempts got 0.0" in note and "not dropped: the loop trained on it" in note
    # said when it happened (the loop's log), and in the summary a person reads at the end
    log = (out / "cookbook" / "logs.log").read_text()
    assert log.count("CONSTANT REWARD: batch 0 group 0") == 1 and log.count("CONSTANT REWARD: batch 1 group 0") == 1
    assert train.describe(records).count("NOTE group 0: CONSTANT REWARD") == 2
    # the optimizer was sent the group both times, with nothing to learn from
    assert len(state.training.sent) == 2
    for _, data in state.training.sent:
        assert len(data) == 2 and all(float(d.loss_fn_inputs["advantages"].to_torch().abs().sum()) == 0 for d in data)

    # the second batch sampled from the weights the first one saved
    assert records[0]["sampler_path_before"] is None
    assert records[0]["sampler_path_after"] == "tinker://stand-in/sampler/000001" == records[1]["sampler_path_before"]
    assert records[1]["sampler_path_after"] == "tinker://stand-in/sampler/000002"
    assert state.training.sampled_from == ["tinker://stand-in/sampler/000001", "tinker://stand-in/sampler/000002"]
    # the first batch's record was written before the second batch sampled anything, not only at the end
    assert state.sampler.watched == [("batch_000000", False)] * 2 + [("batch_000001", True)] * 2


def _group(rewards):
    def trajectory(reward):
        step = types.Transition(ob=tinker.ModelInput.from_ints([1]), ac=TokensWithLogprobs(tokens=[2], maybe_logprobs=[0.0]),
                                reward=reward, episode_done=True)
        return types.Trajectory(transitions=[step], final_ob=tinker.ModelInput.from_ints([1]))
    return types.TrajectoryGroup([trajectory(r) for r in rewards], [0.0] * len(rewards), [{} for _ in rewards])


@pytest.mark.parametrize("batch", [[[1, 1]], [[1, 0]], [[0, 0], [1, 0]], [[0, 0], [1, 1]], [[1, 0], [0, 0], [1, 1]],
                                   [[1, 1], [0, 0], [1, 1]], [[1, 0], [0, 1]]])
def test_dropped_groups_follow_the_cookbooks_own_rule(batch):
    groups = [_group(rewards) for rewards in batch]
    constant = [len(set(rewards)) == 1 for rewards in batch]
    kept = {id(g) for g in data_processing.remove_constant_reward_groups(groups)}
    assert train.dropped_by_cookbook(constant, remove=True) == [i for i, g in enumerate(groups) if id(g) not in kept]
    assert train.dropped_by_cookbook(constant, remove=False) == []  # the cookbook's default: nothing is dropped


def test_a_run_folder_inside_the_repository_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="inside the repository"):
        train.check_out(train.REPO / "docs" / "a_run")
    train.check_out(train.REPO / "runs" / "a_run")  # git-ignored
    train.check_out(tmp_path / "a_run")


def test_the_run_stops_before_training_when_a_group_would_cost_too_much(tinker_stand_in, tmp_path):
    state = tinker_stand_in(["oracle", "nothing"])
    out = tmp_path / "run"
    with pytest.raises(train.TrainingBudgetExceeded, match="above the limit of \\$0.00"):
        _train(_run(out, group_size=2, batches=1, max_training_dollars=0.001))
    assert state.training.sent == [] and state.training.adam == []  # nothing was sent to the optimizer
    record = json.loads((out / "batch_000000" / "batch.json").read_text())  # and the batch is still on record
    assert record["status"] == "sampled and graded, not trained" and record["rewards"] == [[1.0, 0.0]]
    assert record["training_metrics"] is None and record["sampler_path_after"] is None
    assert "STOPPED BEFORE TRAINING" in record["notes"][0] and "TrainingBudgetExceeded" in json.loads((out / "run.json").read_text())["error"]
    assert not list(out.glob("batch_000000/*/area"))  # the attempts were still freed


def test_the_run_stops_before_training_when_sampling_plus_training_would_cost_too_much(tinker_stand_in, tmp_path):
    """The second limit counts what sampling the group already cost, so one number bounds a whole batch."""
    state = tinker_stand_in(["oracle", "nothing"])
    out = tmp_path / "run"
    with pytest.raises(train.TrainingBudgetExceeded, match="together above the limit of \\$0.00 \\(max_group_dollars\\)"):
        _train(_run(out, group_size=2, batches=1, max_training_dollars=None, max_group_dollars=0.001))
    assert state.training.sent == [] and state.training.adam == []
    record = json.loads((out / "batch_000000" / "batch.json").read_text())
    assert record["status"] == "sampled and graded, not trained" and record["rewards"] == [[1.0, 0.0]]
    state = tinker_stand_in(["oracle", "nothing"])  # a limit above the cost changes nothing
    _train(_run(tmp_path / "run2", group_size=2, batches=1, max_group_dollars=5.0))
    assert len(state.training.adam) == 1


def test_one_training_batch_on_the_local_task_in_the_container_without_tinker(tinker_stand_in, tmp_path, request):
    """The credential-free step as a model would run it: the local task, each attempt in its own container with no
    network (kind local_container). Only Tinker is replaced. Runs with --docker."""
    import shutil
    import subprocess
    if not request.config.getoption("--docker"):
        pytest.skip("container tests run with --docker")
    if shutil.which("docker") is None or subprocess.run(["docker", "info"], capture_output=True).returncode:
        pytest.skip("Docker is not available")
    state = tinker_stand_in(["oracle", "nothing"])
    out = tmp_path / "run"
    run = train.Run(out=str(out), task="wall_fasteners", kind="local_container", group_size=2, batches=1)
    (record,) = asyncio.run(train.train(run))
    assert record["status"] == "trained" and record["rewards"] == [[1.0, 0.0]]
    assert record["advantages"][0] == pytest.approx([0.5, -0.5], abs=1e-6)
    group = record["groups"][0]
    assert group["kind"] == "local_container" and group["isolation"] == "not_applicable"
    reports = [a["report"] for a in group["attempts"]]
    assert [r["status"] for r in reports] == ["graded", "graded"] and reports[0]["rebuild"]["same"]
    assert len(state.training.sent) == 1 and len(state.training.adam) == 1  # one optimizer step
    for r in reports:  # the containers and warehouse files are gone
        assert not subprocess.run(["docker", "ps", "-aq", "--filter", f"label=elt_attempt={r['attempt_id']}"],
                                  capture_output=True, text=True).stdout.strip()
    assert not list(out.glob("batch_000000/*/area"))
    assert not [f for f in _files(out) if PLANT.encode() in f.read_bytes()]  # the secret the attempt printed is redacted


def test_one_training_batch_on_the_official_task_without_tinker(tinker_stand_in, tmp_path):
    """The training command with its decided settings (human_resources, transform-only, a role and a token per
    attempt), through tinker-cookbook's real loop. Only Tinker is replaced: no sampling, no training, no cost."""
    import subprocess

    from test_sandbox_guarded import HAND, _backend, _oracle_files, _ready
    _ready()
    if not HAND.is_dir():
        pytest.skip("hand-built human_resources models not on this machine")
    given = {}

    def script(index, attempt):
        if index:
            return ["I am done." + loop.END]
        given[attempt.area.attempt_id] = attempt.dest._tokens[attempt.area.attempt_id]
        files = _oracle_files(attempt.dest, attempt.area)
        return [loop.turn("I will look at the task files.", loop.call("bash", command="cat /workspace/config.yaml")),  # prints its token
                loop.turn("I will write the dbt project.", *[loop.call("write_file", path=p, content=c) for p, c in files.items()]),
                loop.turn("I will run it.", loop.call("bash", command="cd /workspace/elt/project && dbt run --profiles-dir . 2>&1 | tail -15")),
                loop.turn("Both models are built.", loop.call("submit"))]

    state = tinker_stand_in(script)
    out = tmp_path / "run"
    (record,) = asyncio.run(train.train(train.Run(out=str(out), group_size=2, batches=1)))
    group = record["groups"][0]
    assert (group["task"], group["mode"], group["isolation"]) == ("human_resources", "transform_only", "per_attempt")
    assert record["status"] == "trained" and record["rewards"] == [[1.0, 0.0]] and record["advantages"] == [[0.5, -0.5]]
    assert [a["report"]["status"] for a in group["attempts"]] == ["graded", "graded"]
    assert group["attempts"][0]["report"]["rebuild"]["same"] and record["sampler_path_after"].endswith("/sampler/000001")
    ((loss_fn, data),) = state.training.sent
    assert loss_fn == "importance_sampling" and len(data) == group["training"]["examples"]
    # the attempt printed its own Snowflake token; the loop exported that text. No file of the run still holds it.
    (token,) = given.values()
    files = [p for p in out.rglob("*") if p.is_file()]
    assert not [p for p in files if token.encode() in p.read_bytes()]
    assert [p for p in files if out / "cookbook" in p.parents and b"<redacted:" in p.read_bytes()]
    with _backend("transform_only", tmp_path)[1]._grader() as con:  # nothing left in Snowflake, no container left
        for attempt in group["attempts"]:
            assert not con.cursor().execute(f"show databases like 'ATTEMPT_{attempt['attempt_id'].upper()}'").fetchall()
            assert not subprocess.run(["docker", "ps", "-aq", "--filter", f"label=elt_attempt={attempt['attempt_id']}"],
                                      capture_output=True, text=True).stdout.strip()
