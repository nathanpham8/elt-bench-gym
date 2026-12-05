"""Tinker replaced by written replies, so the training command can be run whole with no Tinker call and no cost.

tinker-cookbook's real loop runs: our dataset, real attempts in their sandboxes graded by execution, the loop's own
advantages, training examples, checkpoint bookkeeping, logs and exports, and our batch records. Only Tinker's
service is replaced: a scripted sampler stands where the sampling client would be (each attempt plays written
replies), and a stand-in training client takes the training examples, answers with the sampler's own
log-probabilities and updates nothing. Saved paths look like tinker://stand-in/state/000002.

This shows that a run is wired correctly (what is sampled from where, what is trained on, what is saved, where a
resume starts). It shows nothing about a model. Used by the tests and by `scripts/train.py --stand-in`.
"""

from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

from elt_rlvr.scripted import ATTEMPTS

END = "<|im_end|>"
# Written attempts at the local task for `scripts/train.py --stand-in`, by position in the group: correct, one rule
# forgotten (partial credit), tables that only copy a source, nothing at all.
MIX = ("oracle", "broken", "copy_only", "nothing")


def call(name, **args):
    params = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def turn(thought, *calls):
    return thought + "\n\n" + "\n".join(calls) + END


def project_turns(attempt, name: str = "oracle"):
    """The replies of an attempt that writes one of the scripted dbt projects (elt_rlvr.scripted.ATTEMPTS), runs it
    and submits."""
    profile = json.dumps(attempt.dest.dbt_profile(attempt.area, attempt.sandbox.inside))  # the path as the attempt sees it
    project = json.dumps({"name": "attempt", "version": "1.0", "profile": "elt",
                          "models": {"attempt": {"+materialized": "table"}}})
    writes = [call("write_file", path="elt/project/dbt_project.yml", content=project),
              call("write_file", path="/workspace/elt/project/profiles.yml", content=profile)]
    writes += [call("write_file", path=f"elt/project/models/{m}.sql", content=sql)
               for m, sql in ATTEMPTS[name]["models"].items()]
    return [turn("I will look at the task files.", call("bash", command="ls /workspace && head -5 data_model.yaml")),
            turn("I will write the dbt project.", *writes),
            turn("I will run it.", call("bash", command="cd /workspace/elt/project && dbt run --profiles-dir .")),
            turn("The tables are built.", call("submit"))]


def oracle_turns(attempt):
    return project_turns(attempt, "oracle")


def as_written_back(turns: list[str]) -> list[str]:
    """The same replies as the renderer writes them into the next prompt (no blank line before a closing tag), so an
    attempt stays one training example."""
    return [t.replace("\n\n</parameter>", "\n</parameter>") for t in turns]


def batch_of(attempt) -> int:
    return int(attempt.area.run_dir.parent.name.split("_")[1])


def launch_script(index: int, attempt) -> list[str]:
    """What `--stand-in` plays. Every third batch (the third, the sixth, ...) all attempts are correct: a constant,
    solved group. In the others the group is mixed, so rewards differ and some come from partial credit."""
    batch = batch_of(attempt)
    name = "oracle" if batch % 3 == 2 else MIX[(index + batch) % len(MIX)]
    if name == "nothing":
        return ["I am done." + END]
    return as_written_back(project_turns(attempt, name))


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


def new_state() -> SimpleNamespace:
    return SimpleNamespace(asked=None, training=None, sampler=None, script=None, resumed_from=[])


def use(state, tok, made: dict, script):
    """Point the stand-in at a script: a new sampler and a new training client, as at the start of a run."""
    state.script = script
    state.asked, state.resumed_from = None, []
    state.sampler = ScriptedSampler(tok, made, script)
    state.training = FakeTraining(state.sampler)
    return state


def service_class(state, tok, made: dict):
    """What stands for tinker.ServiceClient: it hands out the stand-in's training client, new or from a saved state."""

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

    return Service


@contextlib.contextmanager
def installed(script=launch_script):
    """Replace Tinker's service inside the cookbook's loop for the time of the block. Yields the stand-in's state:
    .training (what was sent to it, its optimizer steps), .sampler (which batches it served, the saved state it
    stands for), .resumed_from (the saved states a resume loaded)."""
    import tinker
    from tinker_cookbook import tokenizer_utils
    from tinker_cookbook.rl import train as cookbook

    from elt_rlvr.env import MODEL, EltEnvGroupBuilder

    tok = tokenizer_utils.get_tokenizer(MODEL)
    made: dict = {}
    state = use(new_state(), tok, made, script)
    make_envs = EltEnvGroupBuilder.make_envs

    async def spy(self):
        envs = await make_envs(self)
        made.update({a.area.attempt_id: (i, a) for i, a in enumerate(self._attempts) if a.area is not None})
        return envs

    before = (tinker.ServiceClient, cookbook.fetch_model_pricing, EltEnvGroupBuilder.make_envs)
    tinker.ServiceClient = service_class(state, tok, made)
    cookbook.fetch_model_pricing = lambda *_a, **_k: None  # a web lookup
    EltEnvGroupBuilder.make_envs = spy
    try:
        yield state
    finally:
        tinker.ServiceClient, cookbook.fetch_model_pricing, EltEnvGroupBuilder.make_envs = before
