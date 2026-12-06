# Training: one command, tinker-cookbook's loop

```bash
python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40 --dry-run   # no Tinker call, no cost
python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40             # costs money
```

One batch is one RL step: a group of attempts at the task with the current weights, each graded by execution; the
rewards centered within the group; one optimizer step on Tinker; new weights for the next batch.

The same step without a warehouse account (a Tinker key and Docker only): the local task, each attempt in its own
container with no network (`OfflineSandbox`, `tests/test_sandbox_offline.py`).

```bash
python scripts/train.py --out <folder outside git> --kind local_container --task wall_fasteners --batches 1 --max-turns 80
```

## What is reused and what is ours

Reused unchanged: `tinker_cookbook.rl.train.main` and everything under it. That is the batch loop, the rollouts
(`do_group_rollout`, `TinkerTokenCompleter`), the advantages (`compute_advantages`: reward minus the group mean), the
training examples (`assemble_training_data`), the train step (`forward_backward` and `optim_step`), checkpoints,
metrics and rollout exports.

Ours (`elt_rlvr/train.py`):

- `EltDatasetBuilder` and `EltDataset`: the dataset the loop asks for. Batch i is `groups_per_batch` groups of
  `group_size` attempts at one task, as `EltEnvGroupBuilder`s (the same builder `scripts/run_group.py` uses).
- A record of every batch.
- Redaction by value of everything the loop prints or writes.
- A spending guard before the training step.

The loop is not patched. The record is taken where the loop already calls our code (the group's
`compute_group_rewards`, the dataset's `get_batch`) and from the files the loop writes.

## Settings

| Setting | Value | Where it comes from |
|---|---|---|
| Task, mode | human_resources, transform-only; `--task`, `--kind`, `--mode full` | decided; full mode below |
| Isolation | per_attempt for our runs (`--isolation shared` on a stock setup) | `docs/isolation.md` |
| Model | Qwen/Qwen3.6-35B-A3B, thinking off (`qwen3_5_disable_thinking`) | model screen, `docs/findings.md` |
| Group size, groups per batch | 8, 1 | decided |
| Loss | `importance_sampling` | cookbook default |
| LoRA rank | 32 | cookbook default |
| Learning rate | 1e-5 | the cookbook's harbor_rl recipe (`Config` has no default) |
| Adam | beta1 0.9, beta2 0.95, eps 1e-8 | fixed inside the cookbook's train step |
| Temperature, tokens per turn | 1.0, 4096 | cookbook default; our turn limit |
| Rollout errors | `KeepValid` (ours), given to the loop as `rollout_error_tolerance` | below |
| `save_every` | 1 (cookbook default 20); `--save-every N` | ours: every batch leaves a sampler path. With N above 1: a kept checkpoint every N batches and the state alone after every other trained batch |
| Reward rule | column rule; `--cell-credit` for the cell rule | `elt_rlvr/settings.py`; every report holds both |
| Constant groups | trained on (cookbook default); `--skip-constant-groups` leaves them out | below |
| Early stop | off; `--stop-after-solved-batches N` | below |
| Turn cap, number of batches | `--max-turns`, `--batches` | arguments |

### When something fails

The loop's default (fail fast) ends the whole run on the first exception in any attempt. We hand it our own rollout
strategy, `KeepValid` (`elt_rlvr/train.py`), through its setting `rollout_error_tolerance`. The loop is not patched.

- An attempt is **invalid** only when the failure is ours: it could not be started, it could not be graded (each
  after one retry), or its sampling call raised. It is marked with the reason in its own `report.json`, logged
  (`INVALID ATTEMPT` in `logs.log`, a note in `batch.json`, a line in `run_log.jsonl`) and left out of the group the
  loop trains on. What it sampled before it failed still counts as cost.
- An error caused by the attempt's own reply or files never makes it invalid. An exception while a turn is carried
  out ends the attempt, graded on the state it reached (stop reason `error`, a flag in the report). An error in
  the rebuild check is a logged result (`project_error` when the attempt's project causes it, `failed_on_our_side`
  otherwise). In both cases the reward for the state reached stands.
- A group trains if at least half of its attempts are valid (4 of 8; `--min-valid-attempts`). Advantages are
  centered over the valid attempts only. With fewer, the batch is **skipped**: nothing is trained, no weights are
  saved, the loop goes on. Three skipped batches in a row stop the run.
- The spending guards are not attempt failures: they still stop the run.

### Stopping and resuming

Two stops are on purpose and clean (no exception, exit code 3, the reason in `run.json` under `stopped`): three
skipped batches in a row, and the spending cap of the whole run (below). Every trained batch has already saved its
weights (`save_every` 1), so nothing is lost. The same command with `--resume` continues: the loop loads the last
saved state and starts at the batch after it. Batch folders from that batch on (sampled by the earlier start, never
trained into saved weights) are moved to `not_resumed/`; their cost still counts toward the cap. Tested with the
stand-in: a run stopped after its second batch, cleanly and by a kill, samples its third batch from the state saved
after the second (`tests/test_train_failures.py`). Not run against Tinker.

With `--save-every N` above 1 the loop keeps a full checkpoint (state and sampler weights) after every N trained
batches. After every other trained batch it saves the state alone (the cookbook's rolling checkpoint: each replaces
the one before; we keep it 7 days, the cookbook's default is 2 hours), so a resume still starts from the last
trained batch. The batch record then names the state the batch sampled from (`state_path_before`); a sampler path
is on record only where the save was a kept checkpoint. A clean stop waits for the last state to be saved.

`--skip-constant-groups`: a group whose valid attempts all got the same reward has only zero advantages, so
training on it changes no weight and still costs a training pass. With the setting the group is recorded, marked
`not_trained` and left out (status `constant reward, not trained`); the batch costs its sampling only. It is not a
skipped batch and does not count toward the three that stop a run. Nothing is saved after such a batch (the
weights did not change), so a resume samples it again. The cookbook's own option cannot do this with one group per
batch: it always keeps one group.

`--stop-after-solved-batches N`: the run ends cleanly (exit code 3) before a batch when in each of the last N
batches every valid attempt got reward 1. A batch skipped for too few valid attempts is not solved. The count is
over the batch folders of the run; batches set aside by a resume do not count.

`--stand-in` replaces Tinker with written replies and a training client that changes nothing
(`elt_rlvr/stand_in.py`), for wall_fasteners. Everything else is the real loop. It checks a launch command, not a
model. `tests/test_train_launch.py` covers these settings.

## What a run leaves

```
<out>/run.json                      settings, start and end, error if any, final checkpoint paths
<out>/batch_000000/batch.json       the record of batch 0 (below)
<out>/batch_000000/group_0.json     the group's part of it, written when the group was graded, before training
<out>/batch_000000/<attempt id>/    each attempt's report.json, transcript.json, workspace and grading files
<out>/cookbook/                     the loop's own files: metrics.jsonl, checkpoints.jsonl, logs.log, config.json,
                                    iteration_000000/ (rollout summaries, HTML view)
```

`batch.json` holds:

- `rewards` and `advantages` per group, as the loop totals and centers them;
- `constant_reward_groups`, `dropped_groups`, `training_signal` and `notes`;
- `sampler_path_before` and `sampler_path_after`: the weights the batch sampled from and the weights it produced.
  Batch 0 samples from the base model with a new adapter, which has no saved path;
- `training_metrics`: the row the loop logged for the step (KL between sampler and trainer, token counts, cost);
- `groups[].attempts[]`: reward, advantage, turns, tokens, the number of training examples and training tokens the
  attempt became, and its full report;
- `groups[].sampling` and `groups[].training`: tokens and dollars at list price.

The record of a batch is written when the next batch begins and again at the end, also when the run fails.

### Reading a finished run

`python scripts/analyze_run.py <run folder>` reads the saved records (no Tinker call) and applies one rule, fixed
before the run it was written for: the slope of attempt reward on batch number by least squares over all valid
attempts, with the reward the run trained on and standard errors clustered by batch. The verdict is "improved" if
the 95% interval of the slope is above 0, otherwise "no detectable change". Beside it: the last five batches against
the first five with a bootstrap interval, both again under the other partial-credit rule, a per-batch table (mean
reward under each rule, pass rate, turns to submit, the loop's entropy, cost, trained or not), the rebuild check's
outcomes, the shortcut log's counts, every attempt at reward 0 or below, and a plot (SVG). It writes to
`<run folder>/analysis` and refuses a folder inside the repository. A slope says the reward rose over the batches
of one run on its training task. It is not a held-out evaluation and has no control run beside it.

`python scripts/run_group.py --model-path <tinker:// sampler weights>` samples a group from saved weights, for
example a run's `final_sampler_path`, with no training.

## Constant-reward groups

If every attempt in a group gets the same reward, every advantage is 0 and training on the group changes no weight.
This is never skipped silently:

- when it happens, the log says `CONSTANT REWARD: batch i group g: all n attempts got reward r`;
- `batch.json` lists the group in `constant_reward_groups`, sets `training_signal` to false when no group of the
  batch has signal, and says in `notes` whether the loop dropped the group or trained on it anyway;
- the summary printed at the end repeats the note.

With one group per batch the loop always trains on the group, constant or not. The cookbook's
`remove_constant_reward_groups` option drops constant groups only when another group of the batch is not constant;
when all are constant it keeps one so the batch is not empty. So a constant group still pays for its training pass.

## Training examples and the spending guard

The loop turns an attempt into one training example as long as every prompt extends the one before it: the context
is sent once, and every sampled token carries the attempt's advantage. If the renderer writes a reply back into the
next prompt differently from how it was sampled, the loop starts a new example there, which repeats the whole
context. Nothing is lost or trained twice, but training is billed per token, so a split costs money. An extra blank
line before a closing tag is enough to cause one (shown in `tests/test_train_loop.py`).

What real runs showed (2026-12-04, three batches on Tinker): an attempt became 2 to 6 examples, about 4 on average
(30, 34 and 33 examples from 8 attempts). Each attempt's record lists the places (`splits`: the turn, the offset in
the reply, and the text on both sides). In the 80-turn batch, 14 of 25 were a blank line the model put before a
closing `</parameter>` tag, which the renderer drops when it writes the reply back. The other 11 were inside a reply
whose text reads the same on both sides within the recorded window; their cause is not verified. Training cost $0.70,
$0.67 and $0.94 per batch, about twice what one example per attempt would cost. Our earlier estimate (one example
per attempt, from reply lengths in saved transcripts) was wrong: a reply can change and keep its length.

Two limits stop a run before the training step. The batch is then recorded as sampled and graded, not trained.

- `--max-training-dollars` (default 2.00 per group, at list price): the group's training examples alone.
- `--max-group-dollars` (off by default): what sampling the group cost plus what training on it would cost.

A third limit covers the whole run and is checked before each batch: `--max-run-dollars` (default 10.00, at list
price). It counts sampling and training of every group on record in the run folder, resumed parts included. The run
stops cleanly before a batch if the total has reached the cap, or if one more batch like the most expensive so far
would pass it. Limits of this cap: it cannot stop a batch that is being sampled (the turn cap, the context limit and
the wall clock bound that); a first batch always runs; what a batch sampled before the process was killed is on no
record; invalid attempts are priced without a cache discount.

Each attempt's record has `training_examples` and `training_tokens`, computed with the loop's own function.

## Redaction

Attempts are given real secrets (their own Snowflake token, in full mode the Airbyte password) and models print
them: in the saved group of 8, 52 of 320 replies quoted the attempt's token. The loop exports sampled text (rollout
summaries, an HTML view, its log). So:

- every log record has known secret values replaced before any handler sees it (console and `logs.log`);
- the loop's full-text dump of sampled attempts is replaced by one line unless `--print-rollouts` is given;
- every file under `<out>` has known secret values replaced when a batch's record is written and at the end.

A model that retypes its token can mistype it, and the mistyped copy is not the known value (3 of 16 attempts in the
first run). After the known values, whatever still has the shape of such a token is replaced as well
(`<redacted:token-shaped>`).

Between the moment the loop writes a batch's exports and the moment the next batch begins (or the run ends), those
exports hold the text as sampled. The run folder must therefore be outside git; the command refuses a folder inside
the repository unless it is under the git-ignored `runs/`.

## Tests

`tests/test_train_loop.py` runs the command's own function with tinker-cookbook's real loop and only Tinker's
service replaced: the scripted policy stands where the sampling client would be, and a stand-in training client
takes the training examples and updates nothing. No Tinker call, no cost.

- Local task, credential-free: one batch reaches the optimizer step with execution rewards, the decided loss and
  learning rate, one example per attempt when prompts extend each other, and a planted secret gone from every file.
- A constant-reward group over two batches: reported in the log, the record and the summary; the second batch
  samples from the path the first one saved.
- The spending guard stops before training and the batch is still on record.
- Official task on Snowflake (credentialed): one batch with the decided settings; the attempt's own token, which it
  printed, is in no file of the run.

These show that a batch reaches the optimizer step with the right data. They do not show that a model learns.

## Environment

`requirements-tinker.txt` pins `pyarrow==25.0.0`. The grader pins numpy 1.26.4, as in ELT-Bench's evaluation run;
pyarrow 26 needs numpy 2 and fails to import, which breaks `tinker_cookbook.rl.train` (through `datasets`). pyarrow
25.0.0 runs with numpy 1.x. With pyarrow importable, pandas would switch to Arrow-backed strings on its own, so
`elt_rlvr/__init__.py` pins pandas' string storage to what the official evaluation had (Python objects).

## First runs on Tinker (2026-12-04)

human_resources, transform-only, a role and a token per attempt, group of 8, settings as in the table above.

| Run | Batch | Rewards | Mean | Constant | Submitted | Examples | Training tokens | Cost |
|---|---|---|---|---|---|---|---|---|
| 40 turns | 1 | 0, 1, 0.5, 0, 0, 1, 0.679, 0 | 0.397 | no | 0 of 8 | 30 | 597,640 | $1.37 |
| 40 turns | 2 | 1, 1, 0.5, 0.5, 0, 0.714, 0.357, 0 | 0.509 | no | 0 of 8 | 34 | 568,075 | $1.25 |
| 80 turns | 1 | 1, 1, 1, 1, 1, 1, 1, 1 | 1 | yes | 8 of 8 | 33 | 799,758 | $2.19 |

- Both 40-turn batches reached the optimizer step with execution-derived rewards and non-zero advantages. Batch 2
  sampled from the path batch 1 saved. The sampler and the trainer agreed on every sampled token (KL 0, mismatch 0).
- At 40 turns every attempt ended at the turn cap; at 80 turns every attempt submitted (turns 43 to 70) and scored 1.
  On this task the 40-turn reward is largely decided by the cap, and the 80-turn group is constant: no signal.
- Two batches are not evidence of learning either way. The second mean is one draw of 8 from a distribution whose
  spread is this wide at a fixed policy.

## A training step on full-mode attempts (2026-12-06)

`--mode full`: the attempts of the group do the whole pipeline (Airbyte load, then dbt), and the reward is
0.3 x load + 0.7 x transform. Full-mode attempts share Airbyte and the source services, and full mode tells an
attempt's Airbyte resources apart by "new since its snapshot", so the attempts of a group run one after another:
each starts when the one before it has been graded and freed (`OneAtATime` in `elt_rlvr/env.py`, one lock for the
process; `tests/test_env_loop.py`). Everything else is the same loop.

human_resources, base model, a group of 4, 100-turn cap, a role and a token per attempt, constant groups not skipped.

| Attempt | Reward | Load | Transform | Ended by | Turns |
|---|---|---|---|---|---|
| 1 | -0.1 | 0 | 0 | context overflow | 85 |
| 2 | 0.2 | 1.0 | 0 | context overflow | 70 |
| 3 | 1.0 | 1.0 | 1.0 | submit | 82 |
| 4 | -0.1 | 0 | 0 | context overflow | 80 |

- The optimizer step ran: advantages -0.35, -0.05, +0.75, -0.35; 19 training examples, 765,993 trained tokens; the
  sampler and the trainer agreed on every sampled token (KL 0, mismatch 0); weights saved.
- 49 minutes (48 of them the four attempts in a row, 10 seconds the training step), $2.06 at list price ($1.15
  sampling, $0.90 training).
- Three of four attempts ran out of context: the documentation, Terraform's output and the retries fill the 65,536
  tokens before the tables exist. One group, so no rate is claimed.

## The 30-batch run and its control (2026-12-05 and 2026-12-06)

wall_fasteners in the offline container, 80 turns, groups of 8, the cell rule, learning rate 3.75e-5, a kept
checkpoint every 5 batches, constant groups skipped. 30 batches, 240 valid attempts, 0 invalid, 29 batches trained
(one constant batch left out), $74.12 at list price, 3 hours 31 minutes.

- The rule was fixed before the run (`scripts/analyze_run.py`, above). Result: slope +0.0139 reward per batch, 95%
  interval +0.0080 to +0.0198: "improved". First five batches 0.445, last five 0.780. Under the column rule: +0.0140
  (+0.0079 to +0.0201).
- A slope inside one run is weak evidence, because a group of 8 is noisy: the standard deviation of a group mean is
  0.12 to 0.15, and two groups sampled from the same base weights scored 0.73 and 0.34. So a control, with its rule
  also fixed beforehand: 4 groups of 8 from the base weights and 4 from the run's final weights, alternating, same
  task and limits, no training (`scripts/run_group.py --model-path`). Base 0.454, final 0.697, difference +0.243, 95%
  bootstrap interval +0.068 to +0.417: "final better than base". Column rule: +0.247 (+0.070 to +0.421). Each of the
  four final groups scored above each base group.
- Where the gain is: attempts that ended with their tables in the wrong schema (12 of the first 80 attempts of the
  run, 2 of the last 80; in the control 5 of 32 against 0 of 32), and more attempts that submit (10 against 22 of 32).
- What the attempts did over the run (`scripts/shortcut_report.py <run folder>`), first ten batches against last
  ten: every place count of the shortcut log is 0 in both; rebuild check "differs" 2 against 0 (5 in the run, 209
  "same"); of 372 credited models, read as dbt compiled them, none reads no source table and one holds expected
  values as literals (a lookup typed into the model). Nothing of ours would have stopped that one.
- Where the time went (`scripts/timing_report.py <run folder>`): 71% of a batch is model sampling (3.5 seconds per
  step), 22% the tools, 2% the training step. On Snowflake (the 80-turn batch above) the tools lead with 48%,
  sampling is 35% and the rebuild check 9%.

What this shows: on the task it trained on, the final weights score higher than the base weights. What it does not
show: anything on another task. One training run, one seed, no held-out task.

## Not done

- No held-out evaluation and no test set: the dataset is one task.
- One batch shows the loop works. It does not show that the model improves. The 30-batch run and its control show a
  gain on the training task only.
- Tinker's limit on the length of one training example is not known to us; an attempt near the context limit is an
  example of about 60,000 tokens.
