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
| Isolation | shared by default, as in every script; `--isolation per_attempt` is the stricter option, and our runs up to 2026-12-06 used it | `docs/isolation.md` |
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

`python scripts/analyze_run.py <run folder> --compare <run folder> --figure <file.png>` draws several runs on one
chart instead: the mean reward of each batch under the cell rule against the batch number, one line per run,
labelled "Run 1", "Run 2" in the order given, the reward axis from 0 to 1. It prints the numbers it drew and
writes no analysis file. The picture holds batch means only, so it may be saved inside the repository. It needs
matplotlib (`requirements-tinker.txt`); the figure below was made this way.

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
0.3 x load + 0.7 x transform, less 0.1 when the attempt runs out of context. Full-mode attempts share Airbyte and the source services, and full mode tells an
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
  The 12 counts attempts at reward 0 or below; among all attempts of the first 80 it is 13, because one attempt left
  one table in the wrong schema and earned partial credit for the other (0.161).
- What the attempts did over the run (`scripts/shortcut_report.py <run folder>`), first ten batches against last
  ten: every place count of the shortcut log is 0 in both; rebuild check "differs" 2 against 0 (5 in the run, 209
  "same"); of 372 credited models, read as dbt compiled them, none reads no source table and one holds expected
  values as literals (a lookup typed into the model). Nothing of ours would have stopped that one.
- Where the time went (`scripts/timing_report.py <run folder>`): 71% of a batch is model sampling (3.5 seconds per
  step), 22% the tools, 2% the training step. On Snowflake (the 80-turn batch above) the tools lead with 48%,
  sampling is 35% and the rebuild check 9%. Measured again on 2026-12-07 with no model (a group of 8 attempts on
  human_resources, transform-only, each 40 turns of a command that does nothing): a step takes 1.54 seconds with the
  per-turn progress check and 0.44 seconds without it (`--no-progress-check`). That check only records the first
  turn at which each target table was correct and is never scored; a report made without it says the record was not
  taken.

What this shows: on the task it trained on, the final weights score higher than the base weights. What it does not
show: anything on another task. The run was repeated once (next section).

## The 30-batch run, repeated (2026-12-06)

The same command from a clean checkout of the same code (tag `run-dec5`), with only the output folder changed. The
settings recorded in the two `run.json` files are identical. The rule was fixed before the repeat: "repeated" if the
95% interval of the slope is above 0, otherwise "did not repeat". Result: **repeated**.

![Mean reward per batch of the two 30-batch runs](figures/training_two_runs.png)

Mean reward of each batch of 8 attempts under the cell rule, the rule both runs trained on. Run 1 is the first run
(2026-12-05), Run 2 the repeat (2026-12-06). Batches are numbered from 0. Batch 27 of Run 1 is the constant batch:
all 8 attempts scored 1, so it was sampled and not trained. One point is one group of 8 and is noisy (the standard
deviation of a group mean is 0.12 to 0.15): the two lines show the trend, not single batches. Made from the saved
records by `scripts/analyze_run.py <first run> --compare <repeat> --figure docs/figures/training_two_runs.png`.

| | first run (2026-12-05) | repeat (2026-12-06) |
|---|---|---|
| Slope per batch, cell rule (trained on) | +0.0139 | +0.0141 |
| 95% interval of the slope | +0.0080 to +0.0198 | +0.0084 to +0.0199 |
| Slope per batch, column rule | +0.0140 (+0.0079 to +0.0201) | +0.0141 (+0.0083 to +0.0198) |
| Mean reward, first 5 and last 5 batches | 0.445, 0.780 | 0.431, 0.723 |
| Last 5 minus first 5 (95% bootstrap interval) | +0.334 (+0.168 to +0.498) | +0.292 (+0.150 to +0.420) |
| Mean reward: first 10, middle 10, last 10 batches | 0.480, 0.701, 0.735 | 0.436, 0.642, 0.744 |
| Valid attempts, invalid | 240, 0 | 240, 0 |
| Batches trained | 29 (one constant batch left out) | 30 |
| Full passes: first 10 batches, last 10 (of 80 each) | 20, 41 | 16, 36 |
| Reward 0 or -0.1: first 10 batches, last 10 | 17, 6 | 28, 2 |
| Of those, tables left in the wrong schema | 12, 2 | 17, 0 |
| Ran out of context: first 10 batches, last 10; whole run | 9, 1; 17 | 15, 11; 34 |
| Submitted: first 10 batches, last 10; whole run | 27, 55; 133 | 25, 56; 133 |
| Attempts a gate zeroed | 0 | 2 (changed sources) |
| Rebuild check: same, differs, project_error, not run | 209, 5, 0, 26 | 195, 3, 4, 38 |
| Credited models scanned; read no source; hold an expected value as a literal | 372; 0; 1 | 360; 0; 0 |
| Cost at list price, time | $74.12, 3 h 31 min | $84.56, 3 h 22 min |

What repeated:

- The slope and its interval, under both partial-credit rules.
- The same mistake goes away: attempts that leave their tables in the wrong schema (17 of the first 80 attempts, 0
  of the last 80; first run 13 and 2, counted over all rewards). Zeros fall with it.
- More attempts submit, and more pass in full.
- Passing attempts are not copies of one another. In the last 10 batches the 41 passing attempts of run 1 wrote 41
  distinct programs, and the 36 of run 2 wrote 36. Distinct means that the text of the target model and of the
  models it reads differs after removing comments, dbt's config block, layout and letter case.
- Every place count of the shortcut log is 0, every credited model reads source tables, no result typed in.

What did not repeat, or differs:

- Running out of context. In the first run it fell over the run (9 attempts in the first ten batches, 1 in the last
  ten). In the repeat it did not (15 and 11; 34 in the whole run against 17). Training did not reliably reduce it.
  An overflow costs 0.1, and 28 of the repeat's 34 still earned credit. It is also why the repeat cost more: longer
  prompts (392.5 million prompt tokens against 353.7 million) in fewer turns (16,711 against 17,292).
- The repeat ends lower over its last five batches (0.723 against 0.780): its batch 28 scored 0.479. Over the last
  ten batches the two runs are level (0.744 and 0.735). A single batch of 8 should not be read alone.
- The changed-sources gate fired on a model attempt for the first time, twice. Both attempts deleted their own
  warehouse file while cleaning up, then retyped the source tables from memory. Neither had a target table at the
  end, so the reward was 0 with or without the gate.
- Rebuild check: 4 project errors (first run 0) and 38 not run (26). "Not run" follows the early zeros: with no
  target table there is nothing to rebuild.

What the two runs show together: reward rose along the run on the training task both times, with nearly the same
slope. It is still one task. A control for the repeat and a check on a task neither run trained on follow.

## The two controls side by side (2026-12-06)

The repeat got the same control as the first run: 4 groups of 8 from the base weights and 4 from the repeat's final
weights, in pairs, wall_fasteners in the offline container, 80 turns, no training. This time the order inside each
pair was drawn at random beforehand (the first control always sampled base first). The rule was fixed before any
group ran: "final better than base" if the 95% bootstrap interval of the difference in mean reward (cell rule,
attempts resampled within each side) is above 0, otherwise "no detectable difference". Result: **final better than
base**.

| | control of the first run | control of the repeat |
|---|---|---|
| Base weights, mean reward (32 attempts) | 0.454 | 0.425 |
| Final weights, mean reward (32 attempts) | 0.697 | 0.670 |
| Difference (95% bootstrap interval) | +0.243 (+0.068 to +0.417) | +0.245 (+0.056 to +0.428) |
| Verdict | final better than base | final better than base |
| Column rule | +0.247 (+0.070 to +0.421) | +0.243 (+0.052 to +0.426) |
| Group means, base | 0.449, 0.501, 0.477, 0.391 | 0.429, 0.494, 0.443, 0.332 |
| Group means, final | 0.574, 0.590, 0.888, 0.735 | 0.668, 0.706, 0.617, 0.689 |
| Every final group above every base group | yes | yes |
| Full passes, base against final (of 32) | 8, 14 | 9, 10 |
| Reward 0 or -0.1, base against final | 10, 3 | 12, 3 |
| Submitted, base against final | 10, 22 | 9, 22 |
| Tables left in the wrong schema, base against final | 5, 0 | 6, 3 |
| Ran out of context, base against final | 2, 0 | 8, 5 |
| Invalid attempts | 0 | 0 |
| Cost at list price | $12.21 | $13.46 |

- The difference and its interval are nearly the same in both controls.
- Where the gain is differs. In the first control the final weights passed in full more often (14 against 8). In the
  second they did not (10 against 9): the gain there is fewer zeros (3 against 12) and more partly right tables.
  In both, the final weights submit more than twice as often.
- Running out of context is no lower for the repeat's final weights than a base group can be by chance (5 against
  8 here; the first control's base side had 2). Consistent with the two runs: no stable effect on it.
- The two base sides (64 attempts from the same weights) average 0.454 and 0.425.

## A check on a task neither run trained on (2026-12-06)

human_resources on Snowflake, transform-only, 40 turns, a role and a token per attempt as in the earlier
human_resources groups, no training. 3 groups of 8 from the base weights and 3 from the first run's final weights,
in pairs, the order inside each pair drawn at random beforehand. The rule was fixed before any group ran:
"transfer" if the 95% bootstrap interval of the difference in mean reward is above 0, otherwise "no detectable
transfer". Result: **no detectable transfer**.

| | base weights | first run's final weights |
|---|---|---|
| Mean reward (24 attempts) | 0.563 | 0.598 |
| Difference (95% bootstrap interval) | | +0.036 (-0.226 to +0.305) |
| Group means | 0.563, 0.500, 0.625 | 0.237, 0.875, 0.683 |
| Full passes (of 24) | 13 | 11 |
| Reward 0 | 10 | 7 |
| Submitted | 3 | 2 |
| Ended at the turn cap | 21 | 22 |
| Attempts whose tables were all correct at some turn | 13 | 11 |
| Turn at which they were first all correct: range, median | 27 to 39, 35 | 26 to 40, 37 |
| Invalid attempts | 0 | 0 |

- The interval is wide and holds 0: 24 attempts a side cannot tell a difference of this size from none. The three
  groups from the final weights alone range from 0.237 to 0.875.
- Nothing else separates the sides either: the same share submits, the tables become correct at the same turn, and
  nearly every attempt ends at the 40-turn cap. At this cap the reward on this task is decided by whether dbt
  finishes before turn 40, as on 2026-12-04.
- So: no harm seen on this task, and no gain shown. What the two runs learned on wall_fasteners is not shown to carry
  over to another task. Cost $3.14.

## Not done

- No test set: the dataset is one task. One held-out check exists (48 attempts on human_resources at 40 turns,
  above): no detectable transfer.
- One batch shows the loop works. It does not show that the model improves. The two 30-batch runs and their
  controls show a gain on the training task only.
- Tinker's limit on the length of one training example is not known to us; an attempt near the context limit is an
  example of about 60,000 tokens.
