# Training: one command, tinker-cookbook's loop

```bash
python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40 --dry-run   # no Tinker call, no cost
python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40             # costs money
```

One batch is one RL step: a group of attempts at the task with the current weights, each graded by execution; the
rewards centered within the group; one optimizer step on Tinker; new weights for the next batch.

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
| Task, mode | human_resources, transform-only | decided |
| Isolation | per_attempt for our runs (`--isolation shared` on a stock setup) | `docs/isolation.md` |
| Model | Qwen/Qwen3.6-35B-A3B, thinking off (`qwen3_5_disable_thinking`) | model screen, `docs/findings.md` |
| Group size, groups per batch | 8, 1 | decided |
| Loss | `importance_sampling` | cookbook default |
| LoRA rank | 32 | cookbook default |
| Learning rate | 1e-5 | the cookbook's harbor_rl recipe (`Config` has no default) |
| Adam | beta1 0.9, beta2 0.95, eps 1e-8 | fixed inside the cookbook's train step |
| Temperature, tokens per turn | 1.0, 4096 | cookbook default; our turn limit |
| Rollout errors | fail fast | cookbook default for this model |
| `save_every` | 1 (cookbook default 20) | ours: every batch leaves a sampler path |
| Turn cap, number of batches | `--max-turns`, `--batches` | arguments |

Fail fast means an attempt our side could not grade (status invalid) stops the run. The records are still written
and every attempt is still freed.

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

On the 8 saved attempts of 2026-12-03 every reply that could be checked (268 of 320; the others held a redacted
token) came back with exactly its sampled length, so one example per attempt is what we expect. It is not yet
verified on sampled tokens. Therefore:

- each attempt's record has `training_examples` and `training_tokens`, computed with the loop's own function;
- `--max-training-dollars` (default 2.00 per group, at list price) stops the run before the training step if a
  group's examples would cost more. The batch is then recorded as sampled and graded, not trained.

## Redaction

Attempts are given real secrets (their own Snowflake token, in full mode the Airbyte password) and models print
them: in the saved group of 8, 52 of 320 replies quoted the attempt's token. The loop exports sampled text (rollout
summaries, an HTML view, its log). So:

- every log record has known secret values replaced before any handler sees it (console and `logs.log`);
- the loop's full-text dump of sampled attempts is replaced by one line unless `--print-rollouts` is given;
- every file under `<out>` has known secret values replaced when a batch's record is written and at the end.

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

## Not done

- No held-out evaluation and no test set: the dataset is one task.
- One batch shows the loop works. It does not show that the model improves.
- Tinker's limit on the length of one training example is not known to us; an attempt near the context limit is an
  example of about 60,000 tokens.
