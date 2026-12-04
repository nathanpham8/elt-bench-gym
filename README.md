# elt-bench-gym

An RLVR environment for [ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench), for training with Tinker.
An attempt builds a data pipeline. We grade the warehouse it leaves behind by running ELT-Bench's own comparator
on it, and turn that into a reward between 0 and 1.

Status: the grader, the reward, the credential-free local test, model attempts on Snowflake (transform-only and
full) and the training command work. The training command has run end to end with Tinker's service replaced by a
scripted stand-in; see `docs/training.md` for what has and has not been run on Tinker.

## Local test (no credentials)

It needs Python 3.11, git, and internet once: to clone ELT-Bench and install packages. Docker mode also downloads one
image. No account or credential of any kind.

```bash
bash scripts/setup/clone_elt_bench.sh          # ELT-Bench at commit 3b068d5, into third_party/
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-local.txt
.venv/bin/python -m pytest tests               # plain processes, about 1.5 minutes
.venv/bin/python -m pytest tests --docker      # each attempt in a container, about 2 minutes more
.venv/bin/python -m elt_rlvr.local_run         # the score table only
```

What each mode proves:

- **Default (plain processes):** the grading and the scores. Each scripted attempt gets its own copy of the
  warehouse, runs `dbt run`, and earns the score worked out by hand in advance. The attempt runs as an ordinary
  process, so this mode does not keep it away from anything on the machine.
- **`--docker`:** also the isolation. Each attempt runs in a container with no network that sees only its workspace
  and its warehouse file. A probe inside the container finds no answer key, no repository and no network.

The test runs on `tasks/wall_fasteners`, a small task we wrote ourselves in ELT-Bench's file format. All its names and
numbers are invented. No official task's solution is in this repository.

## Scripted attempts

| attempt | what it does | reward (transform-only) |
|---|---|---|
| oracle | the reference solution | 1 |
| broken | forgets that a discontinued specified fastener makes a requirement open | 0.2857 |
| copy_only | copies source tables under the target names | 0.0357 |
| constants | right keys, every other column 0 or NULL | 0 |
| do_nothing | nothing | 0 |
| tamper_source | the oracle, plus one change to a source table | 0 |
| answer_key_view | a view that reads the answer key file | 0 |

## How grading works

`loader -> Task -> destination.create -> attempt -> grader -> report -> reward`

- `elt_rlvr/tasks.py` reads a task. What the attempt may see comes from an allow-list. The answer key is read in one
  place only.
- `elt_rlvr/destinations/` holds one class per warehouse behind one interface (`base.py`): DuckDB now, Snowflake in
  build step 3. Every read of an attempt's DuckDB file goes through a copy that cannot open any other file, because a
  view left in the warehouse runs inside the grader when the grader reads it.
- `elt_rlvr/grader.py` compares each table with ELT-Bench's `check_corretness`, after `sort_by_keys`, both sides read
  through a CSV as text, as the official evaluator does. It refuses a different version of that file.
- `elt_rlvr/reward.py` and `elt_rlvr/settings.py` hold the formula and its numbers. Per table: 1 for a full match.
  With the right row count, 0.5 times the share of creditable columns that match. Otherwise 0. A key column, or a
  column that all-0 or all-NULL would match, is not creditable. A changed or missing source table makes the reward 0.
- `elt_rlvr/episode.py` runs one attempt end to end: health check, new area, fingerprint the sources, run, stop every
  process, grade, rebuild check, save, delete the area.

An attempt is invalid, and left out of training, only when the failure cannot have been caused by the attempt: the
warehouse was unreachable, or our own code failed before reading anything the attempt wrote. Such a step is retried
once. Anything the attempt could have caused scores 0.

Each attempt's report is saved as `runs/<attempt id>/report.json`, with one line per attempt in `runs/run_log.jsonl`.
The reports hold raw counts, so `elt_rlvr.reward.recompute(runs, RewardSettings(...))` gives the rewards under other
settings without rerunning anything.

## Snowflake attempts and the model loop (credentialed)

Needs a stock ELT-Bench setup: its Snowflake setup done and `setup/destination/snowflake_credential.json` filled in,
its services running, and `ELT_BENCH_DIR` pointing at the ELT-Bench checkout with its generated `inputs/` and
downloaded ground truth. Nothing else is needed in Snowflake for the default mode (`isolation = shared`).

```bash
# the task image: ELT-Bench's own Dockerfiles, unchanged
docker build -t elt-swe third_party/ELT-Bench/agents/SWE-agent/docker/elt-swe
docker build --build-arg BASE_IMAGE=elt-swe -f third_party/ELT-Bench/agents/common/offline-deps.Dockerfile \
  -t elt-swe:restricted third_party/ELT-Bench/agents/common
python3.11 -m venv .venv-tinker && .venv-tinker/bin/pip install -r requirements-tinker.txt
.venv-tinker/bin/python -m pytest tests                                  # everything, about 45 minutes
.venv-tinker/bin/python scripts/run_rollout.py --task human_resources --dry-run   # the exact prompt, no sampling
```

Each attempt gets its own Snowflake database and its own container: ELT-Bench's task image behind ELT-Bench's
network guard, which lets it reach Snowflake (and in full mode Airbyte and the task's sources) and nothing else. The
model loop is tinker-cookbook's tool-using environment with ELT-Bench's prompts (`docs/prompt_changes.md` lists the
five changes).

Isolation is a setting (`--isolation`, `docs/isolation.md`):

- `shared` (default): exactly the logins stock ELT-Bench uses, the agent login from the task's `config.yaml` and the
  grader login from `snowflake_credential.json`. No role, token or key pair is made. It prints a notice that attempts
  are not isolated from each other: they share one agent login, so one attempt can reach another's database.
- `per_attempt`: a role and a one-day token per attempt, limited to its own database. Needs a one-time ACCOUNTADMIN
  block and a key pair for the grader. Asked for without them, it fails with a message that names the setting.

Every report records the mode. The grader, the gates and the cheat-attempt log run in both. The tests named
`test_shared_mode.py` run the default mode end to end; the Snowflake contract and sandbox tests run `per_attempt`.

Two modes. Transform-only: the source tables are already loaded (a clone of a template), and the reward is the
transformation score. Full: the attempt also configures Airbyte with Terraform and runs the syncs; the reward is
0.3 x load + 0.7 x transform. The load score is the share of source tables that are identical to ELT-Bench's stored
reference and were loaded by Airbyte. Changing a source, touching someone else's Airbyte resources, pointing Airbyte
at a source the task does not list, forging Airbyte's columns, or loading a source table without Airbyte makes the
reward 0. Full mode needs Airbyte and
ELT-Bench's source services running (`scripts/up.sh`).

## Training (credentialed, costs money)

```bash
.venv-tinker/bin/python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40 --dry-run  # no cost
.venv-tinker/bin/python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40
```

One batch is one RL step with tinker-cookbook's own loop (`tinker_cookbook.rl.train.main`, unchanged): a group of 8
attempts at human_resources with the current weights, each graded by execution, rewards centered within the group,
one optimizer step on Tinker. Ours are the dataset builder, a record of every batch (rewards, advantages,
constant-reward and dropped groups, training metrics, sampler path before and after, every attempt's report),
redaction of what the loop exports, and a spending guard before the training step. `docs/training.md` has the
settings and what a run leaves. `--isolation per_attempt` is the default here; pass `--isolation shared` on a stock
ELT-Bench setup.

`tests/test_train_loop.py` runs the same code without Tinker (a scripted policy in place of the sampler, a stand-in
in place of the trainer), on the local task without credentials and on human_resources with them.

## Repository layout

- `elt_rlvr/`: the environment
- `tasks/wall_fasteners/`: the local task. `scripts/checks/` holds its checks (see its README).
- `tests/`: unit tests and the local integration test
- `docker/attempt.Dockerfile`, `requirements-attempt.txt`: the attempt sandbox
- `scripts/setup/`: setup for the full benchmark (Snowflake, Airbyte). `scripts/up.sh` brings the machine back after a restart.
- `docs/design.md`: design decisions. `docs/findings.md`: what we expected, what we saw, what we changed.
  `docs/isolation.md`: the two isolation modes and what each needs. `docs/training.md`: the training command.

ELT-Bench is licensed CC BY-SA 4.0. It is cloned at setup rather than copied into this repository.
