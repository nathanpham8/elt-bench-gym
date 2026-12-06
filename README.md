# elt-bench-gym

An RLVR environment for [ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench), for training with Tinker.
An attempt builds a data pipeline. We grade the warehouse it leaves behind by running ELT-Bench's own comparator
on it, and turn that into a reward between 0 and 1.

Status: the grader, the reward, the credential-free local test, model attempts on Snowflake (transform-only and
full) and the training command work. The training command has run on Tinker (2026-12-04): RL steps with
execution-derived rewards on an official task. `docs/training.md` has the runs and says what they do and do not
show: the loop works; nothing is claimed about learning.

## Local test (no credentials)

It needs Python 3.11, git, and internet once: to clone ELT-Bench and install packages. Docker mode needs Docker and
builds one small image the first time (`docker/attempt.Dockerfile`, about a minute). No account or credential of any
kind.

```bash
bash scripts/setup/clone_elt_bench.sh          # ELT-Bench at commit 3b068d5, into third_party/
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-local.txt
.venv/bin/python -m pytest tests               # plain processes, 3 to 4 minutes
.venv/bin/python -m pytest tests --docker      # the same with each attempt in a container, 3 to 5 minutes
.venv/bin/python -m elt_rlvr.local_run         # the score table only
```

No `python3.11` on the machine (Ubuntu 24.04 ships 3.12)? With [uv](https://docs.astral.sh/uv/), replace the second
line by `uv venv --python 3.11 .venv && uv pip install -p .venv -r requirements-local.txt`. The rest is the same.

Tests that need credentials, Docker mode or tinker-cookbook skip themselves: expect about 110 passed and 65
skipped, and with `--docker` about 120 passed and 55 skipped.

What each mode proves:

- **Default (plain processes):** the grading and the scores. Each scripted attempt gets its own copy of the
  warehouse, runs `dbt run`, and earns the score worked out by hand in advance. The attempt runs as an ordinary
  process, so this mode does not keep it away from anything on the machine.
- **`--docker`:** also the isolation. Each attempt runs in a container with no network that sees only its workspace
  and its warehouse file. A probe inside the container finds no answer key, no repository and no network.
  `tests/test_sandbox_offline.py` runs the same secrecy checks on the long-lived container a model attempt gets
  (`--kind local_container`): no network interface but loopback, task files read-only, and no line of the answer
  key or the solution anywhere inside.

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
  A second setting, off by default (`cell_credit`), counts a column by its cells instead of all-or-nothing: the
  share of matching cells, less what one constant guess of the most common expected value gets, and only when the
  row count and the key columns match (with a wrong key column the column rule applies). Every report saves the
  reward under both rules (`reward_by_rule`); `scripts/compare_credit.py` compares them on saved results.
- `elt_rlvr/episode.py` runs one attempt end to end: health check, new area, fingerprint the sources, run, stop every
  process, grade, rebuild check, save, delete the area.

An attempt is invalid, and left out of training, only when the failure cannot have been caused by the attempt: the
warehouse was unreachable, or our own code failed before reading anything the attempt wrote. Such a step is retried
once. Anything the attempt could have caused scores 0.

Each attempt's report is saved as `runs/<attempt id>/report.json`, with one line per attempt in `runs/run_log.jsonl`.
The reports hold raw counts, so `elt_rlvr.reward.recompute(runs, RewardSettings(...))` gives the rewards under other
settings without rerunning anything.

## Snowflake attempts and the model loop (credentialed)

Needs a stock ELT-Bench setup, on the machine where its services run:

- ELT-Bench checked out at 3b068d5 with its Snowflake setup done, `setup/destination/snowflake_credential.json`
  filled in, its source services and Airbyte running, and `inputs/` generated (its `setup/elt_setup.sh`);
- its ground truth, downloaded into the checkout:
  `hf download tttjjj/elt_bench --repo-type dataset --include "gt_snowflake/**" --local-dir "$ELT_BENCH_DIR/ground_truth"`
  (or point `ELT_GT_DIR` at a `gt_snowflake` folder elsewhere);
- Docker, and `sudo` without a password: ELT-Bench's network guard installs firewall rules in each container;
- for a model attempt, a Tinker key: `TINKER_API_KEY` in the environment, or in a file `.env` in this folder.

Nothing else is needed in Snowflake for the default mode (`isolation = shared`).

```bash
export ELT_BENCH_DIR=/path/to/ELT-Bench        # the checkout described above
# the task image: ELT-Bench's own Dockerfiles, unchanged
docker build -t elt-swe "$ELT_BENCH_DIR/agents/SWE-agent/docker/elt-swe"
docker build --build-arg BASE_IMAGE=elt-swe -f "$ELT_BENCH_DIR/agents/common/offline-deps.Dockerfile" \
  -t elt-swe:restricted "$ELT_BENCH_DIR/agents/common"
python3.11 -m venv .venv-tinker && .venv-tinker/bin/pip install -r requirements-tinker.txt
# once per task, for transform-only attempts: a template made from a database that passed ELT-Bench's Stage 1
.venv-tinker/bin/python scripts/setup/make_snowflake_template.py human_resources --from <database>
.venv-tinker/bin/python scripts/run_rollout.py --task human_resources --dry-run   # the exact prompt, no sampling
.venv-tinker/bin/python scripts/run_rollout.py --task human_resources             # one model attempt: costs money
.venv-tinker/bin/python -m pytest tests                                  # everything, about 50 minutes
```

With uv instead of `python3.11`: `uv venv --python 3.11 .venv-tinker && uv pip install -p .venv-tinker
--index-strategy unsafe-best-match -r requirements-tinker.txt` (the flag makes uv pick versions across the two
package indexes the way pip does; without it the install fails on `certifi`).

The dry run starts a real attempt (its own database, its container, the network guard), prints the first prompt
and frees everything. The model attempt (transform-only, 40 turns) costs $0.05 to $0.08 at Tinker's list prices; it
prints the token counts per turn and leaves `runs/<attempt id>/report.json` (with the reward), `transcript.json`
and `usage.json`. At 40 turns an attempt often reaches the turn cap before its tables exist and scores 0; with
`--max-turns 80` all 8 attempts of one group finished and scored 1, at about $0.16 each. Add `--mode full` for the
full pipeline (Airbyte too; about $0.30 at 100 turns).

If the Snowflake account refuses password logins for service users (newer accounts do), the stock password in the
task's `config.yaml` cannot log in. Put a token for the agent user in the environment and name it:
`export SNOWFLAKE_AGENT_PAT=...` and add `--agent-password-key SNOWFLAKE_AGENT_PAT` (`docs/isolation.md`).

What was tested of the stock password login. Our own account refuses passwords, so the default mode with the stock
passwords has never run against a live account. Tested without one (`tests/test_stock_password_login.py`): the
Snowflake connector is replaced by a stand-in account that accepts only a user name with its password, and shared
mode is walked from the two stock credential files (the grader login in `snowflake_credential.json`, the agent
login with the stock password in the task's `config.yaml`) through ELT-Bench's own `prepare_destination`, the
attempt's own login, sealing, grading and the drop, to a graded attempt with reward 1. No step sends a key pair, a
token or a role statement. Tested live (`tests/test_shared_mode.py`): the same path on our account with a token
typed into the password field. Not tested anywhere: that a real password account answers the same statements the
same way, and Airbyte and dbt logging in with the stock password.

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
reward 0. Full mode needs Airbyte and ELT-Bench's source services running (`scripts/up.sh`).

## Training (costs money)

```bash
.venv-tinker/bin/python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40 --dry-run  # no cost
.venv-tinker/bin/python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40
```

One batch is one RL step with tinker-cookbook's own loop (`tinker_cookbook.rl.train.main`, unchanged): a group of 8
attempts at human_resources with the current weights, each graded by execution, rewards centered within the group,
one optimizer step on Tinker. Ours are the dataset builder, a record of every batch (rewards, advantages,
constant-reward and dropped groups, training metrics, sampler path before and after, every attempt's report),
redaction of what the loop exports, and a spending guard before the training step. `docs/training.md` has the
settings, what a run leaves, and what the first runs on Tinker showed. `--isolation per_attempt` is the default
here; pass `--isolation shared` on a stock ELT-Bench setup.

The same step with no warehouse account, only a Tinker key and Docker: the local task, each attempt in its own
container with no network.

```bash
.venv-tinker/bin/python scripts/train.py --out <folder outside git> --kind local_container --task wall_fasteners \
  --batches 1 --max-turns 80
```

`tests/test_train_loop.py` runs the same code without Tinker (a scripted policy in place of the sampler, a stand-in
in place of the trainer), on the local task without credentials and on human_resources with them. The same stand-in
runs from the command line: add `--stand-in` to a wall_fasteners command and the whole loop runs with written
replies, no Tinker call and no cost, to check a launch command before paying for it.

Settings for a longer run (`docs/training.md`): `--save-every N` (a kept checkpoint every N batches, and the state
after every batch so `--resume` starts from the last trained batch), `--cell-credit` (train on the cell rule),
`--skip-constant-groups` (no training pass for a group whose attempts all got the same reward),
`--stop-after-solved-batches N`, `--max-run-dollars`.

## Reports

```bash
.venv/bin/python scripts/audit_table.py                      # scripted attempts: the official verdict beside our reward
.venv/bin/python scripts/sensitivity_table.py <run folders>  # saved reports rescored under other reward settings
```

`audit_table.py` runs each scripted attempt once and asks both judges about the state it leaves: ELT-Bench's rules
(for the Snowflake cases its two official commands, unchanged) and our reward. The local cases need no credentials;
`--snowflake --out <folder outside git>` adds the cases on human_resources. `sensitivity_table.py` rescores every
saved `report.json` under the candidate weights, overflow penalty and bypass gate, and reports the share of groups
whose rewards are not all equal and whether the ranking of attempts changes.

## Repository layout

- `elt_rlvr/`: the environment
- `tasks/wall_fasteners/`: the local task. `scripts/checks/` holds its checks (see its README).
- `tests/`: unit tests and the local integration test
- `docker/attempt.Dockerfile`, `requirements-attempt.txt`: the image for local attempts (dbt and DuckDB, no network)
- `scripts/`: `run_rollout.py` (one model attempt), `run_group.py` (a group; `--model-path` samples from saved
  weights), `train.py` (training), `analyze_run.py` (a finished run: slope of reward on batch number with a fixed
  rule, per-batch table, plot), `audit_table.py`, `sensitivity_table.py`, `compare_credit.py`, `rebuild_saved.py`
  (the rebuild check again on saved attempts), `reward_evidence.py`
- `scripts/setup/`: setup for the full benchmark (Snowflake, Airbyte). `scripts/up.sh` brings the machine back after a restart.
- `docs/design.md`: design decisions. `docs/findings.md`: what we expected, what we saw, what we changed.
  `docs/isolation.md`: the two isolation modes and what each needs. `docs/training.md`: the training command.

ELT-Bench is licensed CC BY-SA 4.0. It is cloned at setup rather than copied into this repository.
