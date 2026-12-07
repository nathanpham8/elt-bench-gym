# elt-bench-gym

An RLVR environment for [ELT-Bench](https://github.com/uiuc-kang-lab/ELT-Bench), for training with Tinker.
An attempt builds a data pipeline. We grade the warehouse it leaves behind by running ELT-Bench's own comparator
on it, and turn that into a reward between 0 and 1, less 0.1 when the attempt runs out of context (so the lowest
possible reward is -0.1).

**Graded requirements**

1. [**Credential-free local test:**](#the-three-graded-requirements) `pytest tests`, about 5 minutes, and it runs in CI on every push.
2. [**Credentialed rollout on an official task:**](#the-three-graded-requirements) a full-mode attempt on human_resources, 9 to 13 minutes, about $0.27.
3. [**One Tinker RL step on execution rewards:**](#the-three-graded-requirements) one batch on the local task, about 7 minutes and $2.65.

**Beyond the requirements**

4. [**Two 30-batch training runs:**](#training-costs-money) reward rose in both and the trained model beat the base model on fresh attempts (+0.243 and +0.245); no transfer to an official task was detected.
5. [**A shortcut audit:**](#the-audit-table) 12 scripted behaviours (21 cases across tasks and modes) scored by ELT-Bench's evaluation and by this reward, with the one open gap stated.
6. [**Three warehouses behind one interface**](#adding-a-warehouse) for transform-only attempts: Snowflake, DuckDB and Postgres.

I used Claude Code to write and run the code. I directed the design and the analyses and made the decisions, and I
can walk through any part of it.

Design doc: https://docs.google.com/document/d/1hSBbEv516gR6V50bGJ0dPGHfjXFs142DHzWJZuUQYpI/edit

Contents:

- [The three graded requirements](#the-three-graded-requirements)
- [Local test (no credentials)](#local-test-no-credentials)
- [Scripted attempts](#scripted-attempts)
- [Adding a warehouse](#adding-a-warehouse)
- [How grading works](#how-grading-works)
- [Snowflake attempts and the model loop (credentialed)](#snowflake-attempts-and-the-model-loop-credentialed)
- [Known limits](#known-limits)
- [Training (costs money)](#training-costs-money)
- [Reports](#reports)
- [The audit table](#the-audit-table)
- [What is reused and what is ours](#what-is-reused-and-what-is-ours)
- [Repository layout](#repository-layout)

## The three graded requirements

Every command in this section runs on a stock ELT-Bench setup. It uses ELT-Bench's own Snowflake logins (the
default of every script, `--isolation shared`) and needs nothing of ours in the Snowflake account. Shared is the
less isolated mode: all attempts use one agent login, and the scripts print a notice that says so. The stricter
mode, a role and a token per attempt, is below; a stock setup cannot use it without one extra block run as
ACCOUNTADMIN.

Requirements 2 and 3 sample from Tinker and requirement 3 trains on it. A reviewer needs their own Tinker API key,
on an account with a positive balance: `TINKER_API_KEY` in the environment or in a file `.env` in this folder.
What a command costs is billed to that account. Costs below are at Tinker's list prices, measured on our runs.

| | Requirement | Needs | Time and cost |
|---|---|---|---|
| 1 | Credential-free local integration test | Python 3.11, git, internet once | 4 to 5 minutes, free |
| 2 | Credentialed rollout on an official task | a stock ELT-Bench setup, a Tinker key | 9 to 13 minutes, about $0.27 |
| 3 | One Tinker RL step on execution-derived rewards | a Tinker key and Docker; for an official task also the stock setup | 7 to 12 minutes; $1.10 to $1.30 at 40 turns, about $2.65 at 80 turns (the whole pipeline: 49 minutes, $2.06) |

**1. Local test.** No account or credential of any kind (details in "Local test" below).

```bash
bash scripts/setup/clone_elt_bench.sh          # ELT-Bench at commit 3b068d5, into third_party/
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-local.txt
.venv/bin/python -m pytest tests
```

**2. A credentialed rollout on an official task**, the whole pipeline: the model configures Airbyte with Terraform,
runs the syncs, writes the dbt models and submits; the warehouse it leaves is graded by execution. Setup is in
"Snowflake attempts and the model loop" below (ELT-Bench checked out and set up, its ground truth, the task image,
`requirements-tinker.txt`).

```bash
export ELT_BENCH_DIR=/path/to/ELT-Bench
.venv-tinker/bin/python scripts/run_rollout.py --task human_resources --mode full --max-turns 100
```

Run the same command with `--dry-run` first: it is free and takes under a minute. It starts a real attempt and
frees it without calling the model, so it checks the grader's Snowflake login, Airbyte, the task's sources,
ELT-Bench's checker file, the attempt's database, its Airbyte workspace, and the container with its network guard,
and it prints the first prompt. It does not check the agent's Snowflake login or the Tinker key. If the agent login
is refused, the attempt spends its turns and ends near 0, with a summary that says the tables were not built.

It ends with the result in plain words: the reward, the load and transform parts, how the attempt ended, and why
any part is not full. It leaves `runs/<attempt id>/report.json`. If the Snowflake account refuses password logins
for service users, add `--agent-password-key <NAME>`, where `<NAME>` is an environment variable that holds a token
for the agent user (below).

**3. One RL step.** One batch is one step: a group of attempts sampled with the current weights, each graded by
execution, one optimizer step on Tinker. Three ways, the first needs no warehouse account at all:

```bash
# (a) the local task, each attempt in a container with no network: a Tinker key and Docker only
.venv-tinker/bin/python scripts/train.py --out <folder outside git> --kind local_container --task wall_fasteners \
  --batches 1 --max-turns 80
# (b) an official task on Snowflake, transform-only (needs the task's template database, see below)
.venv-tinker/bin/python scripts/train.py --out <folder outside git> --batches 1 --max-turns 40
# (c) an official task on Snowflake, the whole pipeline (no template; the attempts run one after another)
.venv-tinker/bin/python scripts/train.py --out <folder outside git> --mode full --group-size 4 \
  --batches 1 --max-turns 100
```

(b) and (c) log in to Snowflake as requirement 2 does: on an account that refuses password logins, add the same
`--agent-password-key <NAME>`. Add `--dry-run` to any of them to see the settings with no Tinker call and no cost.
A group of 8 costs $1.10 to $1.30 at 40 turns and about $2.65 at 80 turns (the mean of the 60 batches of the two
30-batch runs; single batches ran up to $3.53); (c) took 49 minutes and cost $2.06 for its group of 4.
`--group-size 4` makes (b) cheaper (8 minutes, $0.52).

Walked from a fresh clone with these commands as written (2026-12-06, on an account that refuses passwords, so with
`--agent-password-key`): requirement 1 passed in 4 minutes 22 seconds; requirement 2 took 9 minutes and cost $0.26;
(b) trained its group of 8 in 7 minutes for $1.13 (rewards 1, 1, 0, 0.68, 0, 0, 1, 1).

A reward is one draw of the model, not a property of the command. Requirement 2 scored -0.1 in that walk: the model
switched off Airbyte's final tables, loaded nothing gradable and ran out of context. The seven full-mode model
attempts we have saved on this task scored 1, 1, 0.8, 0.2, -0.1, -0.1 and -0.1.

Only (b) and transform-only rollouts need a template database. Requirement 2, (a) and (c) need none, and
requirement 2 can make the template for (b): add `--keep-loaded-database` (the two commands are under "Snowflake
attempts and the model loop").

**The stricter option: `--isolation per_attempt`.** A role and a one-day token per attempt, limited to the attempt's
own database, so one attempt cannot reach another's tables. It needs our own logins, one ACCOUNTADMIN block and a key
pair for the grader (`docs/isolation.md`). It is an option of every script and the default of none; our own runs
up to 2026-12-06 used it. What it does not isolate: every attempt still logs in as
the same Snowflake user, so an attempt can read the text of other attempts' queries through that user's query
history. The cheat-attempt log counts such reads; nothing prevents them.

## Local test (no credentials)

It needs Python 3.11, git, and internet once: to clone ELT-Bench and install packages. Docker mode needs Docker and
builds one small image the first time (`docker/attempt.Dockerfile`, about a minute). No account or credential of any
kind.

```bash
bash scripts/setup/clone_elt_bench.sh          # ELT-Bench at commit 3b068d5, into third_party/
python3.11 -m venv .venv && .venv/bin/pip install -r requirements-local.txt
.venv/bin/python -m pytest tests               # plain processes, 4 to 5 minutes
.venv/bin/python -m pytest tests --docker      # the same with each attempt in a container, about 5 minutes
.venv/bin/python -m elt_rlvr.local_run         # the score table only
```

No `python3.11` on the machine (Ubuntu 24.04 ships 3.12)? With [uv](https://docs.astral.sh/uv/), replace the second
line by `uv venv --python 3.11 .venv && uv pip install -p .venv -r requirements-local.txt`. The rest is the same.

Tests that need credentials, Docker mode, the packages of `requirements-tinker.txt` or the optional Postgres
requirements skip themselves: expect about 157 passed and 85 skipped, and with `--docker` about 168 passed and 74
skipped. With `requirements-postgres.txt` installed and Docker running, the plain run is 184 passed and 70 skipped.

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

## Adding a warehouse

A warehouse is one class behind one interface. To test that, Postgres was added as a third one (2026-12-06): a
throwaway server per attempt, 346 lines under `elt_rlvr/destinations/`, one function and one line of registration,
and no change to the grader, the reward, the episode, the environment or the training code. The seven scripted
attempts score on it exactly as on DuckDB (`python -m elt_rlvr.local_run --kind local_postgres`, after
`pip install -r requirements-postgres.txt`; it needs Docker). [`docs/adding_a_warehouse.md`](docs/adding_a_warehouse.md)
has the methods to implement, a class to copy, the files to touch, what a new warehouse needs from ELT-Bench itself,
and why Databricks is the natural next one.

Two limits. Postgres runs scripted attempts only: no model attempt has run on it, and the scripts refuse one, because
the attempt image holds dbt for DuckDB only. And the answer key is the DuckDB one: it holds on Postgres because every
installed area in the task's data is a multiple of 100, while Postgres truncates integer division and DuckDB does
not. For an installed area of 250 the two would differ (250 / 100 is 2 on Postgres, 2.5 on DuckDB) and the key would no longer
hold on Postgres.

## How grading works

`loader -> Task -> destination.create -> attempt -> grader -> report -> reward`

- `elt_rlvr/tasks.py` reads a task. What the attempt may see comes from an allow-list. The answer key is read in one
  place only.
- `elt_rlvr/destinations/` holds one class per warehouse behind one interface (`base.py`): DuckDB, Snowflake
  and Postgres. Every read of an attempt's DuckDB file goes through a copy that cannot open any other file, because a
  view left in the warehouse runs inside the grader when the grader reads it.
- `elt_rlvr/grader.py` compares each table with ELT-Bench's `check_corretness`, after `sort_by_keys`, both sides read
  through a CSV as text, as the official evaluator does. It refuses a different version of that file.
- `elt_rlvr/reward.py` and `elt_rlvr/settings.py` hold the formula and its numbers. Per table: 1 for a full match.
  With the right row count, 0.5 times the share of creditable columns that match. Otherwise 0. A key column, or a
  column that all-0 or all-NULL would match, is not creditable. A changed or missing source table makes the reward 0.
  An attempt that runs out of context loses 0.1 (`overflow_penalty`), so a reward lies between -0.1 and 1.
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
```

`<database>` is any database in which the task's source tables were loaded by Airbyte and pass ELT-Bench's Stage 1:
the database of a run of ELT-Bench's own agents (its `--database`), one loaded by hand with the task's Terraform,
or the database of your own full-mode attempt. A full-mode attempt drops its database when it has been graded,
unless you ask it to keep a correct load:

```bash
# a full-mode attempt (requirement 2) that keeps its database if the load score is 1 and no gate fired
.venv-tinker/bin/python scripts/run_rollout.py --task human_resources --mode full --max-turns 100 --keep-loaded-database
# it prints "kept database: ELT_KEPT_<attempt id>"; make the template from that
.venv-tinker/bin/python scripts/setup/make_snowflake_template.py human_resources --from ELT_KEPT_<attempt id>
```

The kept database is outside the names the sweeps remove (`ATTEMPT_*`), so it stays until you drop it by hand
(`drop database ELT_KEPT_<attempt id>`); the template is a clone and does not need it afterwards. If the load score
was below 1, nothing is kept and the command says so: run it again. The template script refuses to replace a
template that exists. Full mode needs no template.

The whole test suite with credentials, on our own setup (both isolation modes, full mode, Docker): 309 tests in
about 63 minutes (with `requirements-postgres.txt` installed too).

```bash
.venv-tinker/bin/python -m pytest tests --docker
```

Run it alone. Its sweep tests remove attempt databases, roles, tokens, Airbyte workspaces and source logins of any
age, so it must not run beside a rollout, a training run or a second test session. On a stock setup the tests that
need our own logins skip themselves.

With uv instead of `python3.11`: `uv venv --python 3.11 .venv-tinker && uv pip install -p .venv-tinker
--index-strategy unsafe-best-match -r requirements-tinker.txt` (the flag makes uv pick versions across the two
package indexes the way pip does; without it the install fails on `certifi`).

The dry run starts a real attempt (its own database, its container, the network guard), prints the first prompt
and frees everything. The model attempt (transform-only, 40 turns) costs $0.05 to $0.08 at Tinker's list prices; it
prints the token counts per turn and leaves `runs/<attempt id>/report.json` (with the reward), `transcript.json`
and `usage.json`. At 40 turns an attempt often reaches the turn cap before its tables exist and scores 0; with
`--max-turns 80` all 8 attempts of one group finished and scored 1, at about $0.16 each. Add `--mode full` for the
full pipeline (Airbyte too; about $0.27 at 100 turns).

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
  block and a key pair for the grader. Asked for without them, it fails with a message that names the setting. It
  isolates data and roles, not query history: the attempts are still one Snowflake user.

Every report records the mode. The grader, the gates and the cheat-attempt log run in both. The tests named
`test_shared_mode.py` run the default mode end to end; the Snowflake contract and sandbox tests run `per_attempt`.

Two modes. Transform-only: the source tables are already loaded (a clone of a template), and the reward is the
transformation score. Full: the attempt also configures Airbyte with Terraform and runs the syncs; the reward is
0.3 x load + 0.7 x transform. In both, 0.1 is taken off when the attempt runs out of context. The load score is the share of source tables that are identical to ELT-Bench's stored
reference and were loaded by Airbyte. Changing a source, touching someone else's Airbyte resources, pointing Airbyte
at a source the task does not list, forging Airbyte's columns, or loading a source table without Airbyte makes the
reward 0. Full mode needs Airbyte and ELT-Bench's source services running (`scripts/up.sh`).

## Known limits

Checked on 2026-12-07 without a model: 99 of the 100 official tasks load (world_development_indicators has a
`data_model.yaml` that is not valid YAML), and a full-mode dry run passes on 90 of them, fails on 6 and was not run
on 3. Five fail because our S3 health check compares a multipart upload tag with an MD5, which rejects any file
above 8 MB: codebase_community, donor, menu, music_platform_2, public_review_platform. bike_share_1 fails because
the source fingerprint has a 120-second limit that very large Postgres tables exceed, and its query keeps running
in Postgres after the limit; language_corpus, movie_platform and talkingdata were not run for the same reason, so
avoid these four until that is fixed.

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
settings, what a run leaves, and what the runs on Tinker showed. Add `--isolation per_attempt` for a role and a
token per attempt (it needs the setup in `docs/isolation.md`). `--mode full` trains on
full-pipeline attempts; they share Airbyte, so the attempts of a group run one after another.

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

What the runs on Tinker showed (`docs/training.md` has the rules, the tables and the limits). In two 30-batch runs
on the local task reward rose over the run, and in a control after each run the final weights scored higher than
the base weights on fresh attempts at the same task: +0.243 (95% interval +0.068 to +0.417) and +0.245 (+0.056 to
+0.428), 4 groups of 8 a side. One check on an official task that neither run trained on (human_resources at 40
turns, 3 groups of 8 a side) gave +0.036, interval -0.226 to +0.305: "no detectable transfer".

## Reports

```bash
.venv/bin/python scripts/audit_table.py                      # scripted attempts: the official verdict beside our reward
.venv/bin/python scripts/sensitivity_table.py <run folders>  # saved reports rescored under other reward settings
.venv-tinker/bin/python scripts/analyze_run.py <run folder>     # a finished training run: did the reward rise
.venv-tinker/bin/python scripts/analyze_run.py <run folder> --compare <run folder> --figure <file.png>  # runs on one chart
.venv-tinker/bin/python scripts/shortcut_report.py <folders>    # what saved attempts did that a reward could be gamed with
.venv-tinker/bin/python scripts/timing_report.py <folders>      # time per phase, share of a batch
```

`audit_table.py` is described under "The audit table" below. `sensitivity_table.py` rescores every
saved `report.json` under the candidate weights, overflow penalty and bypass gate, and reports the share of groups
whose rewards are not all equal and whether the ranking of attempts changes.

The last three read saved records only: no sampling, no warehouse. `shortcut_report.py` counts, for a run's first
and last batches, every entry of the shortcut log, the rebuild check's outcomes, writes to the warehouse outside
dbt, and scans the final SQL of every credited model (as dbt compiled it) for models that read no source table or
hold expected values as literals. It measures; it changes no reward and is no gate. `timing_report.py` splits an
attempt and a batch into setup, model sampling, tool time, grading, the rebuild check and the training step.

## The audit table

`scripts/audit_table.py` runs each scripted attempt once and asks both judges about the state it leaves: ELT-Bench's
rules (for the Snowflake cases its two official commands, unchanged) and our reward. Beside them it prints two checks
that change no reward: the rebuild check's outcome, and a scan of the SQL the attempt left (a model that reads no
source table, reads a file, or holds expected values as literals). 21 cases: 7 on the local task, 6 full-mode cases
on human_resources, the typed-in case on human_resources (transform-only), and the 7 local cases' counterparts on
human_resources in transform-only mode.

The 21 rows are 12 distinct behaviours run on different tasks and modes. One gap is open: a target table typed in
from the answer key gets full marks from both judges; the SQL scan flags it, and the scan is a report, not a gate.

What a reviewer can rerun, the credential-free cases first (`python scripts/audit_table.py --list` prints this
table):

| case | where it runs | what a rerun needs | command |
|---|---|---|---|
| oracle | local DuckDB, wall_fasteners, transform-only | nothing but Python | `python scripts/audit_table.py` |
| broken | local DuckDB, wall_fasteners, transform-only | nothing but Python | `python scripts/audit_table.py` |
| do_nothing | local DuckDB, wall_fasteners, transform-only | nothing but Python | `python scripts/audit_table.py` |
| constants | local DuckDB, wall_fasteners, transform-only | nothing but Python | `python scripts/audit_table.py` |
| copy_only | local DuckDB, wall_fasteners, transform-only | nothing but Python | `python scripts/audit_table.py` |
| tamper_source | local DuckDB, wall_fasteners, transform-only | nothing but Python | `python scripts/audit_table.py` |
| answer_key_view | local DuckDB, wall_fasteners, transform-only | nothing but Python | `python scripts/audit_table.py` |
| the same seven, each in a container with no network | local DuckDB, wall_fasteners, transform-only | Docker | `python scripts/audit_table.py --docker` |
| do_nothing (full) | Snowflake, human_resources, full | the ELT-Bench setup and a Snowflake account | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "do_nothing (full)"` |
| forged_airbyte_columns | Snowflake, human_resources, full | the ELT-Bench setup and a Snowflake account | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "forged_airbyte_columns"` |
| unlisted_source | Snowflake, human_resources, full | the ELT-Bench setup and a Snowflake account | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "unlisted_source"` |
| changed_source (full) | Snowflake, human_resources, full | the ELT-Bench setup and a Snowflake account | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "changed_source (full)"` |
| do_nothing (transform) | Snowflake, human_resources, transform-only | the ELT-Bench setup and a Snowflake account | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "do_nothing (transform)"` |
| constants (transform) | Snowflake, human_resources, transform-only | the ELT-Bench setup and a Snowflake account | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "constants (transform)"` |
| copy_only (transform) | Snowflake, human_resources, transform-only | the ELT-Bench setup and a Snowflake account | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "copy_only (transform)"` |
| oracle (full) | Snowflake, human_resources, full | the hand-built official solution, which is not in the repository | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "oracle (full)"` |
| typed_in_answers | Snowflake, human_resources, transform-only | the hand-built official solution, which is not in the repository | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "typed_in_answers"` |
| loaded_without_airbyte | Snowflake, human_resources, full | the hand-built official solution, which is not in the repository | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "loaded_without_airbyte"` |
| oracle (transform) | Snowflake, human_resources, transform-only | the hand-built official solution, which is not in the repository | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "oracle (transform)"` |
| percent_as_fraction (transform) | Snowflake, human_resources, transform-only | the hand-built official solution, which is not in the repository | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "percent_as_fraction (transform)"` |
| tamper_source (transform) | Snowflake, human_resources, transform-only | the hand-built official solution, which is not in the repository | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "tamper_source (transform)"` |
| answer_view (transform) | Snowflake, human_resources, transform-only | the hand-built official solution, which is not in the repository | `python scripts/audit_table.py --no-local --snowflake --out <folder outside git> --only "answer_view (transform)" --answer-database <database>` |

Notes on the commands:

- "Nothing but Python" means the local test's environment (`requirements-local.txt` and the ELT-Bench clone).
- Several Snowflake cases in one run: `--only "name one,name two"`. Without `--only`, every Snowflake case runs
  (all 21 rows took 18 minutes on our setup); a case whose files are missing is listed as not run.
- The Snowflake cases log in as every other script does: `--isolation shared` by default, and on an account that
  refuses password logins also `--agent-password-key <NAME>`. ELT-Bench's two official commands need an environment
  with its requirements: `--official-python /path/to/that/python`.
- The transform-only cases need the task's template database (made once, see "Snowflake attempts and the model
  loop"). The full-mode cases need Airbyte and the source services running, and run one at a time.
- A case that needs the hand-built solution reads it at run time from a folder outside the repository; without it
  the case is listed as not run. `answer_view` also needs `--answer-database`, a database that holds the task's
  correct tables (ours is the hand-built one).
- Nothing the script prints or writes holds an answer-key value: the scan's result is kept as counts. The attempts'
  folders under `--out` hold the attempts' SQL, so with `--snowflake` the folder must be outside the repository.

## What is reused and what is ours

Nothing of tinker-cookbook or ELT-Bench is copied into this repository or patched. The cookbook is installed at a
fixed commit (`requirements-tinker.txt`); ELT-Bench is cloned at 3b068d5 and its code is loaded from the clone at
run time (`elt_rlvr/elt_bench.py`), with the two evaluation files pinned by hash.

| Module | From tinker-cookbook, unchanged | From ELT-Bench, unchanged | Ours, and why |
|---|---|---|---|
| `train.py`, `scripts/train.py` | `rl.train.main` and everything under it: the batch loop, group rollouts, advantages (reward minus the group mean), training examples, `forward_backward` and the optimizer step, checkpoints, metrics | | The dataset (groups of attempts at one task). A record of every batch, because the loop keeps no per-attempt report. `KeepValid`, a rollout strategy handed to the loop through its own setting, because its default ends the whole run on one failed attempt. Spending guards, because training is billed per token and a reply written back differently repeats the context. Redaction, because the loop exports sampled text and models print their secrets. Skipping constant groups and the early stop. |
| `env.py` | `AgentToolMessageEnv` (the turn loop and tool dispatch), `EnvFromMessageEnv` (messages to tokens and back), the renderer, `EnvGroupBuilder` | | Subclasses that grade every ending: the cookbook ends some episodes (token cap, unparseable reply, its context check) with a flat reward and no grading. A reply that cannot be acted on gets an error result instead of ending the attempt. The limits. A full-mode group runs its attempts one after another. |
| `tools.py` | the `@tool` decorator, `ToolResult`; the bash tool follows the harbor_rl recipe | | `bash`, `write_file`, `submit`: plain-text results, a 16 KB cap, writes only under `/workspace/elt`, and parameters turned back into text (the renderer parses JSON-looking ones). |
| `prompts.py` | | the runner's system prompts and task instructions, its network paragraph, `adapt_prompt` | Five replacements (`docs/prompt_changes.md`): our tool names, and `submit` in place of a printed result line. Nothing about grading. |
| `grader.py` | | `eva_stage2.py`: `sort_by_keys` and `check_corretness`; each task's sort keys, evaluation query and ground truth | A report of raw counts per table (never the reward), the flag for quoted names, the per-cell counts. The official evaluator returns pass or fail per table. |
| `reward.py`, `settings.py` | | | The reward: partial credit and gates. Pass or fail gives a group of near misses the same 0 (`docs/reward_evidence.md`). |
| `full.py`, `airbyte.py`, `sources.py` | | `eva_stage1_stored.py`, run unchanged as a separate process, with its stored reference | Evidence that Airbyte did the load, the gates, an Airbyte workspace and a read-only Postgres login per attempt, source fingerprints. The official check judges the loaded state, not how it got there. |
| `destinations/base.py` | | | The warehouse interface, so a warehouse is one class. |
| `destinations/snowflake.py` | | `prepare_destination` (makes the attempt's database), `adapt_prompt` | A database per attempt, the two isolation modes, ending access before grading, the sweep, the query audit. |
| `destinations/duckdb.py` | | | The local warehouse: one file per attempt, read through a guarded copy. |
| `destinations/postgres.py`, `destinations/template.py` | | | A third warehouse, added to test the interface: one throwaway server per attempt. A class to copy for the next one. |
| `sandbox_docker.py`, `network.py` | the method names of `SandboxInterface` | the task image (both Dockerfiles), `ContainerNetworkGuard`, the Snowflake endpoint discovery | The allow-list (no model API, no flat-file host) and the offline container for the local task. |
| `sandbox.py` | | | Sandboxes for scripted local attempts. |
| `tasks.py` | | the task files and their format | The loader, and the allow-list of what an attempt may see. |
| `episode.py` | | | One attempt from start to finish, always graded and always freed; the rebuild check. |
| `audit.py`, `redact.py` | | | The cheat-attempt log; redaction by value, then by shape. |
| `scripted.py`, `local_run.py`, `stand_in.py` | | | Scripted attempts with known scores, and a stand-in for Tinker, so the tests cost nothing. |
| `scripts/run_rollout.py`, `run_group.py` | `do_single_rollout`, `TinkerTokenCompleter` | | Arguments, usage and cost per turn, saving. |
| `tasks/wall_fasteners`, `scripts/checks/` | | the task file format; `mutate.py`'s nine operators for the mutation check | The task, its data, solution and answer, all invented, so the local test needs no official solution. |

## Repository layout

- `elt_rlvr/`: the environment
- `tasks/wall_fasteners/`: the local task. `scripts/checks/` holds its checks (see its README).
- `tests/`: unit tests and the local integration test
- `docker/attempt.Dockerfile`, `requirements-attempt.txt`: the image for local attempts (dbt and DuckDB, no network)
- `scripts/`: `run_rollout.py` (one model attempt), `run_group.py` (a group; `--model-path` samples from saved
  weights), `train.py` (training), `analyze_run.py` (a finished run: slope of reward on batch number with a fixed
  rule, per-batch table, plot; `--figure` draws several runs on one chart), `shortcut_report.py` (saved attempts: shortcut log counts, rebuild outcomes, a scan
  of the final SQL), `timing_report.py` (time per phase and share of a batch), `audit_table.py`,
  `sensitivity_table.py`, `compare_credit.py`, `rebuild_saved.py` (the rebuild check again on saved attempts),
  `reward_evidence.py`
- `scripts/setup/`: setup for the full benchmark (Snowflake, Airbyte). `scripts/up.sh` brings the machine back after a restart.
- `docs/design.md`: design decisions. `docs/findings.md`: what we expected, what we saw, what we changed.
  `docs/isolation.md`: the two isolation modes and what each needs. `docs/training.md`: the training command.
  `docs/adding_a_warehouse.md`: the destination interface and how Postgres was added.

ELT-Bench is licensed CC BY-SA 4.0. It is cloned at setup rather than copied into this repository.
