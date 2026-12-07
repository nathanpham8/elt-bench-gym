# Adding a warehouse

A warehouse is one class behind one interface, `elt_rlvr/destinations/base.py`. Three exist:

| class | file | what an attempt's area is | tasks |
|---|---|---|---|
| `SnowflakeDestination` | `snowflake.py` | a database in a shared account | ELT-Bench's official tasks, both modes |
| `DuckDBDestination` | `duckdb.py` | one file | our local task, transform-only |
| `PostgresDestination` | `postgres.py` | one server in a throwaway container | our local task, transform-only, scripted attempts |

Two limits of the Postgres destination, stated first because they bound what it shows:

- **Postgres runs scripted attempts only.** No model attempt has run on it and none can today: the attempt image
  holds dbt for DuckDB only, so a Postgres attempt runs as plain processes, and every script refuses that for a model.
- **The answer key is the DuckDB one, and it holds on Postgres by a fact about the data.** Postgres truncates integer
  division and DuckDB does not. The solution divides installed square feet by 100, and every installed area in the
  data is a multiple of 100, so the division has no remainder and both warehouses return the same numbers. For an
  installed area of 250 the two would differ (250 / 100 is 2 on Postgres and 2.5 on DuckDB), and this key would no
  longer be the right answer on Postgres.

Postgres was added on 2026-12-06 to test the interface, with a limit of 90 minutes. It took 7 minutes on the clock
from the first line to a passing contract test, with these changes:

| where | lines |
|---|---|
| `elt_rlvr/destinations/postgres.py` (new) | 346 |
| `elt_rlvr/backends.py`: one function and one line in `KINDS`, one name added to `HOST_KINDS` | 13 |
| `elt_rlvr/local_run.py`: the score table takes `--kind` | 12 added, 8 removed |
| `requirements-postgres.txt` (new) | 3 |
| grader, reward, episode, environment, sandboxes, training | 0 |
| tests: an adapter in `test_destination_contract.py`, and `test_postgres_destination.py` | 29 and 173 |

The seven scripted attempts score on Postgres exactly as on DuckDB, with the same SQL and the same answer key:
oracle 1, broken 0.2857, copy_only 0.0357, do_nothing 0, constants 0, the changed source 0 by the gate, the answer-key
view 0. The rebuild check runs and says "same".

```bash
pip install -r requirements-postgres.txt                 # adds dbt-postgres; needs Docker for the server
python -m elt_rlvr.local_run --kind local_postgres       # the score table on Postgres
python -m pytest tests/test_destination_contract.py tests/test_postgres_destination.py -k postgres
```

## What stays unchanged

These files use a warehouse only through the interface, and none of them changed for Postgres:

- `grader.py`: `fetch`, `fingerprint`, `list_tables`, `folds_unquoted_to`, `name`. It compares what `fetch` returns
  with the answer key through ELT-Bench's `check_corretness`, after writing both sides through a CSV as text.
- `reward.py`, `settings.py`: read the report only.
- `episode.py`: `health`, `create`, `fingerprint`, `agent_config`, `dbt_profile`, `seal`, `drop`, `mode`,
  `has_template`, `options`, `runs`. The rebuild check makes a second area with the same calls.
- `sandbox.py`, `sandbox_docker.py`: `mounts`, `network_endpoints`.
- `prompts.py`: `adapt_prompt`, `display_name`.
- `env.py`, `train.py`, `tools.py`: nothing of the warehouse; they name a backend kind (below).

## The methods a destination implements

`elt_rlvr/destinations/template.py` is a class to copy: every method, with what the callers rely on.

| method | when | what must hold |
|---|---|---|
| `health(task)` | before every attempt | raises `DestinationDown` if an attempt should not start now |
| `create(task, attempt_id)` | start | a new private `Area` with the task's source tables and nothing else; an id works once |
| `agent_config(area, inside_sandbox)` | start | one section of `config.yaml`: the attempt's area and login |
| `dbt_profile(area, inside_sandbox)` | start, rebuild check | a dbt profile for the area, as the attempt sees it |
| `mounts(area)`, `network_endpoints()` | start | how the sandbox reaches the area: a folder to mount, or hosts to allow |
| `adapt_prompt(text)`, `display_name` | start | the warehouse's name in ELT-Bench's prompt text |
| `seal(area)` | end, before grading | the attempt can no longer write; returns raw audit counts |
| `fetch(area, table)` | grading | all rows, columns of dtype object; `AttemptFault` if it cannot be read |
| `fingerprint(area, tables)` | start and end | a hash per table that changes with its kind, columns, types or rows, and not with row order |
| `list_tables(area)` | grading | every table and view as `schema.table` |
| `drop(area)` | end | the area and everything made for it are gone; safe to call twice |
| `columns`, `keep`, `has_template` | full mode, templates | only if the warehouse has a full mode or needs a template |

Two rules run through all of them.

- **Whose fault.** Before the attempt has touched the area, a failure is ours: `DestinationDown`, the attempt is
  retried once and then invalid, never scored. After it has, a failure to read is the attempt's: `AttemptFault`, the
  table scores 0. A warehouse that is unreachable is `DestinationDown` at any time.
- **Reading runs the attempt's code.** A view or a function the attempt left runs when the grader reads it. Each
  warehouse needs its own answer. DuckDB: read a private copy from a session that can open no other file. Postgres:
  read as a role that is not a superuser, in a read-only transaction with a time limit, on a server with no network.
  Snowflake: read with the grader's role and a statement timeout.

## The files to touch

1. `elt_rlvr/destinations/<name>.py`: copy `template.py`.
2. `elt_rlvr/backends.py`: a function that returns `(task, destination, sandbox)` and one line in `KINDS`. Add the
   kind to `HOST_KINDS` if its attempts run as plain processes (then every script refuses it for a model), and to
   `ISOLATION_KINDS` if attempts share logins. Every script reads its choices from `KINDS`.
3. `tests/test_destination_contract.py`: an adapter (a destination, a task, a way to run SQL as the attempt, and
   seven statements that each change a source table). The 14 contract tests then run on the new warehouse.
4. A test that the scripted attempts earn their known scores (`elt_rlvr/scripted.py`, `EXPECTED`), as
   `tests/test_postgres_destination.py` does.
5. The dbt adapter: a requirements file for plain processes; for attempts in a container, the attempt image.

## What a new warehouse needs from ELT-Bench itself

Our own task needs nothing from ELT-Bench. An official task on a new warehouse needs four things that only
ELT-Bench can supply, because the reward is defined as agreement with its evaluator:

| needed | where ELT-Bench keeps it | Snowflake | Databricks | Redshift | Postgres, DuckDB |
|---|---|---|---|---|---|
| the task files for that warehouse | `elt-bench/<warehouse>/<task>/` | yes | yes (100 tasks) | yes | no |
| an answer key made on that warehouse | Hugging Face `tttjjj/elt_bench`, `gt_<warehouse>/` | yes | yes | yes | no |
| the evaluator for that dialect | `evaluation/eva.py --db-type`, `db_connectors.py` | yes | yes | yes | no |
| the stored reference for the load check (full mode) | `evaluation/stage1_reference/<warehouse>.json` | yes | yes | yes | no |
| the setup of an attempt's area | `agents/common/warehouse.py`, `prepare_destination` | yes | yes | yes | no |

(Read from the clone at commit 3b068d5. Only the Snowflake column was run by us.)

An answer key is tied to its dialect. The same SQL can return different values on two warehouses: integer division
truncates on Postgres and does not on DuckDB; numeric types print with different numbers of digits; names fold to
upper case on Snowflake and to lower case on Postgres. Our local task's key was computed on DuckDB and holds on
Postgres, for two reasons that are facts about this task and not guarantees: the comparator reads both sides as text
and compares numbers with a tolerance, and every installed area in the data is a multiple of 100, so the one integer
division in the solution has no remainder. For a new warehouse, run the oracle first: if it does not score 1, the key
or the solution is dialect-bound.

## Databricks, the natural next one

ELT-Bench already ships everything in the table above for Databricks, so it is the next warehouse on which official
tasks could run. Nothing below was run: we have no Databricks account.

What would be new code:
- `destinations/databricks.py`. Its area is a schema, or a catalog, per attempt: ELT-Bench's evaluator takes
  `--database catalog_name`, and `prepare_destination("databricks", ...)` makes the area. Logins are OAuth
  machine-to-machine (ELT-Bench's `adapt_prompt` adds that paragraph for Databricks).
- One function and one line in `backends.py`: `load_official_task(name, warehouse="databricks", ...)` already takes
  the warehouse, and `GuardedSandbox` takes the destination's `network_endpoints`.
- An adapter in the contract test.

What is Snowflake-shaped today and would have to open up for full mode on Databricks:
- `full.py` pins ELT-Bench's load checker and its reference by hash, and both are the Snowflake ones
  (`eva_stage1_stored.py`, `stage1_reference/snowflake.json`). Databricks has its own
  (`eva_stage1_databricks.py`, `databricks.json`).
- `full.py` recognizes Airbyte's columns by the upper-case prefix `_AIRBYTE_`.
- `episode.py` builds the rebuild check's second destination with `backend(dest.name, ...)`, which works only where
  the destination's name is also its backend kind.
- `redact.py` lists our secrets by Snowflake names, and `audit.py` looks for Snowflake's object names in transcripts.
- Not checked: whether ELT-Bench's task image holds the Databricks dbt adapter.

## What Postgres taught us

Things that were harder than they should be, in the order they came up:

1. **The task's SQL names its database.** Our task's tables are `elt.<task>.<table>`. Postgres accepts a database
   name in front of a table only for the database the session is in, so one server with a database per attempt
   could not run the same SQL. The answer was a server per attempt, each with a database called `elt` (1.6 seconds
   to start). A task written with two-part names would not force this.
2. **`config.yaml` belongs to one warehouse.** The task's file has a `duckdb` section, and the episode merges the
   destination's section into it by top-level key, so a Postgres attempt would have been given both. The
   registration blanks the task's file for Postgres. ELT-Bench avoids this with a folder of task files per
   warehouse. Also, `postgres` is ELT-Bench's name for a source section, so the warehouse section is
   `postgres_warehouse`.
3. **The attempt image knows one dbt adapter.** `docker/attempt.Dockerfile` installs dbt for DuckDB, and both
   container sandboxes build it only when it is missing. So Postgres attempts run as plain processes only, which is
   why its kind is in `HOST_KINDS` and refused for a model. A test shows that a container with no network reaches
   the server through the mounted socket folder; a contained dbt run was not built. It needs the adapter in
   `requirements-attempt.txt` and a new image tag.
4. **A Unix socket path has a length limit** (about 100 characters), so the socket folder is under the system's
   temporary folder and not under `runs/`, where every other per-attempt file is.
5. **The score table named DuckDB directly.** `local_run.py` built a `DuckDBDestination` itself. It now asks
   `backends.py`, like everything else.
6. **Three things the interface did not declare**, found while listing what the callers use: the episode read
   `mode` and `has_template` with `getattr`, and `runs` was an unwritten convention. All three are in `base.py` now.

What needed nothing: the fingerprint and the changed-source gate, partial credit, the rebuild check (it swaps the
old area's login values for the new one's from the two dbt profiles), redaction of the attempt's password (found by
key name in `config.yaml`), and the contract test's statements, none of which is dialect-specific.

## Limits of the Postgres destination

- Scripted attempts only. No model attempt has run on it, and no contained attempt can (item 3 above).
- Transform-only, on our local task. ELT-Bench has no Postgres answer key or evaluator.
- The answer key was computed on DuckDB. It holds on Postgres only because every installed area in the data is a
  multiple of 100, while Postgres truncates integer division (above). A change to the task's data can break it: run
  the oracle on Postgres after any such change.
- The server image is pinned to one version (`postgres:16.16`, in `postgres.py`), and a test checks that the server
  that answers is that version. The tag is not pinned by digest.
- A server per attempt. Fine for a test; a group of 8 is 8 containers.
- The attempt owns the source tables, as the owner of a DuckDB file does. A changed source is caught by the
  fingerprint and zeroes the attempt; it is not prevented.
- `sweep()` removes leftover servers by container label. No test session calls it at start, unlike Snowflake's.
