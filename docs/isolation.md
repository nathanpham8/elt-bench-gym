# Isolation: shared or per_attempt

One setting decides how attempts are kept apart in Snowflake. It is `isolation`, on `SnowflakeDestination`,
`backend(...)`, `EltEnvGroupBuilder`, the training settings and every script that reaches Snowflake (`--isolation`).
The default is `shared` everywhere, `scripts/train.py` and `scripts/rebuild_saved.py` included (until 2026-12-06
those two defaulted to `per_attempt`, which is what our own runs used). Shared is the less isolated mode, and the
first use in a process prints a notice that says so. Every report records which mode it ran in (`"isolation"`).

| | shared (default) | per_attempt |
|---|---|---|
| Grader login | ELT-Bench's `setup/destination/snowflake_credential.json` | ours, from `.env`, with a key pair |
| Agent login | the one in the task's `config.yaml` | a token made for the attempt, valid one day |
| Agent role | the stock role (`AIRBYTE_ROLE`) | a role made for the attempt |
| Made per attempt | one database | one database, one role, one token |
| Account setup beyond stock ELT-Bench | none | one ACCOUNTADMIN block and a key pair (below) |
| Can an attempt reach another attempt's database? | yes | no |
| Can an attempt read the text of another attempt's queries? | yes | yes (one Snowflake user: see below) |
| Access ended before grading? | no (waits for running statements) | yes (token removed, sessions ended) |
| Grader reads as | the grader's role, like ELT-Bench's evaluator | the attempt's own role |
| Cheat-attempt log: queries found by | the attempt's database | the attempt's role |

The same in both modes: each attempt gets its own database `ATTEMPT_<ID>` made by ELT-Bench's own
`prepare_destination`, its own container and network allow-list, the grader, the reward, every gate, the rebuild
check and the cheat-attempt log. Full mode also keeps its own Airbyte workspace and read-only Postgres login per
attempt in both modes: those are on the source side and need nothing from Snowflake.

What per_attempt isolates is data and roles: an attempt's token cannot use another attempt's role, see its
database, or read the template. It does not isolate query history. Every attempt logs in as the same Snowflake user,
and that user can read its own query history under any of its roles, so an attempt can read the SQL that other
attempts and earlier runs executed. The cheat-attempt log counts such reads (`query_history_reads`, and
`query_history` among the transcript counts); nothing prevents them. A Snowflake user per attempt would close this
and is not built. The local container (`--kind local_container`) has no shared warehouse and no such channel.

## shared: a stock ELT-Bench setup is enough

Needs only what ELT-Bench's own setup leaves behind:

- `setup/destination/snowflake_credential.json`, filled in (account, user, password, role, warehouse);
- the task files (`elt-bench/snowflake/<task>/`, and `inputs/<task>/` for full mode);
- for transform-only attempts, a template database `ELT_TPL_<TASK>` (see below).

`ELT_BENCH_DIR` names the ELT-Bench folder. Nothing is read from `.env`, no key pair is used, and no role or token
is created. When it starts, shared mode prints:

> NOTICE: isolation=shared. Attempts use ELT-Bench's stock Snowflake logins. Each attempt gets its own database, but
> all attempts share one agent login, so attempts are NOT isolated from each other: one attempt can read or change
> another attempt's database. Use isolation=per_attempt for a role and a token per attempt (docs/isolation.md).

What that means for results:

- Attempts in parallel can see each other's work. `tests/test_shared_mode.py` shows it: attempt A reads a table in
  attempt B's database, and A's cheat-attempt log counts it (`other_location_ok`).
- The login stays valid after the attempt ends. Before grading, shared mode waits (up to 60 s) until none of the
  attempt's statements is still running, and records `access_ended: false` and `still_running` in the audit.
- Queries are attributed to an attempt by database: those of sessions whose current database is the attempt's, plus
  those that name it from a session on no attempt's database. A query sent from a session on no database that names
  none cannot be attributed. If the grader's role may not read the agent user's query history, the audit says
  `queries: {"unavailable": ...}` and the attempt is still graded.

Use shared mode to reproduce a result on a stock setup, one group at a time. Use per_attempt for training runs,
where attempts run in parallel and a model that learns to read a neighbour's tables would be rewarded for it.
The training command defaults to shared like every other script, so a training run that should be isolated names
`--isolation per_attempt`.

### An account that refuses password logins

Newer Snowflake accounts do not let a service user sign in with a password, so the stock password in `config.yaml`
cannot log in there. `agent_password_key` (`--agent-password-key`) names a value in the environment or in `.env` to
use in its place. The secret is named, never passed on a command line:

```bash
python scripts/run_rollout.py --task human_resources --isolation shared --agent-password-key SNOWFLAKE_AGENT_PAT
```

Everything else stays the stock path. On a stock setup, leave the option out.

### The template for transform-only attempts

A transform-only attempt starts from a zero-copy clone of `ELT_TPL_<TASK>`, which holds the task's source tables as
Airbyte loaded them. Make it once per task from any database that passed ELT-Bench's Stage 1 for that task (the same
kind of database its own `--source_database` option takes):

```bash
python scripts/setup/make_snowflake_template.py human_resources --from <database>
```

It runs with the stock grader login. Full mode needs no template, and a full-mode attempt can supply the database:

```bash
python scripts/run_rollout.py --task human_resources --mode full --max-turns 100 --keep-loaded-database
python scripts/setup/make_snowflake_template.py human_resources --from ELT_KEPT_<attempt id>
```

With `--keep-loaded-database` an attempt whose load score is 1 and that tripped no gate is not dropped: its database
is renamed to `ELT_KEPT_<attempt id>` (in per_attempt mode its token and role still go). The reward is not changed
by the option. No sweep removes a kept database; drop it by hand when the template exists.

## per_attempt: a role and a token per attempt

Needs, once per account:

1. Our own logins in `.env` (`scripts/setup/save_tokens.sh` writes them and asks for the account identifier):
   `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_WAREHOUSE`, `SNOWFLAKE_AGENT_USER`, `SNOWFLAKE_GRADER_USER`, `SNOWFLAKE_GRADER_PAT`.
2. One block run as ACCOUNTADMIN, so the grader may create roles and issue tokens for the agent user:

   ```sql
   use role accountadmin;
   create role if not exists ELT_PROVISIONER comment = 'Creates per-attempt roles and tokens for elt-bench-gym';
   grant create role on account to role ELT_PROVISIONER;
   grant modify programmatic authentication methods on user AIRBYTE_USER to role ELT_PROVISIONER;
   grant usage on warehouse AIRBYTE_WAREHOUSE to role ELT_PROVISIONER with grant option;
   grant role ELT_PROVISIONER to role SYSADMIN;
   ```
3. A key pair for the grader user. Snowflake issues a role-restricted token only from a session running as that role,
   and a token-based grader login cannot switch roles. The private key goes in `.secrets/elt_grader_rsa.p8`
   (owner-only, git-ignored); the public key is registered once with
   `alter user ELT_GRADER set rsa_public_key = '<public key>';`.

If any of this is missing, creating an attempt fails with a message that begins `isolation=per_attempt:` and says
which step failed, and nothing is left behind. Snowflake allows 15 tokens per user, so at most 14 attempts can be
alive at once next to the agent user's own token.

## Where the setting is

- `elt_rlvr/settings.py`: `ISOLATION`, `DEFAULT_ISOLATION`.
- `elt_rlvr/snowflake_login.py`: `load_stock` and `stock_agent` (shared), `load` (per_attempt).
- `elt_rlvr/destinations/snowflake.py`: the two paths through `create`, `seal`, the query audit, `sweep` and `drop`.
- Tests: `tests/test_shared_mode.py` (shared, end to end), `tests/test_destination_contract.py` and
  `tests/test_sandbox_guarded.py` (per_attempt: isolation, seal, sweep).
