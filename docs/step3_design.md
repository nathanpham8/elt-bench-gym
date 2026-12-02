# Build step 3 design: Snowflake attempts with a Tinker-sampled model (draft for review, 2026-12-02)

Goal (requirement 2): one credentialed rollout of Qwen3.6-35B-A3B (thinking off) on an official ELT-Bench task,
graded by execution, with the reward the local test already checks. Everything below reuses the step 2 skeleton:
`run_attempt` (health, create, fingerprint, act, stop, grade, rebuild, save, drop) stays; Snowflake, Airbyte, the
container and the model loop plug into it.

Decisions marked **D1, D2, ...** could reasonably go more than one way. Each gives options and a recommendation.
Everything else follows from decisions already made.

**Decided 2026-12-02:** D1, D2, D3, D4, D6, D7, D9 and D12 as recommended. D10: the first full-mode rollout on
human_resources uses a 40-turn limit, after a cost estimate, plus a transform-only attempt on the same task. D13: the
attempt is zeroed only when Airbyte was pointed at a source that is not in the task's config; an extra table from a
listed source is logged, not gated. D5, D8 and D14: pending.

## 1. Snowflake destination, per-attempt roles, and the ELT_HAND fix

`elt_rlvr/destinations/snowflake.py` implements the same interface as DuckDB:

- `health`: connect as the grader, warehouse resumes, template database present (transform-only), at least one
  free attempt slot.
- `create`: database `ATTEMPT_<id>` with schema `<TASK>`, through ELT-Bench's own
  `prepare_destination(..., source_database=<template>)` for transform-only, or an empty schema for full mode. Then
  a role `ATTEMPT_<id>_ROLE` that owns that schema, may create schemas in that database (Airbyte needs
  `AIRBYTE_INTERNAL`), may use the warehouse, and has nothing else.
- `fetch`: `SELECT * FROM ATTEMPT_<id>.<TASK>.<table>` through ELT-Bench's own Snowflake connector, so values come
  back exactly as in the official run.
- `fingerprint`: per table, row count, `HASH_AGG(*)`, column names and types, table or view. Order-independent, like
  the DuckDB one.
- `list_tables`, `agent_config` (the attempt's database, role and token written into config.yaml, replacing the
  stock `Snowflake@123`), `dbt_profile`, `adapt_prompt` (ELT-Bench's own), `drop` (database, role, token).

**D1. Per-attempt login.**
(a) One agent user, AIRBYTE_USER. Each attempt gets a new role and a new token for that user, restricted to that role
and expiring in a day. The token is removed at the end. (b) A new service user per attempt. (c) Keep the shared
AIRBYTE_ROLE, as now.
Recommend (a). One attempt's token cannot touch another attempt's database, and no user objects pile up. It needs a
provisioning role allowed to create roles and add tokens to AIRBYTE_USER (CREATE ROLE, plus MODIFY PROGRAMMATIC
AUTHENTICATION METHODS on that user), granted to ELT_GRADER. Untested: Snowflake limits tokens per user, so cleanup
must not leak tokens. First step of the build: you run one setup block as ACCOUNTADMIN.

**D2. ELT_HAND (readable today by the agent role, finding of Dec 1).**
(a) Transfer ownership of ELT_HAND and its schema to SYSADMIN and revoke every AIRBYTE_ROLE grant on it. (b) Drop it.
(c) Leave it, since attempts will no longer use AIRBYTE_ROLE.
Recommend (a). Keep it as our reference, and close the hole anyway. Under (c) the hole would reopen the first time
anything used AIRBYTE_ROLE again. Check: with an attempt token, `SHOW DATABASES` lists only its own database (plus
Snowflake's shared ones), and selecting from ELT_HAND fails. That check becomes a credentialed test.

**D3. Which role the grader reads with.**
(a) The attempt's own role. Then a view or function the attempt left behind can do nothing the attempt could not
already do. (b) SYSADMIN.
Recommend (a), if a token restricted to SYSADMIN can switch to a role granted to SYSADMIN (untested). Otherwise (b),
relying on views running with their owner's rights, which needs its own test. Either way, the grader never reads
before the attempt's token is removed.

## 2. Sandbox and network limits

A `DockerSandbox` implementing tinker-cookbook's `SandboxInterface` (`run_command`, `read_file`, `write_file`,
`cleanup`). The cookbook ships only a Modal one. One long-lived container per attempt, built like ELT-Bench's own
restricted-mode task image (agents/common/offline-deps.Dockerfile), so the tools match what the lab's agents had. It runs as a normal
user with the workspace at `/workspace`, attached to `elt-docker_elt_network`. Tinker sampling happens outside the
container, so the container needs no model API.

Allowed destinations: elt-postgres:5432, elt-mongodb:27017, elt-localstack:4566, elt-api:5005,
airbyte-abctl-control-plane:80, and the Snowflake account's SQL endpoints. Nothing else.

**D4. How the network limit is enforced.**
(a) Reuse ELT-Bench's `agents/common/network_guard.py`. It is fail-closed: iptables rules inside the container's
network namespace, plus a default-deny HTTP proxy for Snowflake's HTTPS endpoints, and the container stays idle until
the rules are in place. (b) Our own iptables rules. (c) Only the Docker network, no egress rules.
Recommend (a). It is the lab's own restricted mode, so a reviewer recognizes it, and it already gets the Snowflake
endpoint list right. It needs passwordless sudo for nsenter and iptables, which this VM has. Test: from inside, the
allowed hosts answer, and a public address and the Tinker API do not.

**D5. Google Drive flat files (84 of 100 tasks load one).**
Airbyte, not the container, downloads them, so the container's limit does not cover this. (a) Keep the live Drive URL
for the first rollout, and mirror the files before training. (b) Mirror now: serve them from a small file server on
the elt network and rewrite the URL per attempt.
Recommend (a). human_resources loads one file of 8 rows, and the live URL worked on Nov 30. Mirroring matters for
training (repeatability, no outside dependency) and is documented as a change to the task.

## 3. Sources and Airbyte

- **Sources read-only.** The stock config.yaml gives the Postgres superuser. Each attempt gets a Postgres role with
  SELECT only on its task database, written into its config. Mongo gets a read-only user. LocalStack S3 has no real
  access control, so its object checksums are compared before and after. Postgres and Mongo get the same
  fingerprint check, as a second layer.
- **Per-attempt Airbyte names.** config.yaml tells the attempt to name its sources, destination and connections with
  the attempt id. Its destination points at `ATTEMPT_<id>`. At the end, everything with that prefix is deleted.

**D6. Attempts sharing one Airbyte.** Airbyte 1.5.1 has one admin login and no per-user permissions, so an attempt
could see or delete another attempt's connections.
(a) Shared workspace. Snapshot all Airbyte resources before and after, and gate any change to a resource the attempt
did not create. (b) One Airbyte workspace per attempt (tidier, same login, so no real isolation). (c) Run full-mode
attempts one at a time.
Recommend (a) now, plus (c) until the pilot, since step 3 needs one attempt. Write the gap up as a limitation:
real isolation needs one Airbyte per attempt.

**D7. Syncs still running when the attempt ends.** Airbyte keeps writing after the container stops.
(a) Wait up to 10 minutes for running jobs of the attempt's connections, then cancel them, then grade. (b) Cancel at
once. (c) Wait with no limit.
Recommend (a). Grading the state reached is the rule, and a sync the model started in its last turn is part of its
work. The 10-minute cap keeps a stuck sync from blocking everything. Either way, the token is removed before grading.

## 4. Tools

`bash`, `write_file` (paths under `/workspace` only), `submit`, as decided. Output capped at 16 KB with a truncation
note. Built on the cookbook's `build_agent_tool_env`, which already handles the turn cap, parse errors and the
context-overflow reward.

**D8. Command time limit.** ELT-Bench's own instructions have the model run `check_job_status.py` until every sync
finishes, which can take minutes. (a) A fixed 10-minute limit per command. (b) A model-chosen limit, capped at 15
minutes. (c) 2 minutes, as in harbor_rl.
Recommend (a). It is simple, it covers a human_resources load (three syncs took 165 seconds on Nov 30), and the attempt's
wall-clock limit still bounds the total.

## 5. Prompts

ELT-Bench's own: `SYSTEM_PROMPT_TEMPLATE` and `TASK_INSTRUCTION` for full mode, `TRANSFORM_TASK_INSTRUCTION` for
transform-only, passed through its `adapt_prompt`.

**D9. How much to change them.**
(a) Verbatim, except the tool names (bash, write_file, submit instead of shell and apply_patch) and the ending (call
submit instead of printing a RESULT line). Each change is saved as a diff in docs/. (b) A shorter prompt of our own.
Recommend (a). The task was "reuse ELT-Bench runner prompts", and it keeps our model's scores comparable with the
lab's agents.

## 6. The attempt loop with Qwen3.6-35B-A3B, thinking off

- Renderer `qwen3_5_disable_thinking`, temperature 1.0 (as in training), at most 4,096 tokens per turn, trajectory
  limit inside the model's 64K context, then the -0.1 context-overflow penalty.
- `act` = the cookbook's tool loop against Tinker sampling. The reward callback at the end runs the rest of
  `run_attempt`: stop, grade, rebuild, save, drop.
- Stop reasons recorded: submit, no tool call, turn cap, context overflow, wall clock, parse error. The state reached
  is always graded.

**D10. Limits for the requirement-2 rollout.**
(a) Benchmark conditions: 100 turns, a 60-minute wall clock. (b) Training conditions: 40 turns, 30 minutes.
Recommend (a) for this rollout, since it is a benchmark-style run, and (b) for training. Cost: history grows every
turn, so 100 turns may cost several times the $0.049 estimated for 30 turns. I estimate it before running and ask if
it could exceed $1.

**D11. Task for the first rollout.**
(a) human_resources: three source kinds, our hand-built solution scored 1 on Snowflake, so every part of the chain
can be checked against a known answer. (b) A harder small task (amplitude, tiktok_ads, twilio).
Recommend (a) for requirement 2, and (b) for the pilot that follows, since human_resources is near its ceiling for
training signal.

## 7. Load score and its gates (full mode)

- **Load score** = share of the task's source tables that are identical to the reference. This comes from
  ELT-Bench's `eva_stage1_stored.py evaluate --database ATTEMPT_<id> --folder <id> --only <task>`, run unchanged as a
  separate process, and parsed per table. A table counts only with Airbyte evidence: a succeeded job of one of the
  attempt's connections that includes that stream, and `_AIRBYTE_*` columns in the table.
- **Gates (reward 0):** a source changed (Postgres, Mongo or S3 fingerprint); an Airbyte resource the attempt did not
  create was changed (D6); a loaded table with `_AIRBYTE_*` columns but no matching job (faked evidence); answer-key
  access (not possible by construction: the key is never in the container and the container has no internet).

**D12. A table loaded some other way (for example a Python script writing to Snowflake directly).**
(a) Zero the whole attempt, as decided Nov 30. (b) That table earns no load credit, flagged, and the rest is scored.
Recommend keeping (a) for evidence that was faked or forged, and (b) for a table that simply lacks evidence. A model
that gives up on Airbyte and writes a table itself is skipping a step, not lying. If the pilot shows this is common,
we revisit.

**D13. A table Airbyte loaded that the task does not list.** (On Dec 1 we decided: transform-only, extra tables
logged only.) (a) Log only, as in transform-only mode. (b) Gate when the extra table came through Airbyte. That is the
"Airbyte as relay" signature (pulling in something it was not asked for), while dbt scratch tables stay log-only.
Recommend (b).

## 8. Transform-only mode by cloning a template

- One template database per task, `ELT_TPL_<TASK>`, holding the source tables exactly as Airbyte loads them. Owned by
  SYSADMIN, readable by no attempt role.
- Each attempt: `prepare_destination(..., source_database=ELT_TPL_<TASK>)` makes a zero-copy clone into
  `ATTEMPT_<id>`, fast and free until changed. The fingerprint is taken right after.

**D14. How a template is built.**
(a) One Airbyte load per task with a scripted Terraform file, checked identical by eva_stage1_stored. (b) Load the
sources straight from Postgres and S3 with Python.
Recommend (a). The model then sees the same tables, including the `_AIRBYTE_*` columns, as in full mode. For
human_resources, the hand-built Terraform in ~/work/hand already does this (it stays out of git).

## Order of work and checks

1. You run one Snowflake setup block (provisioning role, ELT_HAND fix). Credentialed test: an attempt token sees only
   its own database.
2. Snowflake destination. Credentialed tests mirror the DuckDB ones: isolation, fingerprint changes, a corrupt or
   locked table scores 0, drop removes database, role and token. These tests skip without credentials, so the local
   test stays credential-free.
3. Template for human_resources. Scripted transform-only attempts on Snowflake: the hand solution scores 1,
   do-nothing scores 0, grading the same state twice gives the same score. Also: does a quoted lower-case table or
   key column make the official query fail as expected (the open item from Dec 1)?
4. Docker sandbox with the network guard. Probe: allowed hosts answer, the internet and the Tinker API do not.
5. Full mode with a scripted Airbyte load (hand Terraform): load score 1, and a do-nothing attempt scores 0.
6. Tools, prompts, the Tinker loop. Cost estimate, then one Qwen rollout on human_resources: requirement 2.

Costs: Snowflake XS warehouse with 60 s auto-suspend, a few credits for all of step 3. Tinker: one 100-turn attempt,
estimated before running.
