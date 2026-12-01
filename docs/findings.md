# Findings log

Each entry: what I expected, what I saw, what I changed. Newest at the bottom.
ELT-Bench commit 3b068d5. Airbyte 1.5.1. Snowflake trial account created 2026-11-30.

## 2026-11-30: setup and first hand-built task (human_resources)

1. Warehouse layout. Task config files name one database per task with schema AIRBYTE_SCHEMA. The evaluator expects one database per run with one schema per task, and the runners rewrite the config before each task. A per-attempt area is therefore a per-attempt database, and the official evaluator can grade it with --database.

2. The official evaluation is two commands. eva.py checks Stage 1 row counts and Stage 2 against ground truth. eva_stage1_stored.py checks loaded table contents against stored hashes. Any comparison against "the stock grader" must use both.

3. Snowflake login. The stock setup.sql creates a password user. On a new account, non-human users cannot use passwords. I created two service users with programmatic access tokens, used in the password field: AIRBYTE_USER (role AIRBYTE_ROLE) for Airbyte, dbt and the agent, and ELT_GRADER (role SYSADMIN) for reset and grading. Both are limited to the VM's IP by a network policy. A role-restricted token cannot use other roles, so the agent's login cannot do what the grader's can.

4. Airbyte install. `abctl local install --chart-version 1.5.1` works with the current abctl, given a values file that points the MinIO image at airbyte/minio.

5. Airbyte first-run screen. The "Get started" button did nothing when the UI was reached through Cloud Shell Web Preview (an HTTPS proxy). It worked through an SSH tunnel to localhost:8000.

6. Airbyte secrets error on first use. The first `terraform apply` created three sources and a destination at once. One source failed with HTTP 500: relation "secrets" does not exist. Rerunning apply succeeded. Likely a first-use race when several resources with secrets are created at the same moment. Seen once, cause not confirmed. Relevant because training creates resources for many attempts in parallel.

7. Source setup script. setup/elt_setup.sh loads data right after starting the source containers, with no readiness wait, and cannot be rerun after a partial failure. I split it into two stages with waits (scripts/setup). I have not confirmed that the stock script fails without the waits.

8. Evaluator cache. Stage 2 saves each fetched table to agent_results/<folder>/<schema>/<table>.csv and reuses the file if it exists. Grading a changed warehouse under the same folder name returns the old result. Each attempt needs its own folder.

9. Hand-built human_resources, graded by the official evaluator. Stage 1: 3 of 3 tables identical, 20 of 20 columns. Stage 2: positions and locations both match, 8 of 8 columns each.

10. Probe: five versions of the positions table (4 rows), each scored by the official Stage 2 grader on a zero-copy clone.

    | Version | Full match | Columns matched |
    |---|---|---|
    | Correct SQL | yes | 8/8 |
    | Different reading of one column (max salary from employees, not the position record) | yes | 8/8 |
    | Percentage as a fraction | no | 7/8 |
    | Correct keys, every other column a constant | no | 1/8 (the key) |
    | Answer key typed in as literals, no source table read | yes | 8/8 |

    Reading: the grader checks one fixed output table. It cannot separate two programs that agree on this data, and it cannot tell whether the table came from the source data. A column-share partial credit would pay 1/8 for copying keys, which supports giving key columns no credit. One table on one task: this shows the mechanism, not how often it occurs.

## Timing notes (first run, cold)

- Source data download and unzip: 18 GB, under 45 minutes.
- Loading all 100 tasks into the source services: under 50 minutes.
- Three Airbyte syncs of small tables, first use of each connector: 165 seconds.
- dbt run, two models: 2.9 seconds.
- Stage 1 content check, one task: 2.4 seconds.

## Open items

- Setup scripts still hard-code my Snowflake account name. Make it a setting before submission.
- Decide where solutions for official tasks live. The lab does not publish reference SQL so that solutions do not leak. My hand-built solution is kept out of this repo for now.
