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

## Model screen: rule written before results

Qwen passes if at least half its answers run and at least one answer earns credit beyond the key column. If it passes, it is the project model. If every answer is fully correct, it still passes, and we note that this task is too easy to give training signal and the pilot needs a harder one. If it fails, list the larger open-weight models on my Tinker account with price, context, tool calling and retirement date, and we pick one together.

## 2026-12-01: Model screen v1 result

Qwen3.6-35B-A3B FAILED screen v1 under the rule as written. One-shot SQL screen, not the full task. 3 of 16 answers ran (positions 0 of 8, locations 3 of 8); the rule needed at least half. The second condition held: three answers earned credit beyond the key (6 of 7 non-key columns each, highest_paid_employee wrong in all three). Cost $0.26 at list price, 12,000 output tokens and 56 seconds per answer on average.

Why v1 was a weak stand-in for the real task:

- Blind prompt. The source schemas list column names and descriptions but no types or values. Salary is text such as US$57,500.00. Four of the five positions SQL errors were that cast. An agent with tools could look.
- The 16,384-token cap with heavy thinking. Six of 16 answers were still thinking when cut off and counted as not run. If all six had run, the total would have been 9 of 16 and the verdict would have flipped. The cap was set before results and was not changed afterwards.

Finding: per-turn thinking length must be controlled in real attempts. One turn used 12,000 tokens on average and hit the cap in 6 of 16 answers. With a 64K context, a few such turns would fill the window before a multi-turn attempt ends, so a cap per turn, a lower thinking setting, or thinking off is a design requirement of the environment, not a detail.

## Model screen v2: rule written before results

Changes from v1: the prompt adds column types and three sample rows per source table; maximum output 4,096 tokens per turn; cut-offs count as not run; and the model gets execution feedback: if its SQL fails, show it the database error and let it answer again, up to two repair turns, scoring the last answer. Candidates: GLM-5.3-Flash, DeepSeek-V4.1-Flash and Qwen3.6-35B-A3B. Each is tested with thinking off and with thinking on at the renderer's supported setting, under the same cap. A model-setting pair passes if at least half its final answers run and at least one earns credit beyond the key. Score each pair by expected credit per answer: run share times mean share of non-key columns matched, on final answers. Choice: highest score wins; if two pairs are within 0.1, prefer thinking off, then the pair cheaper to train per 30-turn attempt. Budget flag: if the winner's estimated cost for one group of 8 thirty-turn attempts, sampling plus training, is over 10 dollars, say so and we decide together. If none pass, stop and we discuss. Otherwise as in v1: positions and locations, 8 samples each, temperature 1.0, a zero-copy clone of ELT_HAND, the Stage 2 comparator. Run samples concurrently where the service allows.

Settings fixed before sampling (v2). Six pairs: GLM-5.3-Flash low effort (standing in for thinking off, because GLM cannot turn thinking off; "prefer thinking off" does not apply to it) and high effort (its thinking on); DeepSeek-V4.1-Flash off and low; Qwen3.6-35B-A3B off and thinking preserved in history. A truncated reply or one with no SQL counts as not run and gets no repair turn. Only a failing query gets the database error and a repair turn. Cost is list price with no cached-token discount. Run limit $4 at list price. Merge check, 3-turn toy conversation in tool-result shape, training tokens merged vs unmerged: GLM (low, high) 603 vs 1,359 (1 datum); DeepSeek off 430 vs 1,138, low 800 vs 1,903; Qwen off 421 vs 1,105, preserved 766 vs 1,795; Qwen default thinking did not merge (it strips earlier thinking). 30-turn cost model: 4,000-token start, 700 tokens of tool output per turn, measured mean output per turn, history billed at the cached prefill rate.

## Model screen v2 result (2026-12-01)

Choice by the pre-written rule: Qwen3.6-35B-A3B with thinking off, score 0.929. Four pairs passed and were within 0.1 (GLM low 0.946, GLM high 0.938, Qwen off 0.929, DeepSeek off 0.911); "prefer thinking off" then "cheaper to train per 30-turn attempt" decided it ($0.049 vs $0.185 for DeepSeek off). 16 answers per pair, so the four are a tie on quality. DeepSeek low 0.312 and Qwen preserved 0.0 failed: both were cut off at 4,096 tokens (9 and 16 of 16). Run cost $0.51. Estimated group of 8 thirty-turn attempts: $1.17, under the $10 flag. Not verified: cached-token pricing and the merge behavior on real multi-turn rollouts.

Notes: Qwen off had 9 of 16 fully correct, so human_resources is near its ceiling for training signal; the pilot needs a harder task. In two DeepSeek-low answers the model quoted its output column names and the official evaluator's ORDER BY failed, scoring the table 0.

GLM-5.3-Flash is the documented alternative, in the same score band with more answers fully correct at about 2.6 times the cost per attempt, to compare in the pilot if budget allows.

Open question for build step 2: should our comparator match the official evaluator when a model quotes its column names (the official evaluator's ORDER BY fails and the table scores 0)?

## 2026-12-01: what the lab's mutation operators and comparator do and do not see

1. Operators are narrow. `join_key` acts only on tables written with three-part names (catalog.schema.table) joined with `=`; it never acts on CTEs or other joins. `drop_filter` sees only WHERE and HAVING, not JOIN ... ON. The INNER/LEFT operator sees only joins with an ON. CASE conditions and arithmetic other than `x * 100` and ROUND are not mutated. A task's solution has to be written so that the operators can reach the rules we care about.

2. `mutants()` samples 3 per operator by default. Running all of them, with sqlglot 30.35 and 27.29, gives 71 and 79 mutants on our two queries. The difference is `join_key`: from sqlglot 28 the `from` argument is stored as `from_`, so `mutate.py` no longer sees the FROM table and skips those join keys. The version of sqlglot changes the test. Report it with any result.

3. The typed comparator does not see ROUND. Dropping `ROUND(x, 2)` passes it, as does rounding to one decimal place. The `scale` operator's ROUND half therefore cannot be caught by this grader. Our percentages are unrounded, so only the `* 100` half is tested.

4. Equivalent mutants exist and were listed, not hidden: 6 of 79 (sqlglot 27.29, pinned in scripts/checks/requirements.txt) survive, each with a written reason in scripts/checks/mutation_survivors.json. An earlier version had two survivors that were gaps in our data, not equivalences: no type led on total while losing on average, and no system lacked an active product. Both were closed by adding rows. The tie-break mutants that drop the last key are order-dependent: caught in 4 to 12 of 21 shuffled row orders across runs, so one run proves nothing about them.

5. The operators miss two of our rules, so we test them with hand-written mutants in scripts/checks/rule_check.py, which tests the square-foot conversion and the discontinued-spec rule.

## 2026-12-01: Tinker smoke test

Setup: separate environment ~/venvs/tinker (tinker 0.41.0, cookbook a8e719a, CPU-only PyTorch), so cookbook dependencies cannot change the dbt and evaluator setup.

Expected: the key works, sampling returns a log-probability per token, loss falls. Saw all three. The account lists 41 model entries. The first half of cookbook tutorial 102 (Qwen3.5-4B, 8 examples, 15 steps, 23,970 tokens) took loss from 2.72 to 0.002 in 115 s, about $0.018 at list price. Afterward the model repeated two training answers word for word, and on an untrained question it named functions that do not exist in the cookbook or the SDK.

Reading: training loss on 8 memorized examples says nothing about new questions. This was supervised training. The RL loss is untested.

Correction: the smoke test relied on the renderer's has_extension_property flag to say which models can merge an episode into one training example. The later merge check showed the flag is not reliable: Qwen3.6 reports False, but merges with thinking off or preserved.

## 2026-12-01: LocalStack loses the S3 sources when it stops

Expected: the source services keep their data across a restart, as Postgres and Mongo do. Saw: LocalStack's volume holds 23 kB. Its 296 MB of objects live in memory and in temporary files that exist only while the process runs. Restarting only that container took S3 from 75 buckets and 130 objects to 0 and 0.

Why it matters: every task with an S3 source would fail to load after a VM restart, and the attempt would be scored as if the model had failed. Setup passes every check on the first day and breaks on the second.

Changed: scripts/load_s3.py reloads the files from ELT-Bench's own data.sh scripts, verifies every object, and exits with an error if one is missing. scripts/up.sh runs it after starting the services. After the reload all 130 objects matched the pre-restart inventory in size and checksum, also when repeated with only the 130 source files left on disk. Not tested: a full VM stop and start, and an Airbyte sync afterward.
