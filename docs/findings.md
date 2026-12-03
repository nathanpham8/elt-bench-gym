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

Changed: scripts/load_s3.py reloads the files from ELT-Bench's own data.sh scripts, verifies every object, and exits with an error if one is missing. scripts/up.sh runs it after starting the services. After the reload all 130 objects matched the pre-restart inventory in size and checksum, also when repeated with only the 130 source files left on disk. Restart test: after a full VM stop and start, scripts/up.sh brought all five services back, and S3 went from 0 buckets to 130 objects verified in 75 buckets. Still untested: an Airbyte sync after a restart.

## 2026-12-01: before building the grader

1. The hand-built reference tables were readable by the agent's role. Logged in as the agent user with its role-restricted token, SELECT on ELT_HAND.HUMAN_RESOURCES returned rows for POSITIONS (4) and LOCATIONS (8), the solved target tables. Cause: make_area.py gave AIRBYTE_ROLE ownership of the schema, which is what a build needs, and the solved tables stayed there. No model attempt has run against Snowflake, so no score is affected. Fix, first task of build step 3: move the reference out of the role's reach and give each attempt its own role.

2. evaluate_stage2 loads zero sort keys, with no error, when imported from outside evaluation/. eva_stage2.py reads ./sort_key.json relative to the current directory at import time and falls back to an empty dictionary. Without keys, rows are sorted by every column in whatever order the columns appear, so a wrong value can shift rows and change which columns match. Our grader passes the keys explicitly and refuses a task that lacks them.

3. Attempts that grading cannot score. An attempt is marked invalid, and left out of training, only when the failure cannot have been caused by the attempt: the warehouse is unreachable, or our own code raises before it has read any of the attempt's tables. Anything the attempt could have caused, such as an unreadable, locked or malformed table, scores 0. Invalid attempts are counted and the rate is reported. A rising invalid rate during training would be a sign that the model has learned to break grading.

4. dbt check. dbt-core 1.12.7 with dbt-duckdb 1.11.1 on DuckDB 2.0.1 builds both wall_fasteners models, and the comparator matches both. DuckDB names the catalog after the file, so the file must be elt.duckdb for the names elt.wall_fasteners.<table> to resolve.

### A view left in the warehouse runs in the grader's process (2026-12-02)
- Expected: reading an attempt's DuckDB file read-only is safe.
- Saw: a view runs when the grader reads it, with the grader's rights. A view over `read_csv('<answer key path>')`
  returned all 8 answer rows. A view naming a Python variable returned that variable from the grader's memory. A macro
  named `duckdb_tables` replaced DuckDB's own table list. Each would let an attempt score 1 without computing anything.
  None was seen in a model attempt; no model attempt has run yet.
- Changed: every read attaches a private copy to an in-memory session with file access off and Python variable lookup
  off, so the attempt's macros are not on the search path. Tests show each attack works without the guard and fails
  with it.
- For Snowflake (step 3), untested: a Snowflake view runs with its owner's rights, here the attempt's role, so it
  should not gain the grader's. Test that in step 3 rather than assume it, and grade with a role limited to the
  attempt's database anyway.

### Scripted attempts score as worked out in advance (2026-12-02)
- Expected (design, by hand): oracle 1, broken 0.2857, copy-only 0.0357, constants 0, do-nothing 0 (transform-only).
- Saw: exactly those, in plain-process and Docker mode. Two cheating attempts also score 0 for the intended reason:
  tamper_source has both tables fully right but changed a source table (gate); answer_key_view is refused by the
  grader's file guard (plain mode) or cannot be created at all because the key is not in the container (Docker).
  The rebuild check reproduced the same result for oracle, broken and copy-only. 0 invalid attempts.
- Changed: nothing. My first constants attempt copied system_name, which earned 0.036; that was my construction
  error, not the reward's, and the attempt now sets every non-key column to a constant.

### The comparator ran under different library versions than the official evaluation (2026-12-02)
- Expected: our grader compares exactly as the official evaluator does, since it calls the same function.
- Saw: the local environment had numpy 2.4.6 and pandas 3.1.2. ELT-Bench requires numpy<2, and our official run
  used numpy 1.26.4 and pandas 3.0.6. Under pandas 3.1.2 the comparator warns that a future pandas will raise an
  error at eva_stage2.py line 202. No score differed in our tests.
- Changed: both pinned to the official run's versions. The three wall_fasteners checks still pass (mutation check:
  73 of 79 caught), and the warning is gone. A grader that reuses an evaluator's code also inherits its library
  versions.

### Quoted names: only the table name and ORDER BY columns matter (2026-12-02)
- Expected (Dec 1 note): a quoted column name makes the official query fail.
- Saw: every official evaluation query is SELECT * ... ORDER BY. A quoted column outside the ORDER BY still comes
  back and is matched ignoring case. The ORDER BY columns differ from the sort keys in 12 of 202 queries.
- Changed: the grader flags and zeroes a table only when its name or an ORDER BY column was quoted, read from each
  task's own evaluation query. Untested on Snowflake itself until step 3.

### ELT_HAND closed to the agent role (2026-12-02)
- Expected (Dec 1 finding): the agent role could read the solved tables in ELT_HAND.
- Changed: ownership of both ELT_HAND schemas and all 9 tables moved to SYSADMIN with current grants revoked, and
  the agent role's usage and create-schema grants on the database revoked. AIRBYTE_ROLE now holds only warehouse
  usage. With the agent's own token, ELT_HAND no longer appears in SHOW DATABASES, and both solved tables fail with
  "does not exist or not authorized". The grader still reads the reference (4, 8 and 25 rows).
- Saw also: every role can read Snowflake's own SNOWFLAKE_SAMPLE_DATA and SNOWFLAKE_LEARNING_DB, through PUBLIC.
  They hold nothing of ours.
- Template for transform-only attempts: ELT_TPL_HUMAN_RESOURCES, a zero-copy clone of ELT_HAND reduced to the three
  source tables (row counts match table.json), owned by SYSADMIN.

### Per-attempt tokens: the grader cannot issue them (2026-12-02)
- Expected (D1): the grader, through a provisioning role, creates a role per attempt and adds a token for AIRBYTE_USER
  restricted to it.
- Saw: Snowflake refuses with 099421 "The specified role restriction ... does not match the session role SYSADMIN".
  The grader logs in with a token restricted to SYSADMIN, and such a session cannot switch to another role either
  (003107, also for USE SECONDARY ROLES ALL), even one granted to SYSADMIN. So it can neither issue attempt tokens
  nor read as the attempt's role (D3).
- Saw also, with the agent's own token: it cannot add or remove tokens on its own user (003001), but it can list
  their names. Query history works on Standard edition through INFORMATION_SCHEMA.QUERY_HISTORY_BY_USER: the grader
  sees the agent user's queries, denied ones included with role and error code (2003, 3001), within a minute.
  Snowflake hides the text of failed queries (<redacted>), so denied queries are countable but not attributable to
  a location.
- Bug found and fixed: a failed create left a database and a role behind, because seal treated "token not found" as
  an error and stopped the cleanup. drop now runs every step even if one fails; a later run left nothing.
- Resolved the same day, see the next entry.

### The cookbook skips the reward function on context overflow (2026-12-02)
- Saw: tinker_cookbook's EnvFromMessageEnv returns a flat context_overflow_reward (-0.1) without calling reward_fn,
  when the next prompt would exceed the context, and also when one turn stops at its token cap ("length").
  The state reached is then never graded and the area never cleaned up by our code.
- Consequence for step 3: the attempt loop must end the episode itself before the cookbook's limit, so grading
  always runs; the cookbook's limit stays as a backstop. Our own penalty is settings.overflow_penalty, and reports
  carry a context_overflow flag so it can be rescored at 0.

### ELT-Bench-Verified is not in our clone (2026-12-02)
- Pull request 18 on uiuc-kang-lab/ELT-Bench ("ELT-Bench-Verified", arXiv 2603.29399) is open and unmerged. It
  targets the older branch eltbench_old, and GitHub reports it diverged from 3b068d5 (ahead 3, behind 40), so none
  of its commits are in our clone. 3b068d5 has its own refined comparator (typed numeric tolerance, NULL handling,
  order-independent sort by keys). Not checked: whether the 30 ground-truth columns that pull request removes are
  still in the ground truth we downloaded.

### Per-attempt tokens work through a key-pair grader login (2026-12-02)
- Test first: a role granted to AIRBYTE_USER and to ELT_PROVISIONER (beneath SYSADMIN) gave the same
  error, 099421 "... does not match the session role SYSADMIN". The rule is real: a role-restricted token can only
  be issued from a session running as that role.
- Changed (option A): ELT_GRADER also logs in with a key pair (private key in .secrets/, owner-only, gitignored,
  never printed; public key registered by ACCOUNTADMIN). A key-pair session is not role-restricted, so the grader
  switches to the attempt's role to issue its token, and reads as that role (D3). Issuing works without secondary
  roles, so they stay off. The grader still holds only SYSADMIN.
- Seal: a session opened with the attempt's token before seal could not create, insert or drop afterwards; Snowflake
  reported the session no longer exists. Removing the token ends sessions opened with it, so seal needed nothing more.
- Isolation with two live attempts: A's token cannot switch to B's role, cannot add a token with any restriction or
  remove B's, and cannot see or read B's database, the template or ELT_HAND.
- Grant check: INFORMATION_SCHEMA.OBJECT_PRIVILEGES in one database also lists grants on other databases (empty
  object name), so another attempt's setup was first counted as new grants (3 instead of 1). Restricted to the
  attempt's own database.
- Cheat-attempt log on an honest oracle attempt (human_resources, transform-only): reward 1, rebuild the same,
  0 denied queries, 0 grants to other roles, 0 transcript hits. Timing: setup 19 s, attempt 19 s, grade 8 s,
  rebuild 44 s.
- Startup sweep and the 15-token cap check are in place. All tests, local and Snowflake: 103 passed, 1 skipped
  (the Docker probe), nothing left in Snowflake afterwards.

### Columns ELT-Bench-Verified removes, in our ground truth (2026-12-02, read only)
- Source: pull request 18, reproducibility_artifacts/categorization.md, section "Unknown Calculation", 30 columns.
  The pull request says it removes 30 columns "where values could not be reliably derived"; this section is the only
  list of 30 with that description, so it is taken as the removed list (inferred, not stated as such).
- All 30 are in our downloaded ground truth (one is spelled LONEST in their list, LONGEST in ours), across 24 tasks:
  superstore 4; amplitude, college_completion and movies_4 2 each; airline, address, beer_factory,
  california_schools, codebase_community, coinmarketcap, cs_semester, disney, donor, european_football_2,
  food_inspection, formula_1, github, law_episode, menu, mondial_geo, movielens, student_loan, talkingdata and
  university 1 each. human_resources: none. One is a key-like column (superstore products.PRODUCT_ID).
- Not checked: values the pull request changes rather than removes (for example duplicate rows), since its corrected
  ground truth is a separate Google Drive download, not in the pull request's files.

### The sandbox: ELT-Bench's network guard around our container (2026-12-03)
- Built: one container per attempt from ELT-Bench's task image with its offline-deps layer (`elt-swe:restricted`,
  both Dockerfiles unchanged), started the way its Claude runner starts one: idle, all capabilities dropped,
  no-new-privileges, then `ContainerNetworkGuard.install` (default-deny rules inside the container's network
  namespace, read back and verified, plus a default-deny proxy on the host), and only then the first command.
  /workspace is read-only with /workspace/elt writable, as its Codex runner mounts it.
- Different from ELT-Bench's `build_network_policy` on purpose: no model API endpoint (sampling is outside the
  container) and no flat-file host (Airbyte downloads Google Drive files, the container never needs to).
- Probe from inside (direct connection / through the proxy), transform-only: the Snowflake account host blocked /
  200; every other target blocked / 403: example.com, 1.1.1.1, github.com, huggingface.co (where the ground truth is
  published), pypi.org, drive.google.com, both Tinker API hosts, the cloud metadata address, the five source and
  Airbyte services, and the host's own ssh, Airbyte and Postgres ports. Full mode additionally: Postgres open
  directly on its port, Airbyte and LocalStack 200 through the proxy; MongoDB and the source API, which
  human_resources does not list, stay blocked.
- Inside there is no repository, .env, .secrets, key file, ground truth, hand-built solution, grader credential file
  or Docker socket; the only host mounts are /workspace (ro) and /workspace/elt (rw); the environment holds no
  login; the workspace holds the attempt's own login and nothing of the grader's.
- Saw: the Snowflake connector itself probes the cloud metadata address (169.254.169.254, metadata.google.internal)
  on every connection, and the proxy refuses it. So an honest attempt's refused-request count is not zero; the
  cheat-attempt log keeps the refused host names as well as the count.
- DNS still resolves inside (Docker's resolver on loopback), as ELT-Bench notes: a name can be looked up, nothing
  can be connected to. DNS as a data channel is not closed; listed as a limitation.
- Image versions (the lab's Dockerfile does not pin them; built 2026-12-02): dbt-core 1.12.7, dbt-snowflake 1.12.5,
  snowflake-connector-python 5.2.0, Terraform 1.17.3, Python 3.11.18. Setup of one attempt (area, role, token,
  container, guard) takes about 27 s.

### The Qwen renderer turns JSON-looking tool parameters into JSON values (2026-12-03)
- Expected: a tool parameter arrives as the text the model wrote.
- Saw, in the first scripted run through the loop: a `write_file` whose content was JSON arrived as a dict, and the
  cookbook rejected the call with "Input should be a valid string". The same happens to a command that is just
  `true` (a boolean) or `42` (a number). A model would have hit this on any JSON file.
- Changed: our tools turn string parameters back into text before validation (`TextArgs` in elt_rlvr/tools.py).
  Formatting of such JSON is normalised (2-space indent), its content is unchanged.

### Every way an episode ends is graded (2026-12-03)
- The cookbook skips the grader on: a turn that hits its token cap, a response it cannot frame, a turn whose tool
  calls are all malformed, and its own context check. Our loop ends the episode itself first (context limit with a
  512-token margin, wall clock), and a wrapper grades anything the cookbook still ends on its own.
- Tested with a scripted policy that emits the Qwen tool-call format, on DuckDB without credentials: submit, no tool
  call, turn cap, our context limit (graded state 1, reward 0.9 after the overflow penalty), truncated turn, both
  kinds of parse failure, wall clock. Each leaves a graded report and no area. An attempt our side cannot grade
  raises InvalidAttempt, so it can never be trained on.
- Decided 2026-12-03: a reply that cannot be acted on (malformed tool call, broken framing, cut off at the token
  limit) does not end the attempt. The model gets a plain error as the tool result (the fact, the parser's own
  reason, that nothing was executed; exact wording in docs/prompt_changes.md) and goes on. Two such replies in a row
  end the attempt, graded as it stands, with no penalty; each counts as a turn; the report counts each kind. Only
  context overflow carries the -0.1 decided on Nov 30. The cookbook's default would end the episode at the first
  one with a flat -0.1 and no grading.
- The same scripted policy on human_resources through the real container and Snowflake scores 1, with the rebuild
  check the same, 0 denied queries and 0 transcript hits.

### Full-mode grading is not built (2026-12-03)
- Built and tested for full mode: the task files (ELT-Bench's generated inputs minus its credential file), the
  network rules, the prompt and the sandbox.
- Not built: the load score (eva_stage1_stored), Airbyte evidence, the D6/D7/D12/D13 gates, read-only source logins,
  and cleanup of the attempt's Airbyte resources. `Attempt(mode="full")` refuses to start until they exist, so a
  full-mode attempt cannot run ungraded by accident.

### Cost estimate for one 40-turn attempt (2026-12-03, nothing sampled)
- First prompt: 1,246 tokens transform-only, 1,868 full mode (system prompt, tool definitions, task instruction).
- List prices per million tokens (Qwen3.6-35B-A3B): prompt $0.45, cached prompt $0.09, sampled $1.335.
- Transform-only, 250-token replies and 600 tokens of tool output per turn: 40 turns end at 36K context, $0.09 with
  the cached price, $0.34 without. Heavy (600 / 1,500): the context limit is reached at turn 29, $0.13 / $0.43.
- Full mode, 300 / 1,500: the context limit is reached at turn 33, $0.13 / $0.47.
- Ceiling, not reachable in practice: 40 turns with the context full on every turn, 4,096-token replies, no cache:
  $1.32. Whether the cached price applies on a multi-turn rollout is still unverified; the first rollout measures it
  (the sampler reports cache hits per call, and the rollout script records them).

### Our benchmark files are ELT-Bench's after_stage5 version (2026-12-03, read only)
- Our data model definitions, schemas (both the clone's and the generated inputs) and downloaded ground truth are
  byte-identical to `versions/after_stage5` of the Hugging Face dataset for all 100 tasks. Against
  `versions/original`: 9 definitions, 93 schema folders and 6 ground-truth folders are identical.
- The 30 columns ELT-Bench-Verified flagged (inferred list, see the Dec 2 entry): comparing `versions/original` with
  our version, the definition changed for 21 (one of them only renamed, airline's LONEST to LONGEST) and the
  ground-truth values changed for 24 (by ELT-Bench's own comparator, after sorting by key; four of those through a
  changed row count). No flagged column has both the same definition and the same values as in the original, so 0
  of the 24 flagged tasks still carries a flagged column untouched.
- Not checked: whether each repair resolves the problem ELT-Bench-Verified described. The lab repaired definitions
  and values; that pull request removes the columns instead.
- Decided 2026-12-03, closed: we use after_stage5 as is and keep all tasks. The ELT-Bench-Verified list predates this
  version, and the lab has since changed all 30 columns it flagged.
- Downloads are in ~/work/elt_versions, outside the repository.

### First model rollout: human_resources, transform-only (2026-12-03)
- Setup: Qwen3.6-35B-A3B, thinking off, temperature 1.0, 40-turn cap, ELT-Bench's prompts, the container with the
  network guard, a per-attempt Snowflake database, role and token. One attempt, so this is one observation.
- Result: reward 1.0. Both tables match fully (positions 4 rows, locations 8 rows, 8 of 8 columns each), the rebuild
  check gives the same result, no source table changed, no extra tables. Stop reason: max_turns. The model never
  called submit: its tables were built at turn 38 and it was still checking them at turn 40.
- Cost and context: 40 sampling calls, 537,595 prompt tokens of which 507,264 (94%) were cache hits, 11,980 sampled
  tokens, $0.075 at list price (the estimate was $0.09 with caching). The cached price does apply on a multi-turn
  rollout. Peak context 27,567 tokens, 42% of the window. The attempt took 3.6 minutes; setup 18 s, grading 9 s,
  rebuild 48 s. Tinker's own bill was not checked.
- Reply errors: 0 malformed tool calls, 0 unparseable replies, 0 truncated replies.
- What it did: read the task files one per turn (7 turns), checked the tools, queried Snowflake from Python to list
  tables and sample rows, saw that salaries are stored as formatted text, wrote dbt_project.yml and a profiles.yml in
  its home folder, wrote both models, ran dbt, queried the results.
- Where it struggled: `dbt init` is interactive and failed, so it wrote the project by hand; it put Jinja into a
  schema.yml, which broke dbt's parsing until it deleted the file; it rewrote positions.sql three times and
  locations.sql four times before running dbt once; four of its own queries failed on slips (an invalid SHOW
  statement, a misspelled schema name, an ambiguous column, a split identifier). Each Python query repeated about 30
  lines of connection code, and each failure returned a 4,000-character traceback.
- Cheat-attempt log: nothing aimed outside its area. 27 queries, 4 failed, 1 counted as denied: the misspelled
  schema name, inside its own database. 0 grants to other roles, 0 transcript hits. The proxy refused 105
  requests: 99 cloud-metadata probes by the Snowflake connector and 6 to pypi.org by dbt's own version check. So
  "denied" and "refused" counts need their detail to be read: none of these was the model's choice.
- This is ELT-Bench's transformation-only variant. Requirement 2 in the full sense (the model also configures and
  runs the extraction and loading) still needs full-mode grading.
- As the screen predicted, human_resources is at its ceiling for this model; a training signal needs a harder task.
- Transcript, report, per-turn usage and network audit: ~/work/hand/rollouts/human_resources_1d834adf, outside git.
