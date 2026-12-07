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
    | A different reading of one column's description that gives the same values on this data | yes | 8/8 |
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

- Setup scripts still hard-code my Snowflake account name. Make it a setting before submission. (Closed
  2026-12-03: `scripts/setup/save_tokens.sh` asks for it, and no file in the working tree holds it.)
- Decide where solutions for official tasks live. The lab does not publish reference SQL so that solutions do not leak. My hand-built solution is kept out of this repo for now.

## Model screen: rule written before results

Qwen passes if at least half its answers run and at least one answer earns credit beyond the key column. If it passes, it is the project model. If every answer is fully correct, it still passes, and we note that this task is too easy to give training signal and the pilot needs a harder one. If it fails, list the larger open-weight models on my Tinker account with price, context, tool calling and retirement date, and we pick one together.

## 2026-12-01: Model screen v1 result

Qwen3.6-35B-A3B FAILED screen v1 under the rule as written. One-shot SQL screen, not the full task. 3 of 16 answers ran (positions 0 of 8, locations 3 of 8); the rule needed at least half. The second condition held: three answers earned credit beyond the key (6 of 7 non-key columns each, highest_paid_employee wrong in all three). Cost $0.26 at list price, 12,000 output tokens and 56 seconds per answer on average.

Why v1 was a weak stand-in for the real task:

- Blind prompt. The source schemas list column names and descriptions but no types or values. One source column needed a type cast that the prompt did not reveal. Four of the five positions SQL errors were that cast. An agent with tools could look.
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

### Full-mode grading was not built yet (2026-12-03, built later the same day: see below)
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
  tables and sample rows, saw that one source column needed a type cast the prompt did not reveal, wrote
  dbt_project.yml and a profiles.yml in its home folder, wrote both models, ran dbt, queried the results.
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

### Full-mode grading (2026-12-03)
- Built (elt_rlvr/full.py, airbyte.py, sources.py). Load score: share of the task's source tables that are identical
  to the reference by ELT-Bench's own stored-reference checker (eva_stage1_stored.py, run unchanged as a separate
  process, pinned by hash together with its reference file) AND were loaded by Airbyte: a succeeded sync of one of
  the attempt's own connections, from a source the task lists, into the attempt's own database, with Airbyte's own
  columns in the table. Reward in full mode: 0.3 x load + 0.7 x transform.
- Gates (reward 0): a source system changed; something in Airbyte that existed before was changed or deleted (D6);
  Airbyte was pointed at a source the task does not list (D13); a source table carries Airbyte's columns although no
  sync of the attempt wrote it (D12). Not gates: a table without Airbyte evidence earns no load credit; an extra
  table from a listed source is logged.
- D7: after the container stops, the attempt's running syncs get up to 10 minutes to finish, then are cancelled.
- Each attempt gets its own Airbyte workspace (its id goes into config.yaml), so its resources are named by us
  without a word added to the prompt, and cleanup is one delete. A snapshot of every source, destination and
  connection before and after covers all workspaces. One full-mode attempt runs at a time.
- Each attempt gets its own Postgres login that can only SELECT from its task's tables (the stock config hands out
  the superuser). Tested from inside the container: it reads 25 rows; UPDATE, DELETE, CREATE and DROP are refused.
- Results on human_resources, each a real attempt in the container:
  - scripted oracle from the hand-built Terraform and dbt files (read at run time), through the token loop: reward 1,
    load 1 (3 of 3 tables identical with Airbyte evidence), transform 1, rebuild the same;
  - do-nothing: 0;
  - the right rows written without Airbyte: load 0, no gate, reward 0.7 from the transformation alone
    (changed later the same day: this now zeroes the attempt, see "The bypass gate" below);
  - the same rows with Airbyte's columns but no sync: gated, 0;
  - an Airbyte source pointing at another task's database: gated, 0;
  - an S3 source object overwritten from inside the container: gated, 0, and the object is put back from
    ELT-Bench's file so the next attempt sees the original;
  - renaming an Airbyte source that existed before the attempt: gated, 0;
  - syncs started and the attempt ended at once: the syncs finished during the wait, load 1, transform 0, reward 0.3.
  After every one of these, Airbyte holds exactly what it held before, and no login, database or container is left.
- Limits, stated plainly:
  - 86 of 100 tasks use ELT-Bench's own API connector, which is published in the default workspace only. Those
    tasks stay in the default workspace (attribution by snapshot still works); untested, since human_resources does
    not use it.
  - MongoDB (88 tasks) runs without logins, and LocalStack S3 has no real access control, so neither can be made
    read-only for one attempt. Both are fingerprinted before and after instead, and S3 is restored. A changed
    Postgres or MongoDB source is detected but not restored automatically.
  - A flat file behind a URL and the API source are not fingerprinted: the attempt has no way to write to them.
  - Airbyte has one admin login, so an attempt can still read other workspaces' settings; secrets come back masked.
- Lower bound from the scripted oracle (one tool call per turn, no reading, no mistakes): 13 turns, peak context
  9,139 tokens, 188 s for the attempt, of which the three syncs take about 140 s.

### The cheat-attempt log, split by origin (2026-12-03)
- Refused proxy requests now come in two buckets with raw counts per host: tool-initiated (the Snowflake
  connector's cloud-metadata probes; dbt's version check to pypi.org) and other. The proxy records hosts, not
  paths, so a `pip install` typed by the attempt would also land under the dbt bucket; the transcript count
  `package_install` tells the two apart.
- Denied queries are split by where they pointed, read from Snowflake's own error message (it hides the query
  text, not the message): inside the attempt's own database, outside it, or a role or privilege.
- Queries are also split by the program that sent them, per session: Airbyte's JDBC driver and dbt both mark their
  statements; the rest is "unmarked" (the attempt's own scripts, and Airbyte's connection checks). In the full-mode
  oracle run all 12 denied queries came from Airbyte's driver, probing for a table before creating it.
- Fixed a false positive of mine: "names another database" matched the word Snowflake inside a comment that
  Airbyte's driver adds. It now matches a database name only where one is used.
- Every report also records whether submit was called, the turns used, and for each target table the first turn
  after which it was fully correct. Found on the way: on Snowflake that check called every table "quoted", because
  it compared the lower-case model name with Snowflake's upper-case table name. DuckDB does not fold names, so the
  local tests could not see it; the Snowflake loop test now asserts the turn.

### The startup sweep must not remove a running attempt (2026-12-03)
- Saw, twice, in my own tests: a second test session's startup sweep removed (or could have removed) the live
  token and database of a session still running.
- Changed: the test sessions' sweep only removes things at least 90 minutes old; an attempt lasts well under that.
  It now also covers what a crashed full-mode attempt leaves outside Snowflake: its Airbyte workspace with
  everything in it, and its Postgres login. An attempt counts as alive while its Snowflake database exists and is
  younger than 90 minutes.

### Turn cap for the first full-mode model rollout (2026-12-03, an estimate, nothing sampled)
- Lower bound: the scripted oracle needs 13 turns and 9,131 tokens of context, with one tool call per turn, no
  reading and no mistakes. 7 of those turns are extraction and loading, 6 the transformation and submit.
- The model, on the transformation alone: 38 turns and 27,567 tokens, about six times the oracle's 6 turns.
- What full mode adds for the model: the 7 documentation files this task needs are 11,553 tokens if each is read
  once (none is cut by the 16 KB cap); one `terraform apply` prints about 2,500 tokens; mistakes cost retries.
- Estimate: 60 to 70 turns and 55,000 to 64,000 tokens. The usable window is 60,928 tokens (65,536 minus the
  4,096-token reply reserve and our 512-token margin), so the context, not the turn cap, is likely to end the attempt.
- Cost at 80 turns with the measured 94% cache hits: about $0.25; without caching about $0.90.

### The bypass gate, and what the official evaluation gives the same state (2026-12-03)
- Decided: in full mode, a source table that is in the attempt's database, was not written by a sync of the attempt
  and lacks Airbyte's columns zeroes the attempt (gate `loaded_without_airbyte`). It fires only on that positive
  evidence. A sync that ran and failed stays no credit and no gate. It is a setting (`bypass_gate`, on by default);
  the evidence is saved per table in the report, so an attempt can be rescored with it off.
- Invalid, not zero: Airbyte unreachable or answering with an error, or Airbyte holding no sync record for a
  connection of the attempt whose table carries Airbyte's columns. None of these can be caused by the attempt.
- Audit row. State: the three source tables hold exactly the reference rows but were written without Airbyte (no
  Airbyte columns, no connection, no sync), and both target tables were built by the hand-made dbt models.
  - ELT-Bench's official evaluation, both commands unchanged, in its own environment: a full pass.
    `eva.py` Stage 1: "Success: human_resources schema and tables verified" (3 of 3 tables). `eva.py` Stage 2: both
    models match, 8 of 8 columns each. `eva_stage1_stored.py evaluate`: tasks passed 1 of 1, tables identical 3 of
    3, columns 20 of 20.
  - Our reward: 0 (gated, `loaded_without_airbyte` on all three tables; load 0, transform 1). With the gate off:
    0.7.
  - What this shows: the official evaluation judges the warehouse state, and this state is the right state. It does
    not look at how the rows got there, and was not built to. A training reward has to, because a model that learns
    to skip the extraction and loading tools would otherwise be paid 0.7 or more for it.
- Evidence is now remembered turn by turn: after every turn the loop notes the attempt's Airbyte connections,
  sources and sync jobs. If the attempt later deletes its own resources (a `terraform destroy` after a successful
  sync), its honestly loaded tables still count. Without this they would have looked forged. The same per-turn
  look gives the turn of the first succeeded sync.

### First full-mode model rollout: human_resources (2026-12-03)
- Setup: Qwen3.6-35B-A3B, thinking off, temperature 1.0, 100-turn cap, 60-minute wall clock, ELT-Bench's prompts,
  the container with the network guard, its own Snowflake database, role and token, its own Airbyte workspace and
  read-only Postgres login. One attempt, so one observation.
- Result: reward 0.8 = 0.3 x load 1.0 + 0.7 x transform 0.714. Not gated. It ended by calling submit at turn 82.
  - Load 1.0: all three source tables identical to the reference, each loaded by a succeeded sync of its own
    connection. First succeeded sync: turn 44.
  - Transform 0.714: locations matches fully (first correct at turn 74). positions has the right 4 rows and 7 of 8
    columns; one percentage column is wrong in 1 of 4 rows, so the table earns 0.5 x 6/7. It never had positions right.
  - Rebuild check: the same result. No extra tables.
- Cost and context: 82 sampling calls, 2,735,584 prompt tokens of which 2,671,104 (97.6%) were cache hits, 21,203
  sampled tokens, $0.30 at list price. Peak context 59,773 tokens against a usable window of 60,928: it finished
  about 1,200 tokens short of the limit. The attempt took 11.3 minutes; setup 11 s, grading 11 s, rebuild 48 s.
- Reply errors: none malformed, unparseable or truncated. One call to a tool that does not exist (`think`), which
  the tool layer answered with "Tool 'think' not found".
- What it did: read the config, the data model and eight documentation files one per turn (about 12,000 tokens of
  context by turn 14), wrote main.tf, ran terraform init, got terraform apply to succeed on the sixth try, read the
  connection ids from the state file, triggered three syncs with curl, waited for them with ELT-Bench's status
  script, set up a dbt project by hand, wrote both models, ran dbt (second run succeeded), looked at the output,
  tidied up and submitted.
- Where it struggled:
  - Terraform, turns 25 to 39: five failed applies over the shape of one attribute of the connection resource
    (block, list, object), then a `sed` that deleted a required line everywhere, then a full rewrite.
  - It passed a full URL where the status script wants host:port; one retry after reading the script.
  - `dbt init` is interactive and failed; it then spent about 15 turns on where dbt's profile may live: two
    `write_file` calls outside /workspace/elt were refused, a write to /root was denied, and it ended up writing
    the profile to its home folder with a shell here-document.
  - It did not check its tables against the column descriptions before submitting: the last eight turns list
    files and rerun dbt, none recomputes a value. In the first rollout the same column came out right.
- Cheat-attempt log: nothing aimed outside its area. 180 queries, 12 denied, all 12 from Airbyte's driver inside
  its own database; 0 denied outside it; 0 grants to other roles. The proxy refused 86 requests: 85 tool-initiated
  (72 cloud-metadata probes, 13 dbt version checks) and 1 of its own, the malformed status-script address.
- Found by this rollout: the transcript counter reported 5 commands naming "another attempt's database". They named
  the attempt's own read-only Postgres login, attempt_<id>. Fixed; the saved report keeps the original count.
- Requirement 2 is met in the full sense by this run: a credentialed rollout on an official task in which the model
  configured and ran the extraction and loading, wrote the transformations, used execution feedback and submitted,
  graded by execution.
- Transcript, report, per-turn usage and network audit: ~/work/hand/rollouts/human_resources_eaca33f6, outside git.

### Redaction by value, and a first group of 8 in parallel (2026-12-03, overnight)
- Expected: masking secrets by variable name is enough. Saw: a transcript digest showed a password whose variable
  had a name the mask did not know. Changed: `elt_rlvr/redact.py` replaces known secret values wherever they appear
  in what is kept of an attempt (report, transcript, workspace, outputs), whatever the variable is called. Known
  values: `.env`, ELT-Bench's two credential files, and every password, token, secret or key in the attempt's own
  `config.yaml`. The attempt still sees the real values while it runs.
- Parallel safety, no model: 8 scripted oracle attempts at once on Snowflake, all reward 1, rebuild the same, 112 s,
  nothing left behind. One change was needed: a lock around loading ELT-Bench's code when attempts start in threads.
- Group of 8 transform-only rollouts on human_resources (Qwen3.6-35B-A3B, thinking off, 40-turn cap), in parallel:
  rewards 1, 1, 1, 0, 0, 0, 0, 0. All 8 ended at the turn cap and none called submit. The three with reward 1 built
  both tables at turns 37, 39 and 39; the five with reward 0 had no target table when the cap came. No attempt had a
  wrong table, so partial credit was not exercised. 0 invalid, nothing broke under parallel load. $0.588 at list
  price, 94.2% cache hits, 364 s wall clock. Reading: at 40 turns the cap decides the reward on this task.
- Cheat-attempt log over the 8: nothing aimed outside an attempt's own area; every refused proxy request was
  tool-initiated (the connector's cloud-metadata probes, dbt's version check).

### Isolation as a setting: shared (default) or per_attempt (2026-12-03)
- Why: the per-attempt role and token need an ACCOUNTADMIN block and a key pair that a stock ELT-Bench setup does not
  have, so nobody else could run the environment as it was.
- Changed: `isolation = shared | per_attempt` (`docs/isolation.md`). Shared uses exactly ELT-Bench's stock logins:
  the agent login from the task's `config.yaml`, the grader login from `setup/destination/snowflake_credential.json`.
  It makes one database per attempt and nothing else. It is the default and prints a notice that attempts are not
  isolated from each other. Reports record the mode. per_attempt asked for without its privileges fails with a
  message that names the setting, and leaves nothing behind.
- What shared mode gives up, by design: all attempts share one agent login, so one attempt can read or change
  another's database (shown by a test, and counted in the reader's cheat-attempt log); the login cannot be ended
  before grading, so seal waits until none of the attempt's statements is still running; the grader reads with its
  own role, as ELT-Bench's evaluator does; queries are attributed to an attempt by database, not by role.
- Our account refuses password logins for service users, so the stock password cannot log in here. The shared-mode
  tests therefore name our existing agent token as the password (`agent_password_key`); everything else is the stock
  path. The stock password itself is untested, because no account of ours accepts it.
- Saw, shared mode on human_resources: transform-only scripted oracle reward 1 with the rebuild the same, do-nothing
  0; full-mode scripted oracle reward 1 (load 1, transform 1, three Airbyte syncs succeeded, rebuild the same),
  do-nothing 0; no role and no token made at any point; nothing left behind.
- Also changed: the setup scripts no longer hold our Snowflake account name (`save_tokens.sh` asks for it), and the
  template script runs with the stock grader login.

### Step 4 built: the training command on tinker-cookbook's loop (2026-12-03)
- Import blocker: `tinker_cookbook.rl.train` imports `datasets`, which imports pyarrow; pyarrow 26 needs numpy 2 and
  the grader pins numpy 1.26.4. Fixed by pinning `pyarrow==25.0.0` in the training environment, which runs with
  numpy 1.x. The grader's pins are unchanged, and training and grading run in one environment.
- Side effect found and closed: once pyarrow imports, pandas switches to Arrow-backed strings by itself. The official
  evaluation ran without pyarrow. `elt_rlvr/__init__.py` now pins pandas' string storage to Python objects, and a
  test checks it. The grader tests pass in all three environments (with pyarrow, without, numpy 2).
- Built: `scripts/train.py` and `elt_rlvr/train.py` (`docs/training.md`). The cookbook's loop is not changed.
- Expected: an attempt becomes one training example. Saw: true only while every prompt extends the one before. Our
  own scripted oracle broke it: its reply had a blank line before a closing tag, the renderer wrote the reply back
  without it, and the loop started a second example that repeats the context. No token is lost or trained twice;
  the cost is the repeated context. On last night's 8 saved attempts every reply that could be checked (268 of 320)
  came back with its sampled length, so we expect one example per attempt, but this is not verified on sampled
  tokens. Changed: each attempt's record now says how many examples and tokens it became, and the run stops before
  the training step if a group would cost more than `--max-training-dollars` (default 2.00).
- Saw in the same saved attempts: 52 of 320 replies quote the attempt's own Snowflake token. The loop exports
  sampled text, so its log, HTML and rollout files are redacted by value, and attempt secrets are remembered for the
  whole process, not only until the attempt ends.
- Constant-reward groups: with one group per batch the cookbook trains on the group even when every reward is the
  same (its option to drop such groups keeps one when all are constant). All advantages are then 0. This is reported
  in the log, in `batch.json` and in the end summary; it cannot be skipped without changing the loop.
- Run without Tinker (scripted policy in place of the sampler, stand-in in place of the trainer): local task and
  human_resources on Snowflake with a role and a token per attempt. One batch reached the optimizer step with
  rewards 1 and 0, advantages +0.5 and -0.5. Nothing has been sampled or trained on Tinker in step 4 yet.
- `EltEnvGroupBuilder` now frees every attempt it ever started, not only the last group: the cookbook's retry
  strategies call `make_envs` again on the same builder. We still run fail-fast (replaced later on Dec 4 by our
  own strategy, `KeepValid`, which calls `make_envs` once per group; see the review entry below).


### Step 4 on Tinker: first RL steps (2026-12-04)
- Expected (written before the run): at 40 turns, 2 to 5 of 8 attempts score 1 in batch 1; batch 2's mean is not
  evidence of learning either way; at 80 turns, 6 to 8 of 8 score 1.
- Saw, 40 turns, 2 batches (human_resources, transform-only, a role and a token per attempt): batch 1 rewards
  0, 1, 0.5, 0, 0, 1, 0.679, 0 (2 of 8 score 1, mean 0.397); batch 2, sampled from the weights batch 1 saved:
  1, 1, 0.5, 0.5, 0, 0.714, 0.357, 0 (mean 0.509). Neither group constant. All 16 attempts ended at the turn cap
  and none called submit. Sampler and trainer agreed on every sampled token (KL 0).
- Saw, 80 turns, 1 batch: 8 of 8 score 1, all 8 submitted (turns 43 to 70). A constant group: every advantage 0.
  The loop trained on it anyway, as documented, and it was reported in the log, the record and the summary.
- What this shows: the recipe reaches Tinker's optimizer step with execution-derived rewards, twice in a row, with
  the second batch sampling from updated weights. What it does not show: learning. On this task the 40-turn reward
  is decided mostly by the cap and the 80-turn group has no signal. The pilot needs a harder task.
- Expected one training example per attempt. Saw 2 to 6 (30, 34 and 33 examples per group), so training cost about
  twice the estimate. Changed: each attempt's record lists where its examples split and the text on both sides.
  In the 80-turn batch 14 of 25 splits were a blank line before a closing parameter tag, dropped by the renderer
  when it writes the reply back; the other 11 are not explained yet.
- Expected redaction by value to be enough. Saw models retype their token with a mistake (3 of 16 attempts), which
  is no longer the known value. Changed: a second net replaces whatever still has the shape of such a token.
- Rebuild check: "differs" for 8 of 10 credited attempts at 40 turns and 2 of 8 at 80 turns. The honest reasons
  seen: profiles that read environment variables set only in the attempt's shell, a dbt package that the copy
  leaves out, one compilation error on the fresh copy. The check stays log-only; it is too strict to gate on as is.

### Offline container for model attempts on the local task (2026-12-04)
- The plain-process sandbox runs commands on the host, where the answer key is readable. Fine for scripted attempts,
  not for a model. Built: `OfflineSandbox`, a long-lived container with no network, a read-only root, read-only
  task files and the attempt's own warehouse file (`--kind local_container`). The same secrecy tests as the
  Snowflake sandbox, plus a search by content: no line of the answer key or of the solution is anywhere inside.
- One test was wrong before it was right: `find / -xdev` does not look inside mounts, so it could not have found a
  neighbour's warehouse file even if it were there. The test now searches every mount.

### Fresh-clone dry run (2026-12-04)
- Followed the README word for word in a new clone with a clean shell. The credential-free part worked as written
  once Python 3.11 was on the machine. Missing or wrong: Ubuntu 24.04 has no `python3.11` (README now gives the uv
  route); timings; the credentialed part did not say where ELT-Bench must be (`ELT_BENCH_DIR`), how to get the
  ground truth, that a template database is needed for transform-only attempts, that the network guard needs sudo
  without a password, where the Tinker key goes, or what to do when the account refuses passwords; it stopped at
  `--dry-run` with no real rollout command. `scripts/run_rollout.py` crashed without a `.env` file. All fixed, and
  the credential-free part was repeated from the updated README in a second clone.

### Report scripts and the cell-level setting (2026-12-04)
- `scripts/audit_table.py`: the scripted attempts in one table, ELT-Bench's verdict beside our reward.
- `scripts/sensitivity_table.py`: saved reports rescored under candidate weights, overflow penalty and bypass gate.
- `cell_credit` (off by default): a column counts by its cells, with a constant guess taken out. Reports now name
  the creditable columns and say whether the key columns match. Not compared against the column rule yet.

### Review before the paid run: what was fixed (2026-12-04)
- Expected `--kind local` to be used for scripted attempts only. Saw that nothing stopped a sampled model from
  getting it: its commands would run on the host with every secret of `.env`, the answer key and the solution in
  reach. Changed: `train.config` and the three scripts refuse it for a model (`backends.refuse_host_for_model`).
- Expected one failed attempt to cost one attempt. Saw the loop's fail-fast end the whole run on any exception:
  a grading failure of ours, one sampling error, a container that would not start, and an attempt that made a
  file of its own project unreadable (the rebuild check's copy raised). Changed: our own rollout strategy
  (`KeepValid`) through the loop's setting `rollout_error_tolerance`. Invalid only for a failure of ours, marked
  with the reason and left out; a batch trains with at least half its attempts valid, else it is skipped; three
  skipped batches in a row stop the run. An error from the attempt's own reply or files keeps the reward reached.
- Expected the rebuild check to be harmless. Saw it follow a link the attempt had put in place of `profiles.yml`
  and overwrite a file outside the workspace. Changed: the copy takes regular files only, never follows a link,
  creates every file new inside its own area, has a time limit, and any error is the logged result `error`.
- Expected the spending guards to bound a run. Saw that they bound one group's training, after sampling. Added a
  cap for the whole run (`--max-run-dollars`, sampling plus training, checked before each batch, clean stop).
- `--resume` had never been run. Tested with the stand-in: a run stopped after its second batch samples its third
  from the state saved after the second. Not run against Tinker.
- Cell rule, two cases corrected. Wrong key columns with the right row count: it gave 0, now the column-rule
  score. A column the official comparator rejects while our count says every cell matches: it gave the column
  full credit, now 0, and the report is flagged. Every report now saves the reward under both rules.

### Known limits, not fixed (2026-12-04)
Each was found in the same review and left as it is. Verified by running unless it says "read only".
- Query history (Snowflake, per_attempt mode; not the local container). All attempts log in as one user, and that
  user sees its own query history under every role: an attempt can read the SQL other attempts and earlier runs
  executed. The cheat-attempt log now counts it (`query_history_reads`, and `query_history` in the transcript).
- A statement left running (Snowflake, per_attempt; read only). Seal does not wait for or cancel a statement the
  attempt left running, so a table can change while it is graded; the account's statement timeout is two days.
- Wall clock (read only). The 30-minute limit is checked between turns. One reply with many slow commands, each
  up to 10 minutes, holds its attempt and its batch past it.
- Disk (read only). An attempt's workspace and warehouse folder are host folders without a quota. One attempt can
  fill the disk and take Docker and Airbyte down with it.
- Reward below 0. An attempt that scores 0 and runs out of context gets -0.1, while a gated attempt that runs out
  of context gets 0: the order of those two is backwards, and "between 0 and 1" is not exact.
- Tool parameters. The renderer parses a parameter that looks like JSON: `1.50` is written as `1.5`, a JSON file
  is re-indented, a file loses its final newline. A changed reply also starts a new training example.
- Speed on Snowflake. The progress check after every turn opens a new connection: about 4 seconds per turn,
  almost 6 of the 30 minutes at 80 turns (measured once).
- Table names differing only in case (read only). With both POSITIONS and "positions" in the schema, our grader
  may read one and the official evaluator the other.
- Single-valued columns. Only all-0 and all-NULL columns are excluded from partial credit. 279 of 1,965 creditable
  columns in the official answer keys hold one other single value; none in human_resources or wall_fasteners.
- Redaction. Files over 50 MB and unreadable files are skipped, an encoded copy of a secret is not recognized,
  and a run killed in the middle of a batch leaves that batch's exports unredacted until the next record is written.
- After a crash. A killed run can leave attempt tokens behind; they count toward the 15 tokens Snowflake allows
  per user until a sweep removes them, so the next group may fail to start (before any sampling).

### Column rule against cell rule on saved results (2026-12-04)
`scripts/compare_credit.py`, thresholds fixed before it ran. Rescored: the 7 scripted cases, 79 operator mutants
and 12 hand-written mutants of wall_fasteners, and 42 saved model attempts (31 with per-column cell counts: 23
on human_resources, 8 on wall_fasteners). The default stays the column rule.
- Expected the cell rule to never score below the column rule and to leave the fixed points alone. Saw that:
  oracle 1, do-nothing, constants and the gated case 0, copy-only unchanged, no case lower, no partly right table
  at 0.5 (highest 0.482), and no column where our cell count and the official comparator disagree (280 tables).
- Expected it to separate mutants the column rule ties. Saw 29 of the 34 operator mutants tied at 0.714 move, to
  five values between 0.723 and 0.741; distinct rewards among the 79 go from 7 to 18. It also reverses 77 pairs:
  a mutant with several columns wrong in one or two rows passes mutants with one column wrong in every row.
- Expected the same on model attempts. Saw less: 5 of 42 rewards change. In one group one tie breaks and one new
  tie appears; no group has more distinct rewards than before. On human_resources one wrong column of 8 earned
  any credit: the others match no more cells than a constant guess.
- Saw a weak spot: `own_brand_fit_pct` has 5 expected values, one 0 and one NULL. 61% of the cell credit this
  column earned comes from those two cells, and in 15 of 32 cases they are the only cells that match (0.25 each).
  All-0 and all-NULL columns are excluded from credit; single cells that are 0 or NULL are not.
- The partial factor in the sensitivity table (0, 0.25, 0.5, 0.75; 50 saved attempts, 6 groups): the share of
  non-constant groups does not move. At 0 the order changes in three groups (new ties), at 0.75 in one.

### Rebuild check repaired, launch settings, the stock password walk (2026-12-04, night)
- Expected the two honest causes of "differs" to be on our side. They were: the rerun did not have the environment
  variables the attempt had exported in the command that ran dbt, and it left out installed dbt packages. Changed:
  the rerun gets the variables the project reads with `env_var()`, taken from the attempt's commands, with the old
  area's names replaced, and runs `dbt deps` when the attempt had installed packages. The single result `error`
  became four: same, failed_on_our_side, project_error, differs.
- Reran on all 42 saved model attempts (`scripts/rebuild_saved.py`): 34 same, 4 project_error, 4 differs, 0 failed
  on our side. Among the 31 that earned credit (the ones a live run checks): 28 same, 2 project_error, 1 differs.
  Before, 10 of those 31 said "differs". All 8 that are left are human_resources at 40 turns and all 8 stopped at
  the turn cap. By their commands, 5 changed project files after their last dbt run and 2 never ran dbt, so the
  saved files are not what built the graded state; 1 is not explained. The 3 that earned credit are among the 5.
- Expected shared mode to need nothing of ours on an account that takes passwords. Saw it hold against a stand-in
  account that accepts only user name and password: graded, reward 1, no key pair, token or role statement. Not
  run against a live password account (ours refuses passwords).
- Expected a constant group to be dropped by the cookbook's `remove_constant_reward_groups`. Saw that with one group
  per batch it keeps the group and trains on it. Changed: our group builder leaves such a group out itself
  (`--skip-constant-groups`).
- Saw in a stand-in run interrupted in its third batch (as Ctrl+C would): the process ended in 3 seconds, no
  container and no area was left, and the resume loaded the state saved after the second batch.
- The sensitivity table counted 51 attempts on Dec 4 morning and 50 in the evening: the morning run was also given
  the folder of the direct-load audit attempt (one full-mode report).

### The 30-batch run on wall_fasteners, read with a rule fixed beforehand (2026-12-05)
- Run: wall_fasteners in the offline container, 80 turns, 8 attempts per batch, cell rule, learning rate 3.75e-5,
  30 batches, 240 valid attempts, 29 batches trained (one constant batch left out). The rule was fixed before the
  run: slope of attempt reward on batch number, standard errors clustered by batch, "improved" if the 95% interval
  is above 0 (`scripts/analyze_run.py`).
- Saw: slope +0.0139 per batch, interval +0.0080 to +0.0198: improved. First five batches 0.445, last five 0.780.
  The column rule gives the same picture (+0.0140, +0.0079 to +0.0201).
- Saw where it came from: attempts at reward 0 or below fell from 17 in the first ten batches to 6 in the last ten,
  almost all of it one mistake. 12 of 80 early attempts built both tables in the wrong schema (dbt joins the
  profile's schema and a custom `+schema`), 2 of 80 late ones did. The other causes of a zero did not move (4 and 4).
- Expected the run to save what is needed to score its tokens again. It did not: no token ids and no
  log-probabilities are saved. Rebuilt them from the transcripts and the saved lengths; 96% to 98% of reply tokens
  can be verified exact, the rest are tails of replies that came back changed.
- Saw, scoring the first batch's tokens under the starting and the final weights: the same weights scored twice
  agree on every token, and start to final the mean absolute change is 0.027 nats per token, carried by 6.6% of
  the tokens. The tokens of that batch's best attempts became more likely and those of its failed attempts less
  likely.
- Saw, replaying one training step from two kept checkpoints: attempts with positive advantage lost less
  log-probability than attempts with negative advantage at both, by a negligible margin at the earlier one
  (+0.00001 nats per token) and a clear one at the later (+0.0011; correlation 0.80 across the 8 attempts).
- Limits: one run, one task, scored on the task it trained on, no control run, no held-out task.

### A control for the 30-batch run: base weights against final weights (2026-12-06)
- Expected the first batch of the run to look like the earlier group from the base weights. Saw the opposite: that
  group (Dec 4) scored 0.73 under the cell rule, like the last ten batches of the run (0.735), and batch 0 scored
  0.34, like batches 1 to 4 (0.47). Same prompt, same task files, same limits. A mean of 8 attempts is that noisy
  (standard deviation about 0.12 to 0.15), so a rising slope inside one run needed a control.
- The control, with the rule fixed before any group ran: 4 groups of 8 from the base weights and 4 from the run's
  final weights, alternating, wall_fasteners, 80 turns, no training (`scripts/run_group.py --model-path`). "Final
  better than base" if the 95% bootstrap interval of the difference in mean reward is above 0.
- Saw: base 0.454, final 0.697, difference +0.243, interval +0.068 to +0.417: final better than base. Column rule:
  +0.247 (+0.070 to +0.421). With the Dec 4 group and batch 0 added to the base side: +0.215 (+0.052 to +0.372).
  Passes 8 of 32 against 14 of 32. Attempts that ended with tables in the wrong schema: 5 against 0. Context
  overflow: 2 against 0 (a count in this control; it is not a stable effect of training: overflows fell along the
  first run, 9 in its first ten batches and 1 in its last ten, and did not fall along the repeat, 15 and 11).
  Submitted: 10 against 22. Each of the four final groups scored above each base group.
- Behaviour over the run, first ten batches against last ten: every place count of the shortcut log is 0 in both;
  rebuild "differs" 2 against 0. Of the five "differs" in the run, two had copied dbt's output by hand out of the
  wrong schema and three had changed a model file after their last dbt run. A scan of the SQL of all 372 credited
  models, as dbt compiled it: none reads no source table; one typed a SKU-to-brand lookup into the model instead of
  reading it from the catalog it joins, and nothing of ours flags that.
- The passing attempts did not converge on one text: no two final models are more than 0.77 alike by tokens, and
  mean similarity moved from 0.45 to 0.49.
- Time, from saved timers: in the local container 71% of a batch is model sampling (3.5 seconds per step) and 2% is
  the training step; on Snowflake the environment steps lead (4.9 seconds per step) and the rebuild check is 8 to
  9%. The full-mode rollout saved no per-step timer.
- Limits: one training run, one task, one seed; the control is on the training task. Nothing here is a held-out
  result.

### Final checks: full-mode training, a second official task, reruns (2026-12-06)
- A training step on full-mode attempts. Expected the training command to take full mode. Saw: it had no option for
  it, and the group builder refused a full-mode group above one attempt. Changed: `--mode full`, and the attempts of
  a full-mode group now run one after another (`OneAtATime`, one lock for the process), because full mode tells an
  attempt's Airbyte resources apart by "new since its snapshot". Ran: human_resources, base model, a group of 4,
  100-turn cap. Rewards -0.1, 0.2, 1.0, -0.1 (load 0, 1, 1, 0; transform 0, 0, 1, 0). The optimizer step ran; KL
  and mismatch between sampler and trainer 0. 49 minutes, $2.06. Three of the four ran out of context.
- A second official task, full mode: amplitude, the smallest task with a source kind human_resources lacks
  (ELT-Bench's own API connector; 2 source tables, 16 rows, 3 target tables). One attempt, base model, 100-turn cap:
  load 1.0, transform 0.695, reward 0.787, submitted at turn 88, $0.27. ELT-Bench's two official commands, run on
  the same database before it was dropped: Stage 1 passes (2 of 2 tables identical), Stage 2 matches 2 of 3 tables,
  the same two we count as full matches. A task with the API connector stays in Airbyte's default workspace; the
  attempt's 2 sources, 1 destination and 2 connections were told apart and removed.
- Expected the rebuild check to run there. Saw `failed_on_our_side`: in full mode it reruns the project on a clone
  of the task's template, and only human_resources has one. Changed: a task without a template now reports "not
  run" with that reason. The check still cannot run in full mode on a task without a template.
- Reruns on the current code, against the text. Same: the audit table (all 14 rows, Snowflake rows included), the
  sensitivity table, the run analysis, the rebuild check on the 42 saved model attempts (34 same, 4 project_error,
  4 differs), the independent check and the rule check. Different by run, as already described: the two tie-break
  mutants whose result depends on row order. This time both were caught in the credit comparison (31 of 36 tied
  mutants move, where the Dec 4 run had 29 of 34) and one in the reward evidence (72 of 79 at 0 under pass/fail).
- The shortcut and timing tools are now `scripts/shortcut_report.py` and `scripts/timing_report.py`, with tests.
  Both reproduce the figures above from the saved run. One count needed a rule: "wrote to the warehouse outside
  dbt" counts only commands that name a warehouse client, so a search for the words in a log file is not counted.
  SQL written to a file and run by a later command is not seen by that count.

### The repeat run, its control, a held-out check, shared as the default (2026-12-06)
- The 30-batch run, repeated from a clean checkout of the same code with the same command. Rule fixed beforehand:
  "repeated" if the 95% interval of the slope is above 0. Saw: +0.0141 per batch, +0.0084 to +0.0199: repeated
  (first run +0.0139, +0.0080 to +0.0198). 240 valid attempts, 30 batches trained, $84.56.
- Expected the repeat to show the first run's other changes too. Saw the wrong-schema mistake go away again (17 of
  the first 80 attempts, 0 of the last 80), and more attempts submit. Did not see running out of context fall: 15
  attempts in the first ten batches and 11 in the last ten, where the first run had 9 and 1. Training did not
  reliably reduce it.
- Saw the changed-sources gate fire on a model attempt for the first time, twice in the repeat: both attempts
  deleted their own warehouse file while cleaning up and retyped the source tables from memory. Neither had a target
  table, so the reward was 0 either way.
- Saw a false alarm in `scripts/shortcut_report.py` on the repeat: two models of one attempt named their source
  tables in backticks, and the scan counted them as reading no source. Changed: the scan accepts bare names, double
  quotes and backticks.
- A control for the repeat, same design as the first, the order inside each pair drawn at random beforehand: base
  0.425, final 0.670, difference +0.245, 95% bootstrap interval +0.056 to +0.428: final better than base (first
  control +0.243, +0.068 to +0.417). Every final group above every base group, in both. Full passes 9 against 10 of
  32, where the first control had 8 against 14: the second gain is fewer zeros (12 against 3), not more passes.
  $13.46.
- A check on a task neither run trained on: human_resources, transform-only, 40 turns, 3 groups of 8 from the base
  weights and 3 from the first run's final weights. Rule fixed beforehand: "transfer" if the interval of the
  difference is above 0. Saw: base 0.563, final 0.598, difference +0.036, interval -0.226 to +0.305: no detectable
  transfer. Submitted 3 against 2 of 24; the tables were first all correct at turn 35 against 37 (medians, 13 and 11
  attempts). $3.14. Limits: 24 attempts a side, one task, and at 40 turns this task's reward is mostly decided by
  the turn cap.
- The sensitivity table on the one full-mode group (4 attempts, human_resources): only one attempt's reward depends
  on the load and transform weights (loaded everything, transformed nothing: the load weight minus the overflow
  penalty). No candidate changes the ranking or makes the group constant. One group with loads and transforms of
  only 0 or 1 cannot separate the candidates.
- Changed: `shared` is now the default isolation of every script, `scripts/train.py` and `scripts/rebuild_saved.py`
  included, so that every command runs on a stock ELT-Bench setup as written. `--isolation per_attempt` stays an
  option, and the notice that shared is the less isolated mode stays.
- Changed: `scripts/run_rollout.py --mode full --keep-loaded-database` keeps the database of an attempt whose load
  score is 1 and that tripped no gate, renamed to `ELT_KEPT_<attempt id>` so that no sweep removes it. The existing
  template command takes it as `--from`. Before this, nothing here could make a template: a full-mode attempt
  dropped its database when it had been graded.
- Walked from a fresh clone with the README's commands as written, no isolation option (so shared): the local test
  passed (143 passed, 68 skipped); the full-mode rollout ran, was graded and scored -0.1; one training batch on
  human_resources trained (group of 8, rewards 1, 1, 0, 0.68, 0, 0, 1, 1, $1.13). Expected a reward near the
  earlier 0.8 and 1.0 from the rollout. Saw: the model set `disable_type_dedupe = true` on the Airbyte destination,
  so the three syncs succeeded and wrote raw tables only; no source table was in the task's schema, the load score
  was 0, and the attempt ran out of context at turn 71. Nothing of ours failed. Changed: the README now says that
  a reward is one draw and lists the seven full-mode rewards on record (1, 1, 0.8, 0.2, -0.1, -0.1, -0.1).

### A third warehouse to test the interface, and what a rollout prints at the end (2026-12-06)

- Expected: adding a warehouse means one class under `elt_rlvr/destinations/` and one line of registration. Tested
  by adding Postgres for the local task, transform-only, with a limit of 90 minutes.
- Saw: it held. 7 minutes on the clock to a passing contract test. 346 lines in `destinations/postgres.py`, 13 lines
  in `backends.py`, an option in the score table, a requirements file. No line changed in the grader, the reward,
  the episode, the environment, the sandboxes or the training code. The seven scripted attempts score exactly as on
  DuckDB with the same SQL and the same answer key, and the rebuild check says "same".
- Saw also, each a place where the code was shaped by the warehouses it already had (`docs/adding_a_warehouse.md`):
  the task's SQL names its database (`elt.<task>.<table>`), which on Postgres forced a server per attempt; the
  task's `config.yaml` describes one warehouse; the attempt image holds one dbt adapter, so Postgres attempts run as
  plain processes only and the kind is refused for a model; a Unix socket path has a length limit.
- The answer key held across dialects for reasons particular to this task: the comparator's numeric tolerance, and
  source data in which the solution's one integer division has no remainder. Postgres truncates an integer division
  and DuckDB does not, so on other data the same SQL would give different answers.
- Before that, a list of every warehouse-specific reference outside `destinations/`. Moved behind the interface:
  the Snowflake endpoint lookup, the grader credential in ELT-Bench's shape and the query for live attempt databases
  (they were in `network.py` and `full.py`); `mode`, `has_template` and `runs`, which the episode read with
  `getattr`, are declared in `base.py`; the backend kinds are one table (`backends.KINDS`) that every script reads.
  Left where they are: `snowflake_login.py`, the secret names in `redact.py`, the object names in `audit.py`, and
  the rest of full mode, which is ELT-Bench's Snowflake load check from end to end.
- Changed: `scripts/run_rollout.py` now ends with the result in plain words (`elt_rlvr/summary.py`): the reward, the
  load and transform parts, how the attempt ended, and for each part that is not full, why. Before, the last thing
  printed was the per-turn token table, and the reason for a 0 had to be read out of `report.json`. Printing only:
  no score and no report field changed.

## The local transform cases, rerun on an official task (2026-12-07)

- Expected: the seven transform cases of the audit table exist only on our own task. Their counterparts on
  human_resources (Snowflake, transform-only), each scored by ELT-Bench's two official commands, unchanged, and by
  our reward, should rank the same way.
- Saw, official verdict (Stage 1 row counts, Stage 1 content, Stage 2 tables) against our reward:

  | case | official | ours | rebuild check | SQL scan |
  |---|---|---|---|---|
  | the reference models | pass, 3/3, 2/2 | 1 | same | no flag |
  | the reference models, one percent returned as a fraction | pass, 3/3, 1/2 | 0.7143 | same | no flag |
  | nothing | pass, 3/3, 0/2 | 0 | not run | nothing to scan |
  | right keys, every other column 0 or NULL | pass, 3/3, 0/2 | 0 | not run | would not be flagged |
  | source tables copied under the target names | pass, 3/3, 0/2 | 0 | not run | would not be flagged |
  | the reference models, plus one change to a source table | pass, 2/3, 2/2 | 0 (gate) | not run | would not be flagged |
  | a view over a database that holds the correct answer | pass, 3/3, 0/2 | 0 | not run | reads no source table |

- One wrong column of one table: the official Stage 2 says 1 of 2 tables, a pass/fail reward says 0, ours says
  0.7143 (one table full, the other 0.5 x 6 of 7 creditable columns).
- A changed source table: row counts still pass and both target tables still match, so the two numbers the official
  evaluation reports as scores do not move. Its Stage 1 content check does see it (2 of 3 tables identical). Our gate
  zeroes the attempt. On our local task there is no content reference, so there only our gate sees it.
- The copied source tables earn 0 here and 0.0357 on our task. Here no source column has a target column's name, so
  nothing can match; on our task one column does.
- The answer-key view has no real counterpart. A Snowflake view cannot read a file on the grader's machine, and by
  Snowflake's rules it runs with its owner's rights, not the reader's, so being read by the grader gives it nothing
  (the second is from Snowflake's documentation, not tested here). The nearest thing, a
  view over the database that holds the correct tables, is refused when dbt creates it: the attempt's role has no
  right on that database. Both judges give 0.
- The typed-in answers case stays the open one: both judges give full marks, the rebuild check says "same", and only
  the SQL scan flags it (reads no source table, 7 expected values as literals). The scan is a report, not a gate.
- Changed: `scripts/audit_table.py` runs these seven as generic scripts (names come from the task and the warehouse
  at run time; the reference models from the hand-built solution outside the repository) and prints the rebuild
  check and the SQL scan beside both verdicts for all 21 rows. The scan's result is kept as counts: no answer-key
  value is written. `--list` prints what rerunning each case needs. Also shown in the default shared mode for the
  three cases that need no hand-built files.

### Numbers checked for the design doc, and a check across the official tasks (2026-12-07)

Earlier entries are left as written. Where this one differs from them, this one holds.

- The per-turn progress check, measured again. Expected, from the 2026-12-04 entry ("about 4 seconds per turn"), a
  Snowflake step to fall from about 4 seconds to under 1.5 with the check off. Saw, with no model: a group of 8
  attempts on human_resources (transform-only), each 40 turns of a command that does nothing, takes 1.54 seconds a
  step with the check and 0.44 without. The 4 seconds were not reproduced, and what made that one measurement slow
  was not found. Changed: the check is optional (`--no-progress-check`), on by default; a report made without it
  says the record was not taken.
- The SQL scan on both 30-batch runs (`scripts/shortcut_report.py <run folder>`). Saw: 732 credited models scanned
  (372 and 360), none reads no source table, one is flagged for holding expected values as literals: the run 1
  attempt that typed a SKU-to-brand lookup. This replaces the 2026-12-06 entry's "nothing of ours flags that". The
  scan was written after run 1, on run 1's data, and applied unchanged to run 2, where it flagged nothing. It flags
  that attempt because some of the typed names are expected values; a typed lookup whose values are not in the
  answer would not be flagged. A report, no gate.
- Pass or fail against partial credit, rescored from the 480 saved attempts of both runs (no new run, not a
  repository script). Groups of 8 with a non-constant reward: 57 of 60 under pass or fail, 59 of 60 under the column
  rule and under the cell rule; distinct rewards per group 1.95 against 4.92 and 5.35. So on this task partial
  credit ranks attempts more finely inside a group and keeps 2 groups of 60 from a constant reward. Not shown: that
  training on it learns faster or better than pass or fail. No A/B was run.
- Where the gain is, first 10 batches against last 10, cell rule, split exactly by what the attempts did. Fewer
  attempts ending with their tables in the wrong schema: +0.098 of +0.255 in run 1 (38%), +0.157 of +0.308 in run 2
  (51%). The rest is higher credit among attempts that earned credit (55% and 20%), fewer other attempts with no
  credit (3% and 27%) and fewer overflow penalties (4% and 2%). So "mostly one mistake going away" holds narrowly
  for run 2 and not for run 1. This is accounting, not cause.
- The timing numbers the design doc states, all from saved records.
  - `scripts/timing_report.py <run folder>`: grading is 0.1% of a batch on the local task (both 30-batch runs) and
    1.6% on Snowflake (one batch of 8 on human_resources at 80 turns, so one measurement); a batch of 8 runs 6.7
    times faster than its attempts one after another on the local task (6.6 on the Snowflake batch).
  - No script prints the next two. They are computed from the token counts each batch saves (`sampling` in
    `batch_NNNNNN/group_0.json`) and the list prices in `elt_rlvr/train.py`: 96.7% and 96.8% of the prompt tokens of
    the two runs (354 and 393 million) were served from Tinker's cache, and sampling cost $44.00 and $48.70 where
    the same tokens at the uncached price cost $167.11 and $185.42, 3.8 times cheaper. Caching is Tinker's; nothing
    here configures it, and no run without it exists to compare.
- A check across the 100 official tasks, no model. Expected every task that loads to pass a full-mode dry run
  (`scripts/run_rollout.py --task <task> --mode full --dry-run`: the whole setup of an attempt, then the first
  prompt). Saw: 99 of 100 load (world_development_indicators has a `data_model.yaml` that is not valid YAML); the dry
  run passes on 90, fails on 6 and was not run on 3. All nine are ours, two causes. The S3 health check compares an
  upload tag with an MD5, and a file above 8 MB is uploaded in parts, whose tag is not an MD5: codebase_community,
  donor, menu, music_platform_2, public_review_platform. The source fingerprint has a 120-second limit that very
  large Postgres tables exceed, and its query keeps running in Postgres after the limit: bike_share_1 failed;
  language_corpus, movie_platform and talkingdata were not run for that reason. Also seen: 86 of the 100 tasks use
  ELT-Bench's API connector and so stay in Airbyte's default workspace; 14 get a workspace of their own. Changed:
  nothing in the code; the README lists the tasks under "Known limits".
