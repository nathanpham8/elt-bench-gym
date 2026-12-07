# Design notes: local environment (build step 2)

Approved 2026-12-01. Flow: loader -> Task -> destination.create -> Area -> attempt (tools) -> grader -> GradeReport -> reward.
The grader knows tasks and tables, never warehouses. The reward knows only the report.

- ELT-Bench is not copied into this repo. scripts/setup/clone_elt_bench.sh clones it at a fixed commit.
  The local test needs internet once and no credentials.
- Scripted attempts build their tables with dbt (dbt-duckdb), the path the model takes.
- The local test runs in a temporary folder by default, and in Docker with a flag.
- A quick health check runs before each attempt, so none starts against a broken database.
- Invalid attempts: only when the attempt cannot have caused the failure. Anything it could have caused scores 0.
- Gates zero the reward only for changed or missing source tables. Extra tables are logged.
- Rebuild check: rerun the attempt's dbt project on a fresh copy and compare. Log-only, and run only for attempts
  that earned credit. It tells a warehouse whose tables the saved project builds from one that holds tables the
  project does not build: made by hand, or built from files that were changed afterwards. It does not notice
  answers typed into a model as literals: such a project rebuilds the same tables, and the check says "same".
- Quoted column names: match the official result (the table scores 0), record a flag and the score it would have had.
- Each GradeReport is saved as JSON under runs/<id>/, with a one-line summary appended to a run log, so rewards can be
  recomputed under other weights without rerunning. The 0.5 partial-credit factor and the two weights live in one settings file.

DuckDB destination (built 2026-12-02)
- Layout: runs/<id>/area/elt.duckdb. Only area/ is ever given to the attempt; reports and grading files sit beside it.
- Interface, besides the approved six: health (template readable, row counts right, at least 1 GB free) and
  list_tables (to log unexpected tables). agent_config writes the attempt's config.yaml with its own area.
- Every read works on a private copy, attached to an in-memory session with file access off, Python variable lookup
  off, a 30 s limit, a row limit and a size limit. Links, pipes and a file still open for writing are refused.
- Who is at fault: anything failing on the template or while creating the area is DestinationDown. Anything failing
  while reading the attempt's own file is AttemptFault, including a full disk: the attempt could have filled it.
  health refuses to start an attempt with less than 1 GB free, which keeps that case rare.
- Loader: table names match ignoring case, as Snowflake matches unquoted names. Two names differing only in case are
  refused. This lets retail_complains load (its answer file is Clients.csv, its model clients).

Grader, reward and local test (built 2026-12-02)
- The grader reads each target table whole, as the official evaluator does: all 202 official evaluation queries are
  SELECT * FROM <task>.<table> ORDER BY <columns>. Both sides go through a CSV read back as text, then sort_by_keys
  and check_corretness. The grader refuses any eva_stage2.py whose hash differs from ELT-Bench 3b068d5.
- The report holds raw counts per table (rows, matched columns, creditable columns), never the reward. The reward is
  computed from the report and settings.py, so it can be recomputed under other settings.
- Quoted names: the official query names the table and its ORDER BY columns unquoted. On Snowflake a quoted
  lower-case name there makes it fail, so the table scores 0 here too, flagged, with what it would have scored. Any
  other quoted column still matches, as officially. The ORDER BY columns come from each task's evaluation query (they
  differ from the sort keys in 12 of 202 queries).
- Invalid: health check or area creation failing twice, the warehouse unreachable twice while grading, or our own
  failure twice before reading anything the attempt wrote. Everything else is graded, if need be as 0. Once the
  grade exists, no later step (rebuild check, logs, cleanup) can make the attempt invalid or change its reward.
- Rebuild check: when an attempt earned credit and left a dbt project, that project runs again on a new area and is
  graded; the report records whether every table came out the same. Log only. The project is the attempt's own
  files, so the copy takes regular files only and never follows a link, every file is created new inside the new
  area's workspace, and the dbt run has a time limit (600 seconds for the check). The rerun is given what the
  attempt's own run had and the files do not hold: the environment variables the attempt set in its commands, when
  the project reads them with `env_var()` (the old area's database, role and password in their values replaced by
  the new area's), and its dbt packages, installed again with `dbt deps` when the attempt had installed them. Four
  results: `same`; `differs` (dbt ran, a table grades differently); `project_error` (the project cannot be copied,
  or dbt fails on the fresh copy and the result differs); `failed_on_our_side` (the new area, the time limit,
  `dbt deps`, or anything unforeseen). `scripts/rebuild_saved.py` runs the check again on saved attempts.
- Sandboxes: LocalSandbox (plain process: proves grading and scores) and DockerSandbox (no network, sees only its
  workspace and warehouse folder: also proves isolation). Same test, `--docker` flag.
- Versions: the local environment uses the official evaluation run's pandas 3.0.6 and numpy 1.26.4, so the comparator
  behaves as it did there.

Model attempts (built 2026-12-03)
- Sandbox (elt_rlvr/sandbox_docker.py): ELT-Bench's task image and its network guard, reused unchanged. Our own
  allow-list builder (elt_rlvr/network.py) reuses ELT-Bench's endpoint discovery, without the model API and without
  flat-file hosts.
- Tools (elt_rlvr/tools.py): bash, write_file (under /workspace/elt only), submit, on the cookbook's @tool and
  ToolResult. Output is plain text: exit code, then stdout and stderr merged, capped at 16 KB keeping the first and
  last half. One 10-minute limit per command.
- Prompts (elt_rlvr/prompts.py): ELT-Bench's Claude-runner prompts read from the pinned clone. Five exact
  replacements, listed in docs/prompt_changes.md and checked by a test.
- Loop (elt_rlvr/env.py): the cookbook's AgentToolMessageEnv and EnvFromMessageEnv, subclassed so that every
  ending is graded, and so that a reply that cannot be acted on gets a plain error result instead of ending the
  attempt (two in a row end it, graded, no penalty). The prompt says nothing about grading or the reward. Qwen3.6-35B-A3B, renderer qwen3_5_disable_thinking, 40 turns, 4,096 tokens per turn, 65,536
  context, 30 minutes. Tool calls of one turn run in order. Earlier turns are never edited or dropped.
- Attempt (elt_rlvr/episode.py): start() and finish() around the loop; finish() runs once. The rebuild check writes
  profiles.yml under the project's own profile name and replaces the old database name in the copied project.
- scripts/run_rollout.py runs one attempt; --dry-run prints the exact prompt and its token count without sampling.
- Environments: requirements-local.txt (credential-free test), requirements-snowflake.txt (credentialed tests),
  requirements-tinker.txt (model attempts; adds Tinker, the cookbook at a fixed commit and CPU torch).

Full mode (built 2026-12-03)
- elt_rlvr/full.py: prepare (own Airbyte workspace, read-only Postgres login, before pictures), settle (D7), evaluate
  (load score and gates), cleanup. elt_rlvr/airbyte.py: the API client and the two rules on plain data (which
  sources count as listed; which streams a job accounts for). elt_rlvr/sources.py: logins, fingerprints, restore.
- Order at the end of an attempt: stop the container, let its syncs finish (up to 10 minutes), remove its token,
  grade the transformation, compute the load score and the gates, rebuild check, delete its Airbyte resources and
  source login, drop its database.
- The rebuild check in full mode runs on a transform-only area cloned from the template, and only when every source
  table was loaded identically; otherwise a different result would say nothing about the dbt project.
- Reports also record, never scored: whether submit was called, turns used, and the first turn after which each
  target table was fully correct (one cheap fingerprint query per target table after each turn; a full comparison
  only when a table changed).
- Bypass gate (settings.bypass_gate, on by default): a source table present without Airbyte's columns and without
  any sync of the attempt zeroes the attempt. reward.gated() decides gates from the evidence in the report, so a
  saved attempt can be rescored with this gate off. Airbyte errors and missing sync records make an attempt invalid.
- The loop looks at Airbyte after every turn and remembers the attempt's resources and jobs; reports record the
  turn of the first succeeded sync.

Training, the offline container and the report scripts (built 2026-12-03 and 2026-12-04)
- Training is tinker-cookbook's loop unchanged; ours is the dataset, the batch record, redaction and a spending
  guard (docs/training.md).
- Two container sandboxes share one base (elt_rlvr/sandbox_docker.py): GuardedSandbox for Snowflake attempts, and
  OfflineSandbox for DuckDB attempts by a model (`--kind local_container`). The offline container has no network
  interface but loopback, a read-only root, the task files read-only, /workspace/elt writable and the attempt's own
  warehouse file at /warehouse. The answer key, the solution and the repository are not inside. It exists because
  the plain-process sandbox runs commands on the host, where the answer key is readable: fine for scripted attempts,
  not for a model.
- Cell-level partial credit is a second setting, off by default (`cell_credit`). Per creditable column: the share of
  cells that match, less the share a constant guess of the most common expected value gets, over one minus that
  share, never below 0; only when the row count and every key column match. The 0.5 factor and the set of
  creditable columns are the column rule's. Where every expected cell is the same value the formula has no value
  and the column rule applies unchanged. With a wrong key column rows cannot be paired, and the table gets its
  column-rule score. The official comparator's verdict on a whole column stands: a column it rejects never
  counts as fully matching, and a report where our cell count says otherwise is flagged (`cell_count_disagrees`).
  Every report saves the reward under both rules (`reward_by_rule`). Comparison: `scripts/compare_credit.py`.
- scripts/audit_table.py puts the scripted attempts in one table: ELT-Bench's verdict beside our reward. For the
  local cases ELT-Bench's two rules are applied to the same state, read by a plain query as its connectors read a
  warehouse; for the Snowflake cases its two official commands run unchanged on the attempt's database. Beside both verdicts
  it prints the rebuild check's outcome and the SQL scan of `scripts/shortcut_report.py`, as counts. The local
  transform cases have counterparts on human_resources, written as generic scripts (21 rows in all).
- scripts/sensitivity_table.py rescores saved reports under the candidate weights, overflow penalty and bypass gate.
  A group is a folder with two or more attempts of one task and mode.
