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
- Rebuild check: rerun the attempt's dbt project on a fresh copy and compare. Log-only for now, and run only for
  attempts that earned credit. It is the check that separates a working pipeline from a warehouse that merely
  holds the right tables.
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
  failure twice before reading anything the attempt wrote. Everything else is graded, if need be as 0.
- Rebuild check: when an attempt earned credit and left a dbt project, that project runs again on a new area and is
  graded; the report records whether every table came out the same. Log only.
- Sandboxes: LocalSandbox (plain process: proves grading and scores) and DockerSandbox (no network, sees only its
  workspace and warehouse folder: also proves isolation). Same test, `--docker` flag.
- Versions: the local environment uses the official evaluation run's pandas 3.0.6 and numpy 1.26.4, so the comparator
  behaves as it did there.
