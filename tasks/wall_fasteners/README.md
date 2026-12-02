# wall_fasteners

A small transform-only task in ELT-Bench's file format, for the credential-free local test.
It draws on general industry knowledge of commercial wall systems and the fasteners they need.
Every company, brand, product, quantity and price is invented.

- agent/: what the agent may see (data_model.yaml, config.yaml, schemas/).
- source_data/: the four source tables as CSV, and their DuckDB types (ddl.sql). Loaded before the agent starts.
- grader/: expected outputs, sort keys, row counts. Never placed in the agent's container.
- solution/: a reference solution. Never placed in the agent's container.

Checks, from the repo root, with an environment built from scripts/checks/requirements.txt:

    python scripts/checks/build_expected.py      # rewrite grader/gt_duckdb from the solution
    python scripts/checks/independent_check.py   # recompute the outputs in plain Python and compare
    python scripts/checks/mutation_check.py      # every mutant, every survivor (needs the ELT-Bench clone: bash scripts/setup/clone_elt_bench.sh)
    python scripts/checks/rule_check.py          # the /100 conversion and the discontinued-spec rule (needs the same clone)

Mutation counts depend on the sqlglot version. They refer to sqlglot 27.29.0 (pinned): 73 of 79 mutants caught, 6 survivors, all equivalent, with reasons in mutation_survivors.json. sqlglot 28 renamed an internal field, so later versions skip the join keys of the FROM table: with 30.35.0 there are 71 mutants, 65 caught, 6 survivors.
The two mutants that drop the last tie-break key are caught only in some row orders (4 to 12 of 21 across runs).
