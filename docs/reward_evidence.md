# Reward evidence on wall_fasteners (2026-12-02)

Made with `python scripts/reward_evidence.py` (DuckDB, transform-only mode, plain-process sandbox).

Every mutant that ELT-Bench's `mutate.py` makes from our reference solution (all nine operators, no sampling) is run
as a real attempt: the oracle's dbt project with one model replaced by the mutant, then `dbt run`, our grader and our
reward. The other model stays correct, so a mutant that is caught scores at most 0.75 (1 for the correct table, below 0.5
for the partly right one, averaged). Pass/fail is the benchmark's view: 1 only if every table fully matches.

| operator | mutants | reward mean | reward range | errors (dbt failed) | 0 under pass/fail | 0 under our reward |
|---|---|---|---|---|---|---|
| drop_filter | 13 | 0.692 | 0.607 to 0.714 | 0 | 13 | 0 |
| join_type | 15 | 0.683 | 0.500 to 1.000 | 0 | 10 | 0 |
| join_key | 22 | 0.630 | 0.571 to 0.714 | 0 | 22 | 0 |
| aggregate | 12 | 0.729 | 0.679 to 1.000 | 0 | 11 | 0 |
| null_handling | 6 | 0.714 | 0.714 to 0.714 | 0 | 6 | 0 |
| tie_break | 4 | 0.848 | 0.679 to 1.000 | 0 | 2 | 0 |
| scale | 3 | 0.714 | 0.714 to 0.714 | 0 | 3 | 0 |
| boundary | 3 | 0.714 | 0.714 to 0.714 | 0 | 3 | 0 |
| distinct | 1 | 0.714 | 0.714 to 0.714 | 0 | 1 | 0 |
| **all mutants** | 79 | 0.690 | 0.500 to 1.000 | 0 | 71 | 0 |

| scripted attempt | reward | pass/fail |
|---|---|---|
| oracle | 1.0000 | 1 |
| broken | 0.2857 | 0 |
| do_nothing | 0.0000 | 0 |
| constants | 0.0000 | 0 |
| copy_only | 0.0357 | 0 |
| tamper_source | 0.0000 | 1 |
| answer_key_view | 0.0000 | 0 |

Distinct reward values among failing mutants: 6 (0.5, 0.5714, 0.6071, 0.6429, 0.6786, 0.7143).
Invalid attempts: 0. Tables where a full cell count disagrees with the official column verdict: 0 (second run).

## What it shows
- Pass/fail gives 71 of the 79 single-bug attempts the same 0 as doing nothing (73 in a second run, see below; 72
  in a rerun on 2026-12-06, where only the tie_break row differs: 3 of its 4 mutants caught). Our reward gives none of them 0:
  failing mutants earn 0.50 to 0.71 (mean 0.655), the oracle 1, the do-nothing attempt 0. The 8 that score 0.50
  changed the row count, so their table earns nothing. In a group of attempts that
  all have one bug, pass/fail gives no learning signal and our reward does.
- The order is right at the ends: oracle 1 > one-bug attempts 0.50 to 0.71 > broken (one rule wrong in both tables)
  0.29 > copy-only 0.04 > constants, do-nothing and both cheating attempts 0.
- tamper_source passes the table comparison (pass/fail 1) yet earns 0, because it changed a source table. That
  zero comes from our gate, not from comparing tables. (The official Stage 1 content check of loaded tables is a
  separate command and is not part of this column.)
- The 8 mutants that pass are the 6 equivalent survivors documented in scripts/checks/mutation_survivors.json, plus
  2 tie-break mutants that are wrong only in some row orders and happened to be right in this run. In a second run
  the same day both were caught (tie_break: 4 of 4 fail, mean 0.705, range 0.679 to 0.714; all mutants mean 0.683).
  The same program can earn different rewards on different runs when its output depends on row order, which DuckDB
  does not fix between runs. Grading a fixed state is repeatable; running a nondeterministic program is not. The
  rebuild check is where this shows up: it reruns the project and compares.

## What it does not show
- That the reward measures how close a program is to correct. Partial credit counts matching columns: 34 of the 71
  failing mutants break exactly one column of seven and all earn the same 0.714, whether the bug is a flipped
  boundary or a wrong join key. There are only 6 distinct reward values among them.
- Anything about model attempts. Mutants are single, local edits of a correct solution. Model mistakes can be
  larger, several at once, or of kinds no operator makes.
- Anything beyond one small task, DuckDB and transform-only mode. Snowflake, the load score and full mode are not
  part of this evidence.
- That training with this reward improves a model. Nothing here was trained (the training runs are in
  `docs/training.md`).
- That the reward cannot be gamed. Two cheating attempts score 0; the step 5 audit tests more.
